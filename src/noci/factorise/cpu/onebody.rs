// noci/factorise/cpu/onebody.rs
//! Spin-factorised one-body NOCI operator contractions.

#[cfg(feature = "gpu")]
#[path = "../gpu/onebody.rs"]
pub(super) mod device;
#[path = "onebody/generators.rs"]
mod generators;
#[path = "onebody/groups.rs"]
mod groups;
#[path = "onebody/memory.rs"]
mod memory;

// Crate-visible type re-exports.
#[cfg(feature = "gpu")]
pub(crate) use device::{DeviceOneBodyFactorisation, DeviceOneBodyScratch};

// Restricted type re-exports.
pub(super) use groups::OneBodyLayout;

// Restricted function re-exports.
pub(super) use groups::group_spin_strings;

// Standard library imports.
use std::any::TypeId;
use std::path::Path;

// External crate imports.
use cblas_sys::{CblasNoTrans, CblasRowMajor, CblasTrans, cblas_dgemm};
use mpi::topology::Communicator;
use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, ArrayView2, ArrayViewMut2, Axis};
use num_complex::Complex64;
use rayon::prelude::*;

// Crate-root imports.
use crate::NOCIScalar;
use crate::basis::excitation_phase_bits;
use crate::determinant::{Bits, NOCIIndex, NOCISpace, NOCISpinStringIndex, SpinStringData};
use crate::elements::calculate_f_pair_orthogonal;
use crate::elements::calculate_s_pair_orthogonal;
use crate::elements::nonorthogonalwicks::{
    OneBodyFactor, SpinFactorRow, SpinStringSources, WickScratchSpin, WicksPairView,
    xw_spin_factor_row,
};
use crate::elements::{DetPair, Fock, FockData, FockMOCache, NOCIData, Overlap, calculate_pairs};
#[cfg(feature = "gpu")]
use crate::gpu::{download, upload};
use crate::hash::FastMap;
use crate::input::SNOCIStorage;
use crate::mpiutils::unanimous;

// Parent/sibling imports.
use self::generators::GeneratorContractions;
use self::memory::OneBodyMemory;
use super::contracted::{ContractedPair, DOTCHUNK, contractible};
use super::storage::{OneBodyFactorStorage, OneBodyStoragePlan};
use super::{ParentSpinSpace, SpinFactorisation, ordered_parent_pair};

/// Ordered, nonempty cross-frame orbital transformations for one NOCI-PT2 solve.
#[derive(Default)]
struct OrbitalPairs {
    /// Required pairs, including any that need the original factor rows.
    total: usize,
    /// Pairs actually covered across all ranks.
    fit: usize,
    /// Reason for incomplete coverage, including the limiting rank where applicable.
    limit: Option<String>,
}

/// Persistent one-body block for one ordered source-target parent pair `QP`.
enum OneBodyBlock<T: NOCIScalar> {
    /// Same-parent standard Slater-Condon sparse one-body action, for pairs outside the
    /// contraction form.
    Orthogonal(OrthogonalOneBodyBlock<T>),
    /// Spin-factorised nonorthogonal one-body action.
    Factorised(FactorisedOneBodyBlock<T>),
    /// One-body action in contraction form, same-parent or not.
    Contracted(ContractedPair<T>),
}

/// Grouped product for an ordered source-target pair `QP`.
struct FactorisedOneBodyBlock<T: NOCIScalar> {
    /// Ordered target and source groups and their contraction order.
    layout: OneBodyLayout,
    /// Packed overlap and Fock factors, or `None` to regenerate them once per pair.
    factors: Option<OneBodyFactorStorage<T>>,
}

/// Actual determinant target in one orthogonal occupation group.
#[derive(Clone, Copy)]
struct OrthogonalTarget {
    /// Global determinant index `I`.
    det: usize,
}

/// Parent-local occupation group for the orthogonal one-body shortcut.
struct OrthogonalOccupationGroup {
    /// Determinants sharing one occupation pair.
    targets: Vec<OrthogonalTarget>,
}

/// All source occupations needed while constructing one rank's target rows.
struct OrthogonalOccupations {
    /// Numerical group keyed by canonical alpha/beta spin-string IDs.
    opos: FastMap<(NOCISpinStringIndex, NOCISpinStringIndex), usize>,
    /// Determinants grouped by the same canonical spin-string pair.
    groups: Vec<OrthogonalOccupationGroup>,
}

/// Compressed same-parent couplings for the target rows owned by this rank.
struct OrthogonalOneBodyBlock<T: NOCIScalar> {
    /// Parent `P`.
    parent: usize,
    /// Offset of each parent entry's couplings in `singles`, followed by their total count.
    starts: Vec<usize>,
    /// Single-excitation Fock couplings `(s, F_{ts})` of every target `t`, in parent-entry order.
    singles: Vec<(usize, T)>,
    /// Offset of each parent entry's identical-occupation couplings in `same`, followed by their
    /// total count.
    same_starts: Vec<usize>,
    /// Identical-occupation couplings `(s, F_{ts}, S_{ts})` of every target `t`, in parent-entry
    /// order.
    same: Vec<(usize, T, T)>,
}

/// Reusable dense one-body contraction buffers.
pub(crate) struct OneBodyScratch<T: NOCIScalar, R: NOCIScalar> {
    /// Source coefficients, reused for the transposed and shifted intermediate.
    coefficients: Vec<T>,
    /// First product, reused for the final target coefficients.
    product: Vec<T>,
    /// Both sets of `[S, F]` rows for one transient group pair.
    factors: Vec<T>,
    /// First-contraction buffers on the GPU when the factorisation is resident there.
    #[cfg(feature = "gpu")]
    pub(crate) device: Option<DeviceOneBodyScratch<T, R>>,
    /// Krylov scalar of this workspace when only host buffers are present.
    #[cfg(not(feature = "gpu"))]
    krylov: std::marker::PhantomData<R>,
}

/// Dense one-body contraction order for one parent pair.
#[derive(Clone, Copy)]
pub(super) enum OneBodyContraction {
    /// Contract `\alpha` first to give `\Theta_{\bar a,b}` and `\Theta^F_{\bar a,b}`.
    AFirst,
    /// Contract `\beta` first to give `\Xi_{a,\bar b}` and `\Xi^F_{a,\bar b}`.
    BFirst,
}

/// Cached spin-factorised one-body operator for the current generalised Fock.
pub(crate) struct OneBodyFactorisation<T: NOCIScalar> {
    /// Shared determinant-space factorisation `I <-> (P,a_I,b_I)`.
    spin: SpinFactorisation,
    /// Cross-frame blocks represented by groups of local singles and doubles.
    generators: Option<GeneratorContractions<T>>,
    /// Fixed parent blocks followed by the group pairs assigned to this rank.
    blocks: Vec<OneBodyBlock<T>>,
    /// Number of parent references.
    nparent: usize,
    /// Uncompressed size of the residual factor tables across all workers.
    factor_bytes: usize,
    /// Diagonals `F_{II}` and `S_{II}` of every determinant.
    diagonals: (Vec<T>, Vec<T>),
    /// The same operator resident on a GPU, when every pair is supported there.
    #[cfg(feature = "gpu")]
    pub(crate) device: Option<DeviceOneBodyFactorisation<T>>,
}

impl OrbitalPairs {
    /// Print the same summary for host and device solves on rank zero.
    /// # Arguments:
    /// - `self`: Coverage across all ranks, excluding same-frame products.
    /// # Returns:
    /// - `()`: Reports the coverage when there are cross-frame pairs.
    fn print(&self) {
        if self.total == 0 {
            return;
        }
        let (fit, total) = (self.fit, self.total);
        let label = "  Biorthogonalised all orbitals:";
        if fit == total {
            println!("{label} true");
        } else if let Some(reason) = &self.limit {
            println!("{label} false ({fit}/{total} pairs, {reason})");
        } else {
            println!("{label} false ({fit}/{total} pairs, orbital transformation unavailable)");
        }
    }
}

impl<T: NOCIScalar> OneBodyFactorisation<T> {
    /// Build `F^{QP}_{\bar a\bar b,ab}` spin factors for the current generalised Fock operator.
    /// Biorthogonal products and same-parent Slater-Condon blocks need no Wick rows.
    /// Group the remaining determinants by spin-string reuse and decide which ranks
    /// can hold the products. If an upload fails, check the host work arrays before
    /// falling back to the CPU on every rank.
    /// # Arguments:
    /// - `data`: Shared NOCI data, with Wick intermediates when a pair needs factor rows.
    /// - `fock`: Current generalised-Fock data, already reflected in Wick intermediates.
    /// - `cache`: Directory for persistent file-backed factor blocks.
    /// - `selected`: Full space and its selected determinants in promotion order.
    /// - `world`: Ranks sharing the solve and choosing the same representation.
    /// - `iteration`: SNOCI iteration used in factor-cache filenames.
    /// - `storage`: Requested persistent factor-table storage backend.
    /// # Returns
    /// - `Option<OneBodyFactorisation<T>>`: Cached spin-factorised one-body operator, or `None`
    ///   when Wick rows are unavailable or the spin intermediates exceed available memory.
    pub(crate) fn new<R: NOCIScalar>(
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
        cache: &Path,
        selected: (&NOCISpace<T>, &[NOCIIndex]),
        world: &impl Communicator,
        iteration: usize,
        storage: SNOCIStorage,
    ) -> Option<Self> {
        let mut spin = SpinFactorisation::new(data);
        let nparent = spin.parents.len();
        let rank = world.rank();
        let mut blocks = Vec::with_capacity(nparent * nparent);
        let mut orbitals = OrbitalPairs::default();
        let mut layouts = Vec::new();

        // Build the fixed blocks first. Defer storage of the remaining factor rows until
        // the memory check has accounted for these blocks and the Krylov scalar R.
        for target_parent in 0..nparent {
            for source_parent in 0..nparent {
                let contracted =
                    ContractedPair::new((target_parent, source_parent), &spin, data, Some(fock));

                if target_parent != source_parent
                    && !spin.parents[target_parent].entries.is_empty()
                    && !spin.parents[source_parent].entries.is_empty()
                {
                    orbitals.total += 1;
                    orbitals.fit += usize::from(contracted.is_some());
                }

                if let Some(block) = contracted {
                    blocks.push(OneBodyBlock::Contracted(block));
                } else if target_parent == source_parent
                    && fock.fock_mocache[target_parent].orthogonal_slater_condon
                {
                    blocks.push(OneBodyBlock::Orthogonal(build_orthogonal_one_body_block(
                        &spin,
                        target_parent,
                        data.space,
                        &fock.fock_mocache[target_parent],
                        (rank as usize, world.size() as usize),
                    )));
                } else if !spin.parents[target_parent].entries.is_empty()
                    && !spin.parents[source_parent].entries.is_empty()
                {
                    let wick = ordered_parent_pair(&spin, target_parent, source_parent);
                    layouts.push(OneBodyLayout::new(
                        &spin,
                        target_parent,
                        source_parent,
                        wick,
                    ));
                }
            }
        }

        let mut memory = OneBodyMemory::new::<T, R>(data, &spin, &blocks, world);
        // A single pair of original frames can cover many selected determinants.
        // Keep the original SD transformations above. For higher excitations use
        // shared Wick factors whenever the group buffers fit on a worker.
        let wicks = unanimous(world, data.input.wicks.enabled && data.wicks.is_some());
        let mut groups = Vec::new();
        let mut generators = None;
        if wicks {
            groups = memory.group_factors::<T, R>(&mut spin, &layouts, world);
        }
        let mut cost = memory.factor_memory::<T, R>(&spin, nparent, groups.iter(), storage);
        let mut allocation = if wicks && !groups.is_empty() {
            memory.factor_storage::<T, R>(&cost, &spin, nparent, &groups, storage, world)
        } else {
            None
        };

        // Selected determinants still supply local SD references if Wick rows
        // are unavailable or if no rank has room for the original-frame product.
        if !layouts.is_empty() && allocation.is_none() {
            spin.parents.truncate(nparent);
            if let Some((local, uncovered)) = GeneratorContractions::new::<R>(
                data,
                fock,
                (&mut spin, &layouts),
                selected,
                world,
                &mut memory,
                &mut orbitals,
            ) {
                generators = local;
                groups = uncovered;
                cost = memory.factor_memory::<T, R>(&spin, nparent, groups.iter(), storage);
                if wicks && !groups.is_empty() {
                    allocation = memory
                        .factor_storage::<T, R>(&cost, &spin, nparent, &groups, storage, world);
                }
            } else {
                groups = layouts;
            }
        } else if orbitals.fit < orbitals.total {
            orbitals.limit = Some("grouped spin products".to_owned());
        }

        let mut factor_bytes = 0;
        if !groups.is_empty() {
            let Some((storage, partition)) = allocation else {
                // Direct evaluation discards the entire plan, including original SD pairs.
                if rank == 0 {
                    orbitals.fit = 0;
                    orbitals.limit = Some(if wicks {
                        "insufficient memory for spin intermediates".to_owned()
                    } else {
                        "Wick intermediates unavailable".to_owned()
                    });
                    orbitals.print();
                }
                return None;
            };
            factor_bytes =
                usize::try_from(cost.tables).expect("one-body factor byte size overflow");
            if let Some(partition) = partition {
                let groups = OneBodyLayout::local(groups, &spin, partition);
                let mut plan = OneBodyStoragePlan::new(cache, rank, iteration, storage);
                for layout in groups {
                    let factors = (!matches!(storage, SNOCIStorage::None))
                        .then(|| build_one_body_factor_tables(&spin, data, &mut plan, &layout));
                    blocks.push(OneBodyBlock::Factorised(FactorisedOneBodyBlock {
                        layout,
                        factors,
                    }));
                }
            } else {
                spin.parents.truncate(nparent);
            }
        }

        let one_body = Self {
            spin,
            generators,
            blocks,
            nparent,
            factor_bytes,
            diagonals: (Vec::new(), Vec::new()),
            #[cfg(feature = "gpu")]
            device: None,
        };

        // If any upload fails, keep all ranks on the host. The device budget assumes
        // the same distributed basis as the subsequent GMRES solve.
        #[cfg(feature = "gpu")]
        let one_body = {
            let upload = memory
                .device
                .and_then(|_| DeviceOneBodyFactorisation::new(&one_body, data, fock));
            let device = match upload {
                Some(Ok(device)) => Some(device),
                Some(Err(e)) => {
                    if rank == 0 {
                        println!(
                            "  GPU unavailable for the one-body operator ({e}); using the host."
                        );
                    }
                    None
                }
                None => None,
            };

            let ready = unanimous(world, device.is_some());
            let device = device.filter(|_| ready);
            if !ready
                && memory.device.is_some()
                && !OneBodyMemory::host_fits::<T, R>(data, one_body.scratch_lengths(), world)
            {
                if rank == 0 {
                    orbitals.fit = 0;
                    orbitals.limit =
                        Some("insufficient host memory for spin intermediates".to_owned());
                    orbitals.print();
                }
                return None;
            }
            Self { device, ..one_body }
        };

        if rank == 0 {
            orbitals.print();
        }

        // `F_{II}` and `S_{II}` of the generalised Fock operator just factorised.
        let diagonals = one_body.diagonals(data, fock);

        Some(Self {
            diagonals,
            ..one_body
        })
    }

    /// Size both products on this rank once, using the same layout on the host and device.
    /// # Arguments:
    /// - `self`: All blocks assigned to this worker.
    /// # Returns
    /// - `([usize; 2], usize)`: Two buffer lengths in Krylov scalars and the transient
    ///   factor length in chemistry scalars.
    fn scratch_lengths(&self) -> ([usize; 2], usize) {
        let mut buffers = [0, 0];
        let mut factors = 0;
        for block in &self.blocks {
            let OneBodyBlock::Factorised(block) = block else {
                continue;
            };
            let layout = &block.layout;
            let [s1, s2, t1, t2] = layout.dimensions(&self.spin);
            // The reverse product exchanges source and target and starts with
            // the opposite spin. Both directions have `2 t_1 s_2` intermediates.
            let (c, y) = (s1 * s2, t1 * t2);
            let middle = 2 * t1 * s2;
            buffers[0] = buffers[0].max(c.max(middle));
            buffers[1] = buffers[1].max(y.max(middle));
            if layout.paired {
                buffers[0] = buffers[0].max(y);
                buffers[1] = buffers[1].max(c);
            }
            if block.factors.is_none() {
                factors = factors.max(2 * (t1 * s1 + t2 * s2));
            }
        }
        (buffers, factors)
    }

    /// Construct reusable storage for a one-body application in scalar `R`.
    /// # Arguments:
    /// - `self`: Cached one-body factorisation.
    /// # Returns:
    /// - `OneBodyScratch<T,R>`: Reusable contraction buffers for the largest local group.
    /// # Panics
    /// - If the GPU buffers cannot be allocated.
    pub(crate) fn scratch<R: NOCIScalar>(&self) -> OneBodyScratch<T, R> {
        #[cfg(feature = "gpu")]
        let host = self.device.is_none();
        #[cfg(not(feature = "gpu"))]
        let host = true;
        let ([coefficients, product], factors) = if host {
            self.scratch_lengths()
        } else {
            ([0, 0], 0)
        };
        let parts = R::LANES / T::LANES;
        let zero = T::from_real(0.0);

        OneBodyScratch {
            #[cfg(not(feature = "gpu"))]
            krylov: std::marker::PhantomData,
            coefficients: vec![zero; parts * coefficients],
            product: vec![zero; parts * product],
            factors: vec![zero; factors],
            #[cfg(feature = "gpu")]
            device: self.device.as_ref().map(|device| {
                device
                    .scratch_device::<R>()
                    .expect("failed to allocate the GPU one-body buffers")
            }),
        }
    }

    /// Count raw factor storage bytes for `S^\alpha`, `F^\alpha`, `S^\beta` and `F^\beta`.
    /// Same-parent orthogonal Slater-Condon blocks require no dense factor storage.
    /// # Arguments:
    /// - `data`: Shared NOCI data defining the candidate determinant basis.
    /// - `fock`: Current generalised-Fock data used to identify orthogonal same-parent blocks.
    /// - `operator`: Prepared factorisation, when available, including local SD coverage.
    /// # Returns
    /// - `usize`: Number of bytes required to store all nonorthogonal raw factor tables.
    pub(crate) fn storage_bytes(
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
        operator: Option<&Self>,
    ) -> usize {
        if let Some(operator) = operator {
            return operator.factor_bytes;
        }
        // With a stored operator estimate the alternative from the original frames.
        let spin = SpinFactorisation::new(data);
        let mut nentries = 0usize;
        for q in 0..spin.nparents() {
            for p in 0..=q {
                if (q == p && fock.fock_mocache[q].orthogonal_slater_condon)
                    || contractible(&spin, (q, p))
                {
                    continue;
                }
                let (ta, tb) = spin.parent_component_counts(q);
                let (sa, sb) = spin.parent_component_counts(p);
                nentries = ta
                    .checked_mul(sa)
                    .and_then(|a| a.checked_add(tb.checked_mul(sb)?))
                    .and_then(|n| n.checked_mul(2))
                    .and_then(|n| nentries.checked_add(n))
                    .expect("one-body factor total length overflow");
            }
        }
        nentries
            .checked_mul(std::mem::size_of::<T>())
            .expect("one-body factor byte size overflow")
    }

    /// Apply `Y = (F + \lambda S)x` using cached spin factors, on the GPU when the factorisation is
    /// resident there.
    /// # Arguments:
    /// - `self`: Spin layouts and one-body factors for the current solve.
    /// - `x`: Source vector over actual candidate determinants.
    /// - `data`: Shared NOCI data used by transient blocks.
    /// - `lambda`: Scalar shift multiplying the overlap operator.
    /// - `scratch`: Reusable dense contraction buffers in scalar `R`.
    /// - `partition`: Worker index and worker count for the fixed blocks.
    /// # Returns:
    /// - `Array1<R>`: Partial or complete determinant-space result vector.
    /// # Panics
    /// - If `x` is not contiguous, or a GPU copy or product fails.
    pub(crate) fn apply_one_body<R>(
        &self,
        x: &Array1<R>,
        data: &NOCIData<'_, T>,
        lambda: R,
        scratch: &mut OneBodyScratch<T, R>,
        partition: (usize, usize),
    ) -> Array1<R>
    where
        R: NOCIScalar + From<T>,
    {
        #[cfg(feature = "gpu")]
        if let (Some(device), Some(scratch)) = (self.device.as_ref(), scratch.device.as_mut()) {
            // Copy `x` to the GPU that holds the factorisation.
            let stream = &device.device.stream;
            let x = x.as_slice().expect("NOCI-PT2 vector must be contiguous.");
            let x = upload(stream, x).expect("failed to copy a vector to the GPU");

            // `y = (F + \lambda S) x` there, copied back to the host.
            let y = device
                .apply_one_body_device(data.device, &x, lambda, scratch, partition)
                .expect("GPU one-body product failed");
            let y = download(stream, &y).expect("failed to copy a vector from the GPU");

            return Array1::from_vec(y);
        }

        let zero = R::from_real(0.0);
        let mut y = vec![zero; x.len()];

        let xs = x
            .as_slice_memory_order()
            .expect("NOCI-PT2 vector must be contiguous.");

        let (worker, nworker) = partition;

        // `Y = (F + \lambda S)x`: `F` and `S` use chemistry scalar `T`,
        // while `x`, `lambda` and `Y` use Krylov scalar `R`.
        for block in &self.blocks {
            match block {
                OneBodyBlock::Orthogonal(block) => {
                    self.apply_one_body_orthogonal(block, (xs, &mut y), lambda, partition)
                }
                OneBodyBlock::Factorised(block) => {
                    self.apply_one_body_factorised(block, (xs, &mut y), data, lambda, scratch)
                }
                // Contracted parent pairs are applied together below.
                OneBodyBlock::Contracted(_) => {}
            }
        }

        // Local groups are distributed at construction and write in candidate order.
        if let Some(generators) = &self.generators {
            generators.apply(data, xs, &mut y, lambda);
        }
        if !self
            .blocks
            .iter()
            .any(|b| matches!(b, OneBodyBlock::Contracted(_)))
        {
            return Array1::from_vec(y);
        }

        // Source amplitudes of each parent, built once for all its pairs.
        let sources = self.spin.parents[..self.nparent]
            .par_iter()
            .map(|parent| {
                parent
                    .entries
                    .iter()
                    .map(|e| (e.a, e.b, xs[e.det]))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        // Target rows of each parent, built once for all its pairs.
        let targets = self.spin.parents[..self.nparent]
            .par_iter()
            .map(|parent| {
                parent
                    .entries
                    .iter()
                    .map(|e| (e.det, e.a, e.b))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        // Contracted parent pairs run concurrently, each assigned whole to one worker. Every pair
        // returns its contributions in the row order of its target parent.
        let contracted = self
            .blocks
            .par_iter()
            .filter_map(|block| match block {
                OneBodyBlock::Contracted(block)
                    if (block.target_parent * self.nparent + block.source_parent) % nworker
                        == worker =>
                {
                    let out = block.apply_pair(
                        &self.spin,
                        data,
                        &sources[block.source_parent],
                        &targets[block.target_parent],
                        lambda,
                    );

                    Some((block.target_parent, out))
                }
                _ => None,
            })
            .collect::<Vec<_>>();

        // Sum the pairs of each target parent row by row, in parallel over parents, then add each
        // sum into `y` once.
        let sums = (0..self.nparent)
            .into_par_iter()
            .map(|parent| {
                let mut sum = vec![zero; targets[parent].len()];
                for (_, out) in contracted.iter().filter(|(p, _)| *p == parent) {
                    for (s, &(_, value)) in sum.iter_mut().zip(out) {
                        *s += value;
                    }
                }

                sum
            })
            .collect::<Vec<_>>();

        for (rows, sum) in targets.iter().zip(sums) {
            for (&(det, _, _), value) in rows.iter().zip(sum) {
                y[det] += value;
            }
        }

        Array1::from_vec(y)
    }

    /// Diagonal entries of `F + \lambda S` and `S`, `F_{II} + \lambda S_{II}` and `S_{II}`, from the
    /// diagonals fixed when the operator was built.
    /// # Arguments:
    /// - `self`: Operator holding the unshifted Fock and overlap diagonals.
    /// - `lambda`: Scalar overlap shift in `F + \lambda S`.
    /// # Returns
    /// - `(Array1<T>, Array1<T>)`: Diagonal of `F + \lambda S` and diagonal of `S`.
    pub(crate) fn one_body_diagonals(
        &self,
        lambda: T,
    ) -> (Array1<T>, Array1<T>) {
        let (f_diag, s_diag) = &self.diagonals;
        let m_diag = f_diag.iter().zip(s_diag).map(|(&f, &s)| f + lambda * s);

        (m_diag.collect(), Array1::from_vec(s_diag.clone()))
    }

    /// Evaluate the diagonals `F_{II}` and `S_{II}` of every determinant.
    /// Only same-parent pairs reach the diagonal, and every one is evaluated by the general pair
    /// dispatch: orthogonal Slater-Condon rules for an orthonormal parent, Wick or generalised
    /// Slater-Condon rules otherwise, whatever representation applies the pair. A factorisation
    /// resident on a GPU evaluates them there when it can serve every pair.
    /// # Arguments:
    /// - `self`: Factorisation supplying the parent layout and any resident GPU operator.
    /// - `data`: Shared NOCI data, with Wick intermediates when available.
    /// - `fock`: Current generalised-Fock data.
    /// # Returns
    /// - `(Vec<T>, Vec<T>)`: Diagonal of `F` and diagonal of `S`.
    /// # Panics
    /// - If the GPU evaluation fails.
    fn diagonals(
        &self,
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
    ) -> (Vec<T>, Vec<T>) {
        // The GPU serves every diagonal pair when it holds the Wick intermediates, or when every
        // parent is orthonormal and none needs them.
        #[cfg(feature = "gpu")]
        if let Some(device) = self.device.as_ref()
            && (data.device.is_some()
                || fock
                    .fock_mocache
                    .iter()
                    .all(|cache| cache.orthogonal_slater_condon))
        {
            return device
                .diagonals_device(data)
                .expect("GPU one-body diagonals failed");
        }

        let zero = T::from_real(0.0);
        let ndet = data.space.len();
        let mut f_diag = vec![zero; ndet];
        let mut s_diag = vec![zero; ndet];

        // Every determinant of every parent, in parent order.
        let dets = self.spin.parents[..self.nparent]
            .iter()
            .flat_map(|parent| parent.entries.iter().map(|e| e.det))
            .collect::<Vec<_>>();

        // `F_{II}` and `S_{II}` in chunks of `DOTCHUNK` determinants, one Wick scratch per Rayon
        // worker, each chunk returning its values in determinant order.
        let operator = Fock { fock, shift: 0.0 };
        let values = dets
            .par_chunks(DOTCHUNK)
            .map_init(WickScratchSpin::new, |scratch, chunk| {
                // The diagonal pair `(I, I)` of every determinant in the chunk.
                let pairs = chunk
                    .iter()
                    .map(|&det| DetPair::from_space(data.space, NOCIIndex(det), NOCIIndex(det)))
                    .collect::<Vec<_>>();

                // Both operators over the same pairs, sharing the scratch.
                let mut f = vec![zero; pairs.len()];
                let mut s = vec![zero; pairs.len()];
                calculate_pairs(data, &operator, &pairs, Some(&mut *scratch), &mut f);
                calculate_pairs(data, &Overlap, &pairs, Some(&mut *scratch), &mut s);

                (f, s)
            })
            .collect::<Vec<_>>();

        for (chunk, (f, s)) in dets.chunks(DOTCHUNK).zip(values) {
            for (k, &det) in chunk.iter().enumerate() {
                f_diag[det] = f[k];
                s_diag[det] = s[k];
            }
        }

        (f_diag, s_diag)
    }

    /// Apply same-parent orthogonal `Y^P += (F^{PP}+\lambda S^{PP})D^P` from the tabulated couplings.
    /// Target rows are gathered in parallel, each from the sources it connects to.
    /// # Arguments:
    /// - `self`: Factorisation supplying the parent's target rows.
    /// - `block`: Same-parent orthogonal action data.
    /// - `vectors`: Source determinant vector and output determinant vector to accumulate.
    /// - `lambda`: Scalar overlap shift.
    /// - `partition`: Worker index and worker count for target rows.
    /// # Returns
    /// - `()`: Adds this same-parent contribution into `y`.
    fn apply_one_body_orthogonal<R>(
        &self,
        block: &OrthogonalOneBodyBlock<T>,
        vectors: (&[R], &mut [R]),
        lambda: R,
        partition: (usize, usize),
    ) where
        R: NOCIScalar + From<T>,
    {
        let (x, y) = vectors;
        let zero = R::from_real(0.0);
        let parent = &self.spin.parents[block.parent];
        let (worker, nworker) = partition;

        // `F` and `S` are Hermitian, so each target row `t` gathers
        // `\sum_s (F + \lambda S)_{ts} x_s` over the sources it connects to: those sharing its
        // spin strings and its `\alpha` or `\beta` single excitations. Each row is owned by one
        // worker and written once, so threads never share an output.
        let rows: Vec<(usize, R)> = parent
            .entries
            .par_iter()
            .enumerate()
            .filter(|(_, entry)| entry.a % nworker == worker)
            .map(|(k, entry)| {
                let mut value = zero;

                // Identical occupations contribute `(F + \lambda S)_{ts} x_s`.
                for &(source, f, s) in &block.same[block.same_starts[k]..block.same_starts[k + 1]] {
                    let f = <R as From<T>>::from(f);
                    let s = <R as From<T>>::from(s);
                    value += (f + lambda * s) * x[source];
                }

                // A one-body operator also connects `\alpha` or `\beta` single excitations.
                for &(source, f) in &block.singles[block.starts[k]..block.starts[k + 1]] {
                    value += <R as From<T>>::from(f) * x[source];
                }

                (entry.det, value)
            })
            .collect();

        for (det, value) in rows {
            y[det] += value;
        }
    }

    /// Apply a group of `F^{QP}+\lambda S^{QP}` with two matrix products.
    /// # Arguments:
    /// - `self`: Parent spin strings and the ranks sharing these groups.
    /// - `block`: Ordered rectangles and their optional persistent factors.
    /// - `vectors`: Input `x` and accumulated output `y` in determinant order.
    /// - `data`: Wick intermediates in the original orbital frames.
    /// - `lambda`: Overlap coefficient, including any imaginary shift.
    /// - `scratch`: Two matrix buffers and a reusable transient factor buffer.
    /// # Returns
    /// - `()`: Accumulates the products owned by this rank in determinant order.
    fn apply_one_body_factorised<R: NOCIScalar + From<T>>(
        &self,
        block: &FactorisedOneBodyBlock<T>,
        vectors: (&[R], &mut [R]),
        data: &NOCIData<'_, T>,
        lambda: R,
        scratch: &mut OneBodyScratch<T, R>,
    ) {
        let layout = &block.layout;
        let [s1, s2, t1, t2] = layout.dimensions(&self.spin);
        let parts = R::LANES / T::LANES;
        let alpha = matches!(layout.contraction, OneBodyContraction::AFirst);
        let source = &self.spin.parents[layout.source_parent];
        let target = &self.spin.parents[layout.target_parent];
        let (x, y) = vectors;

        // Store the first spin in direction `PQ` and the second in direction `QP`.
        // For complex orbitals the first GEMM uses `[(C^T)^* A^{PQ}]^*` so that
        // the factors are conjugated before introducing the shift.
        let (a, b) = if let Some(storage) = &block.factors {
            storage.factors()
        } else {
            let (na, nb) = layout.factor_lengths(&self.spin);
            let (a, b) = scratch.factors[..2 * (na + nb)].split_at_mut(2 * na);
            layout.build_factors(&self.spin, data, (a, b));
            (&*a, &*b)
        };
        let (first, second) = if alpha { (a, b) } else { (b, a) };

        // The reverse product starts with the other spin. Only the factors
        // are shared. Each direction uses its own amplitudes and the same `\lambda`.
        let directions = [
            (source, target, alpha, [s1, s2, t1, t2], first, second),
            (target, source, !alpha, [t2, t1, s2, s1], second, first),
        ];
        for &(p, q, spin, [i, j, k, l], left, right) in
            &directions[..1 + usize::from(layout.paired)]
        {
            let c = &mut scratch.coefficients[..parts * i * j];
            pack_coefficients(p, spin, x, i, true, c);
            let u = &mut scratch.product[..parts * 2 * k * j];
            contract_spin(c, left, i, u, false);

            // `Y^Q = (\Theta^F + \lambda \Theta) (B^{QP})^T + \Theta (F^{\beta,QP})^T`.
            let v = &mut scratch.coefficients[..parts * 2 * k * j];
            transform_intermediate(u, v, (k, j), lambda);
            let out = &mut scratch.product[..parts * k * l];
            contract_spin(v, right, 2 * j, out, true);
            unpack_coefficients(q, spin, l, out, y);
        }
    }
}

impl OneBodyLayout {
    /// Count the distinct pairs of strings in each spin table.
    /// # Arguments:
    /// - `self`: Source and target groups.
    /// - `spin`: The compact strings of each group.
    /// # Returns:
    /// - `(usize, usize)`: Numbers of `\alpha` and `\beta` factors before stacking `S` and `F`.
    fn factor_lengths(
        &self,
        spin: &SpinFactorisation,
    ) -> (usize, usize) {
        let (ta, tb) = spin.parent_component_counts(self.target_parent);
        let (sa, sb) = spin.parent_component_counts(self.source_parent);
        (ta * sa, tb * sb)
    }

    /// Build both spin tables once in the same order for storage or immediate use.
    /// # Arguments:
    /// - `self`: The first spin is evaluated from the opposite frame.
    /// - `spin`: Compact target and source strings.
    /// - `data`: Wick intermediates of the original frames.
    /// - `factors`: Output slices for the stacked `\alpha` and `\beta` rows.
    /// # Returns:
    /// - `()`: Writes the two sets of `[S,F]` rows.
    /// # Panics
    /// - If the factorisation was constructed without Wick intermediates.
    fn build_factors<T: NOCIScalar>(
        &self,
        spin: &SpinFactorisation,
        data: &NOCIData<'_, T>,
        factors: (&mut [T], &mut [T]),
    ) {
        let (lp, gp, left) = self.wick;
        let pair = data
            .wicks
            .expect("spin factors require Wick intermediates")
            .pair(lp, gp);
        let target = &spin.parents[self.target_parent];
        let source = &spin.parents[self.source_parent];
        let first = matches!(self.contraction, OneBodyContraction::AFirst);
        for (alpha, out) in [(true, factors.0), (false, factors.1)] {
            let (t, s, bra) = if alpha == first {
                (source, target, !left)
            } else {
                (target, source, left)
            };
            let (reps, sources) = if alpha {
                (&t.areps, &s.a_sources)
            } else {
                (&t.breps, &s.b_sources)
            };
            build_spin_one_body_factors(&pair, reps, sources, (bra, alpha), out);
        }
    }
}

/// Pack `C^P` with one dense row per second-spin string and scalar component.
/// # Arguments:
/// - `source`: Original determinant indices grouped by both spin strings.
/// - `alpha`: Whether `\alpha` is the first spin.
/// - `x`: Coefficients in determinant order.
/// - `s1`: Number of first-spin strings.
/// - `reverse`: Conjugate the coefficients for a reversed first factor table.
/// - `c`: Zero-padded coefficient matrix.
/// # Returns
/// - `()`: Sums repeated occupations into the same coefficient.
pub(super) fn pack_coefficients<T: NOCIScalar, R: NOCIScalar>(
    source: &ParentSpinSpace,
    alpha: bool,
    x: &[R],
    s1: usize,
    reverse: bool,
    c: &mut [T],
) {
    let parts = R::LANES / T::LANES;
    let columns = if alpha {
        &source.entries_by_b
    } else {
        &source.entries_by_a
    };

    // When the first table is in the reverse orientation, use
    // `[(C^T)^* A^{PQ}]^* = C^T (A^{QP})^T`. Real factors act on each plane separately.
    c.par_chunks_mut(parts * s1)
        .zip(columns)
        .for_each(|(row, entries)| {
            row.fill(T::from_real(0.0));
            for &i in entries {
                let e = source.entries[i];
                let j = if alpha { e.a } else { e.b };
                let value = x[e.det];
                let z = T::from_complex(Complex64::new(value.re(), value.im()));
                row[j] += if reverse { z.conj() } else { z };
                if parts == 2 {
                    row[s1 + j] += T::from_real(value.im());
                }
            }
        });
}

/// Contract one spin as `Y = C A` for the reversed first table or `Y = C A^T` for the second.
/// # Arguments:
/// - `c`: Coefficient rows or shifted intermediates.
/// - `a`: Packed factors, stored by source for the first spin and by target for the second.
/// - `k`: Number of contracted spin strings including the stacked operator rows.
/// - `y`: Row-major product.
/// - `trans`: Apply the ordinary transpose to the second table.
/// # Returns
/// - `()`: Writes disjoint tiles of `Y` using the existing Rayon pool.
/// # Panics
/// - If the contracted dimension is zero or the output has the wrong shape.
pub(super) fn contract_spin<T: NOCIScalar>(
    c: &[T],
    a: &[T],
    k: usize,
    y: &mut [T],
    trans: bool,
) {
    let (m, n) = (c.len() / k, a.len() / k);
    let c = ArrayView2::from_shape((m, k), c).unwrap();
    let a = if trans {
        ArrayView2::from_shape((n, k), a).unwrap().reversed_axes()
    } else {
        ArrayView2::from_shape((k, n), a).unwrap()
    };
    let mut y = ArrayViewMut2::from_shape((m, n), y).unwrap();
    if y.is_empty() {
        return;
    }

    // Let each worker own the whole contraction over `k` for a tile of `Y`.
    // Split both axes so a short spin dimension does not serialise a wide product.
    let (height, width) =
        if rayon::current_num_threads() == 1 || y.len().saturating_mul(k) <= 128 * 128 * 128 {
            (m, n)
        } else {
            (
                m.div_ceil(16).next_multiple_of(16).clamp(32, 256),
                n.div_ceil(16).next_multiple_of(16).clamp(32, 384),
            )
        };

    // ndarray can fall back to its internal product for rectangular transposed views.
    // Pass their strides directly to the linked LP64 BLAS for real spin factors.
    let real = TypeId::of::<T>() == TypeId::of::<f64>() && i32::try_from(m.max(n).max(k)).is_ok();
    y.axis_chunks_iter_mut(Axis(0), height)
        .into_par_iter()
        .zip(c.axis_chunks_iter(Axis(0), height))
        .for_each(|(mut strip, rows)| {
            strip
                .axis_chunks_iter_mut(Axis(1), width)
                .into_par_iter()
                .zip(a.axis_chunks_iter(Axis(1), width))
                .for_each(|(mut block, cols)| {
                    if real {
                        // SAFETY: `T` is `f64` and all dimensions fit LP64. The tiles retain
                        // the row strides of the original matrices and cover all `k` entries.
                        // Each mutable output tile is disjoint from all other tiles.
                        unsafe {
                            cblas_dgemm(
                                CblasRowMajor,
                                CblasNoTrans,
                                if trans { CblasTrans } else { CblasNoTrans },
                                block.nrows() as i32,
                                block.ncols() as i32,
                                k as i32,
                                1.0,
                                rows.as_ptr().cast(),
                                k as i32,
                                cols.as_ptr().cast(),
                                (if trans { k } else { n }) as i32,
                                0.0,
                                block.as_mut_ptr().cast(),
                                n as i32,
                            );
                        }
                    } else {
                        general_mat_mul(T::one(), &rows, &cols, T::zero(), &mut block);
                    }
                });
        });
}

/// Transpose the first product and form `[\Theta^F + \lambda\Theta, \Theta]`.
/// # Arguments:
/// - `u`: Overlap and Fock rows for all first-spin targets.
/// - `v`: Rows ready to contract with the second-spin factor table.
/// - `shape`: First-spin targets and second-spin sources.
/// - `lambda`: Overlap shift in the Krylov scalar.
/// # Returns
/// - `()`: Combines the shift before separating the real and imaginary parts.
fn transform_intermediate<T: NOCIScalar, R: NOCIScalar>(
    u: &[T],
    v: &mut [T],
    shape: (usize, usize),
    lambda: R,
) {
    let (t1, s2) = shape;
    let parts = R::LANES / T::LANES;
    let width = 2 * s2 * parts;
    let shift = T::from_complex(Complex64::new(lambda.re(), lambda.im()));
    let eta = T::from_real(lambda.im());

    // Restore the forward factors before applying `\lambda`, which has the same
    // imaginary part in both directions. Tile the transpose for cache locality.
    const TILE: usize = 32;
    v.par_chunks_mut(TILE * width)
        .enumerate()
        .for_each(|(tile, slab)| {
            for j in 0..s2 {
                let offset = 2 * j * parts * t1 + tile * TILE;
                for (i, row) in slab.chunks_exact_mut(width).enumerate() {
                    let k = offset + i;
                    let s = u[k].conj();
                    row[j] = u[k + t1].conj() + shift * s;
                    row[s2 + j] = s;
                    if parts == 2 {
                        let im = u[k + 2 * t1];
                        row[j] -= eta * im;
                        row[2 * s2 + j] = u[k + 3 * t1] + shift * im + eta * s;
                        row[3 * s2 + j] = im;
                    }
                }
            }
        });
}

/// Gather the requested entries of `Y^Q` and restore determinant order.
/// # Arguments:
/// - `target`: Original vector indices and compact spin labels.
/// - `alpha`: Whether `\alpha` is the first spin.
/// - `t2`: Number of second-spin target strings.
/// - `out`: Dense result in chemistry components.
/// - `y`: Accumulator in the Krylov scalar.
/// # Returns
/// - `()`: Adds every retained target once, discarding the padding.
pub(super) fn unpack_coefficients<T: NOCIScalar, R: NOCIScalar + From<T>>(
    target: &ParentSpinSpace,
    alpha: bool,
    t2: usize,
    out: &[T],
    y: &mut [R],
) {
    let parts = R::LANES / T::LANES;
    // Original frames are ordered by determinant index. Grouping filters those lists
    // in order, so the entries for each disjoint output strip form a contiguous range.
    const STRIP: usize = 16384;
    y.par_chunks_mut(STRIP).enumerate().for_each(|(k, chunk)| {
        let offset = k * STRIP;
        let start = target.entries.partition_point(|e| e.det < offset);
        let end = target
            .entries
            .partition_point(|e| e.det < offset + chunk.len());
        for e in &target.entries[start..end] {
            let (first, second) = if alpha { (e.a, e.b) } else { (e.b, e.a) };
            let i = first * parts * t2 + second;
            chunk[e.det - offset] += <R as From<T>>::from(out[i]);
            if parts == 2 {
                chunk[e.det - offset] += R::from_imag(out[i + t2].re());
            }
        }
    });
}

/// Persist the two tables in the same layout as the transient product.
/// # Arguments:
/// - `spin`: Parent spin strings and compact groups.
/// - `data`: Wick intermediates of the original orbital frames.
/// - `storage_plan`: RAM or disk allocation plan.
/// - `layout`: Ordered group pair and Wick orientation.
/// # Returns
/// - `OneBodyFactorStorage<T>`: Both spin tables in the order consumed by the products.
/// # Panics
/// - If the Wick intermediates are absent or the tables cannot be allocated.
fn build_one_body_factor_tables<T: NOCIScalar>(
    spin: &SpinFactorisation,
    data: &NOCIData<'_, T>,
    storage_plan: &mut OneBodyStoragePlan,
    layout: &OneBodyLayout,
) -> OneBodyFactorStorage<T> {
    let (na, nb) = layout.factor_lengths(spin);
    let mut factors =
        storage_plan.allocate::<T>(layout.target_parent, layout.source_parent, na, nb);
    layout.build_factors(spin, data, factors.factors_mut());
    factors.flush();

    factors
}

/// Tabulate the same-parent Slater-Condon couplings for this rank's target rows.
/// # Arguments:
/// - `spin`: Shared determinant-space factorisation.
/// - `parent_id`: Parent `P`.
/// - `space`: Candidate determinant space used for occupations and indices.
/// - `cache`: MO-basis Fock cache for the parent.
/// - `partition`: MPI rank and number of ranks sharing the target rows.
/// # Returns
/// - `OrthogonalOneBodyBlock<T>`: Orthogonal same-parent block.
fn build_orthogonal_one_body_block<T: NOCIScalar>(
    spin: &SpinFactorisation,
    parent_id: usize,
    space: &NOCISpace<T>,
    cache: &FockMOCache<T>,
    partition: (usize, usize),
) -> OrthogonalOneBodyBlock<T> {
    // A local target can couple to sources on any rank. Keep the full occupation
    // lookup until both sets of rows have been built.
    let parent = &spin.parents[parent_id];
    let mut opos = FastMap::default();
    let mut groups = Vec::new();

    for entry in &parent.entries {
        let key = (NOCISpinStringIndex(entry.a), NOCISpinStringIndex(entry.b));
        let group = *opos.entry(key).or_insert_with(|| {
            let index = groups.len();
            groups.push(OrthogonalOccupationGroup {
                targets: Vec::new(),
            });
            index
        });
        groups[group]
            .targets
            .push(OrthogonalTarget { det: entry.det });
    }

    // Both backends assign targets by their `\alpha` string. Empty rows preserve
    // the original target numbering on every rank.
    let occupations = OrthogonalOccupations { opos, groups };
    let (worker, nworker) = partition;
    let mut block = OrthogonalOneBodyBlock {
        parent: parent_id,
        starts: Vec::new(),
        singles: Vec::new(),
        same_starts: Vec::new(),
        same: Vec::new(),
    };

    // Tabulate each target's identical-occupation couplings `(s, F_{ts}, S_{ts})` in compressed
    // rows.
    let rows: Vec<Vec<(usize, T, T)>> = parent
        .entries
        .par_iter()
        .map(|entry| {
            if entry.a % nworker != worker {
                return Vec::new();
            }

            let target = NOCIIndex(entry.det);
            let state = space.spin_string_pair(target);
            let group = &occupations.groups[occupations.opos[&(state.aid, state.bid)]];

            group
                .targets
                .iter()
                .map(|source| {
                    let s = NOCIIndex(source.det);
                    let f = calculate_f_pair_orthogonal(cache, space, target, s);
                    (source.det, f, calculate_s_pair_orthogonal(space, target, s))
                })
                .collect()
        })
        .collect();

    // Row `k` occupies `same[same_starts[k]..same_starts[k + 1]]`.
    block.same_starts = std::iter::once(0)
        .chain(rows.iter().scan(0, |end, row| {
            *end += row.len();
            Some(*end)
        }))
        .collect();
    block.same = rows.into_iter().flatten().collect();

    // Tabulate each target's `\alpha` and `\beta` single-excitation couplings in compressed rows.
    let rows: Vec<Vec<(usize, T)>> = parent
        .entries
        .par_iter()
        .map(|entry| {
            if entry.a % nworker != worker {
                return Vec::new();
            }

            let mut row = Vec::new();
            let target = NOCIIndex(entry.det);
            orthogonal_singles(&occupations, target, space, cache, true, &mut row);
            orthogonal_singles(&occupations, target, space, cache, false, &mut row);

            row
        })
        .collect();

    // Release the source lookup before allocating the contiguous rows.
    drop(occupations);

    // Row `k` occupies `singles[starts[k]..starts[k + 1]]`.
    block.starts = std::iter::once(0)
        .chain(rows.iter().scan(0, |end, row| {
            *end += row.len();
            Some(*end)
        }))
        .collect();
    let count = block.starts[parent.entries.len()];
    block.singles.reserve_exact(count);
    block.singles.extend(rows.into_iter().flatten());

    block
}

/// List the same-parent single-excitation Fock couplings `(s, F_{ts})` of one target row, over the
/// retained sources `s` differing from `t` by one `\alpha` or one `\beta` replacement. Overlaps
/// vanish between distinct determinants of one orthonormal parent.
/// # Arguments:
/// - `orthogonal`: Parent-local occupation lookup.
/// - `target`: Target determinant `t`.
/// - `space`: Candidate determinant space used for occupations and indices.
/// - `cache`: MO-basis Fock cache for the parent.
/// - `alpha`: Whether to replace an `\alpha` orbital rather than a `\beta` orbital.
/// - `out`: Couplings to extend.
/// # Returns
/// - `()`: Appends the couplings of row `t` to `out`.
fn orthogonal_singles<T: NOCIScalar>(
    orthogonal: &OrthogonalOccupations,
    target: NOCIIndex,
    space: &NOCISpace<T>,
    cache: &FockMOCache<T>,
    alpha: bool,
    out: &mut Vec<(usize, T)>,
) {
    let nmo = cache.fa.nrows();

    // The target's spin strings within its parent.
    let state = space.spin_string_pair(target);
    let strings = space.parent_spin_strings(state.parent);

    // The occupation and MO Fock matrix of the replaced spin.
    let (oa, ob) = space.occupations(target);
    let (occ, f_sigma) = if alpha {
        (oa, &cache.fa)
    } else {
        (ob, &cache.fb)
    };

    // Enumerate replacements `i \to a` of the chosen spin, with `i` occupied and `a` virtual,
    // leaving the other spin unchanged.
    for hole in occ.ones() {
        for part in 0..nmo {
            if occ.contains(part) {
                continue;
            }

            let source_occ = (occ & !Bits::bit(hole)) | Bits::bit(part);

            // Retained sources with this occupation, if any.
            let key = if alpha {
                strings.aids.get(&source_occ).map(|&aid| (aid, state.bid))
            } else {
                strings.bids.get(&source_occ).map(|&bid| (state.aid, bid))
            };

            let Some(&opos) = key.and_then(|key| orthogonal.opos.get(&key)) else {
                continue;
            };

            // Measured from a source, the target replaces its `part` by `hole`, so by the
            // Slater-Condon rules `F_{ts} = p F^\sigma_{\text{hole},\text{part}}` with the phase `p`
            // of that replacement; it is shared by every source with this occupation.
            let phase = excitation_phase_bits(source_occ, Bits::bit(part), Bits::bit(hole));
            let f = T::from_real(phase) * f_sigma[(hole, part)];

            out.extend(
                orthogonal.groups[opos]
                    .targets
                    .iter()
                    .map(|source| (source.det, f)),
            );
        }
    }
}

/// Build same-spin `S` and `F` factor rows from prepared Wick pair batches.
/// Independent source spin strings are evaluated together so the widest fixed-rank SIMD kernel can be used.
/// # Arguments:
/// - `pair`: Wick intermediates for the ordered parent pair.
/// - `target_reps`: Target spin-string payloads.
/// - `sources`: Source representatives in packed evaluation order.
/// - `flags`: Whether targets are left determinants and whether to build alpha factors.
/// - `out`: Alternating overlap and Fock rows for the requested targets.
/// # Returns
/// - `()`: Fills `out` factor tables.
fn build_spin_one_body_factors<T: NOCIScalar>(
    pair: &WicksPairView<'_, T>,
    target_reps: &[SpinStringData],
    sources: &SpinStringSources,
    flags: (bool, bool),
    out: &mut [T],
) {
    let nsource = sources.len();
    let (target_left, alpha) = flags;

    out.par_chunks_mut(2 * nsource)
        .zip(target_reps.par_iter())
        .for_each_init(WickScratchSpin::new, |scratch, (row, &target)| {
            let (w, scratch) = if alpha {
                (&pair.aa, &mut scratch.aa)
            } else {
                (&pair.bb, &mut scratch.bb)
            };
            let (overlap, fock) = row.split_at_mut(nsource);
            let factors = SpinFactorRow {
                target,
                sources,
                target_left,
                out: [overlap, fock],
            };
            xw_spin_factor_row(&OneBodyFactor, w, factors, scratch);
        });
}
