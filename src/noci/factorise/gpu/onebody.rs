// noci/factorise/gpu/onebody.rs
//! Apply `y = (F + \lambda S) x` on the GPU in the parent-pair order of `cpu/onebody.rs`.
//! Each `DeviceOneBodyBlock` retains the determinant indices and the data its route needs.
//! Factorised pairs store both spin tables. Transient pairs store spin strings and regenerate
//! rows of those tables from the Wick intermediates in batches. Both use the same two
//! contractions in `onebody.cu`. Orthogonal pairs use compressed rows of couplings, while
//! `DeviceContractedPair` in `gpu/contracted.rs` applies pairs in contraction form.
//! `DeviceGeneratorContractions` batches the generator rows by source parent.
//!
//! `apply_one_body_device` takes and returns vectors resident on the same GPU. The operator keeps
//! the chemistry scalar `T` of the host factorisation. The first application to a vector of
//! Krylov scalar `R` loads the kernels compiled for that pairing of scalars.

// Standard library imports.
use std::ops::Range;
use std::sync::{Arc, OnceLock};

// External crate imports.
use cudarc::driver::{
    CudaFunction, CudaSlice, DeviceRepr, DriverError, LaunchConfig, PushKernelArg,
};

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{DeviceNOCISpace, NOCIIndex, SpinStringData};
use crate::elements::nonorthogonalwicks::DeviceWicks;
use crate::elements::{DeviceOrthogonal, FockData, NOCIData};
use crate::gpu::{BLOCKS, Device, Fatbins, THREADS, WARP, download, fatbins, threads, upload};

// Parent/sibling imports.
use super::super::contracted::{
    DeviceContractedKernels, DeviceContractedPairs, DeviceContractedScratch,
};
use super::super::{FactorEntry, ParentSpinSpace};
use super::generators::DeviceGeneratorContractions;
use super::{
    OneBodyBlock, OneBodyContraction, OneBodyFactorisation, SpinFactorisation,
    TransientOneBodyBlock,
};

/// Kernels of `onebody.cu`, compiled by `build/build.rs`.
const KERNELS: Fatbins = fatbins!("noci/factorise/gpu/onebody");

/// Combined budget for overlap and Fock rows. A single wider row runs on its own.
const FACTORBATCHBYTES: usize = 16 * 1024 * 1024;

/// Determinant layout of one parent pair contracted in factorised form, with the first spin the one
/// contracted first: alpha for alpha-first pairs and beta for beta-first pairs. Factorised and
/// transient pairs share it; only where their factor tables come from differs.
struct DeviceOneBodyLayout {
    /// Number of source first-spin strings.
    n_s1: u64,
    /// Number of target first-spin strings.
    n_t1: u64,
    /// Number of source second-spin strings.
    n_s2: u64,
    /// Start of each source second-spin string's determinants, `n_s2 + 1` entries.
    offsets: CudaSlice<u64>,
    /// First-spin string of each source determinant, grouped by second-spin string.
    first: CudaSlice<u64>,
    /// Vector position of each source determinant, grouped by second-spin string.
    sources: CudaSlice<u64>,
    /// Vector position of each target determinant.
    targets: CudaSlice<u64>,
    /// First-spin string of each target determinant.
    t1: CudaSlice<u64>,
    /// Second-spin string of each target determinant.
    t2: CudaSlice<u64>,
    /// Number of target determinants.
    ntarget: u64,
}

/// Device counterpart of `FactorisedOneBodyBlock`: one factorised parent pair with its stored
/// factor tables.
struct DeviceFactorisedOneBodyBlock<T: NOCIScalar> {
    /// First-spin Fock factors, `n_t1 x n_s1`.
    f1: CudaSlice<T::Device>,
    /// First-spin overlap factors, `n_t1 x n_s1`.
    s1: CudaSlice<T::Device>,
    /// Second-spin Fock factors, `n_t2 x n_s2`.
    f2: CudaSlice<T::Device>,
    /// Second-spin overlap factors, `n_t2 x n_s2`.
    s2: CudaSlice<T::Device>,
    /// Determinant layout.
    layout: DeviceOneBodyLayout,
}

/// Canonical spin string for a transient Wick row, matching `FactorString` in `onebody.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct FactorString {
    /// First (hole, particle) pair in the shared orbital array.
    offset: u64,
    /// Number of substitutions relative to the parent.
    rank: u64,
    /// Fermionic phase of the canonical excitation order.
    phase: f64,
}

// Plain C-layout scalars with the same representation on the device.
unsafe impl DeviceRepr for FactorString {}

/// Excitation descriptors shared by all transient pairs using one spin of one parent.
struct DeviceFactorStrings {
    /// String descriptors in canonical parent order.
    states: CudaSlice<FactorString>,
    /// Ascending (hole, particle) labels of every string, starting at its offset.
    orbitals: CudaSlice<[u8; 2]>,
    /// Maximum excitation rank, used to size the generic Wick workspace.
    max_rank: usize,
}

/// Strings for one spin contraction and the order needed by its runtime-rank evaluator.
struct DeviceTransientSpin {
    /// Spin strings labelling the factor rows.
    targets: Arc<DeviceFactorStrings>,
    /// Spin strings labelling the factor columns.
    sources: Arc<DeviceFactorStrings>,
    /// Largest runtime contraction order, zero for fixed ranks.
    scratch_order: u64,
}

/// Device counterpart of `TransientOneBodyBlock`: one factorised parent pair whose factor tables
/// are regenerated from the Wick intermediates in batches of target rows.
struct DeviceTransientOneBodyBlock {
    /// Ordered reference pair `x * nref + w` of the Wick intermediates.
    pair: u64,
    /// Whether the target strings are the bra of the reference pair.
    target_left: bool,
    /// First spin, `0` for alpha-first pairs and `1` for beta-first pairs.
    spin: usize,
    /// First and second spin contractions in the order chosen by the CPU.
    spins: [DeviceTransientSpin; 2],
    /// Start of each second-spin string's target determinants, plus the final end offset.
    target_offsets: Vec<usize>,
    /// Determinant layout.
    layout: DeviceOneBodyLayout,
}

/// Device counterpart of `OrthogonalOneBodyBlock`: one same-parent orthogonal pair, as compressed
/// rows over its target determinants.
struct DeviceOrthogonalOneBodyBlock<T: NOCIScalar> {
    /// Start of each row's single couplings, `ntarget + 1` entries.
    single_offsets: CudaSlice<u64>,
    /// Source position of each single coupling.
    single_source: CudaSlice<u64>,
    /// Fock element of each single coupling.
    single_f: CudaSlice<T::Device>,
    /// Start of each row's identical-occupation terms, `ntarget + 1` entries.
    same_offsets: CudaSlice<u64>,
    /// Source position of each identical-occupation term.
    same_source: CudaSlice<u64>,
    /// Fock element of each identical-occupation term.
    same_f: CudaSlice<T::Device>,
    /// Overlap element of each identical-occupation term.
    same_s: CudaSlice<T::Device>,
    /// Vector position of each target determinant.
    targets: CudaSlice<u64>,
    /// Alpha string of each target determinant, which decides the worker applying its row.
    alphas: CudaSlice<u64>,
    /// Number of target determinants.
    ntarget: u64,
}

/// Device counterpart of `OneBodyBlock`: one parent pair.
enum DeviceOneBodyBlock<T: NOCIScalar> {
    /// Spin-factorised nonorthogonal pair with stored tables.
    Factorised(Box<DeviceFactorisedOneBodyBlock<T>>),
    /// Spin-factorised nonorthogonal pair with regenerated tables.
    Transient(Box<DeviceTransientOneBodyBlock>),
    /// Index into the packed pairs and the ordered parent-pair index for MPI.
    Contracted(usize, usize),
    /// Same-parent orthogonal pair.
    Orthogonal(Box<DeviceOrthogonalOneBodyBlock<T>>),
}

/// Work buffers, the counterpart of `OneBodyScratch`, in the Krylov scalar `R`.
pub(crate) struct DeviceOneBodyScratch<T: NOCIScalar, R: NOCIScalar> {
    /// Intermediates in the chemistry scalar for ordinary pairs and generators.
    contracted: Option<DeviceContractedScratch<T>>,
    /// Contraction buffers for selected-generator pairs.
    generators: Option<DeviceContractedScratch<T>>,
    /// First contraction `T^F` of the current factorised pair, sized for the largest pair.
    first_f: CudaSlice<R::Device>,
    /// First contraction `T^S` of the current factorised pair, sized for the largest pair.
    first_s: CudaSlice<R::Device>,
}

/// Workspace shared by all row batches and both spin contractions of one application.
struct DeviceTransientRows<T: NOCIScalar> {
    /// Fock factors in row-major order `[t - t_{\text{start}}, s]` for target `t` and source `s`.
    f: CudaSlice<T::Device>,
    /// Overlap factors in the same row order as the Fock factors.
    s: CudaSlice<T::Device>,
    /// Wick scratch of every thread of the factor-row grid.
    wick: CudaSlice<T::Device>,
}

/// The kernels of `onebody.cu` and `gpu/contracted.cu` compiled for one Krylov scalar.
struct DeviceOneBodyKernels {
    /// Kernel `apply_one_body_factorised_first`.
    first: CudaFunction,
    /// Kernel `apply_one_body_factorised_second`.
    second: CudaFunction,
    /// Kernel `apply_one_body_orthogonal`.
    orthogonal: CudaFunction,
    /// Kernel `build_spin_one_body_factor_rows`.
    factors: CudaFunction,
    /// Kernel `diagonals`.
    diagonals: CudaFunction,
    /// Kernels of the contraction form with their cuBLAS handle.
    contracted: DeviceContractedKernels,
}

/// The spin-factorised one-body operator on a GPU.
pub(crate) struct DeviceOneBodyFactorisation<T: NOCIScalar> {
    /// GPU and the stream every transfer and launch is issued on.
    pub(crate) device: Device,
    /// Parent pairs in the host factorisation's order.
    blocks: Vec<DeviceOneBodyBlock<T>>,
    /// Cross-frame generator pairs already assigned to this MPI rank.
    generators: Option<DeviceGeneratorContractions<T>>,
    /// Slater-Condon integrals of the orthonormal parents under the factorisation's Fock, read by
    /// the diagonal pairs.
    orthogonal: DeviceOrthogonal<T>,
    /// Length of the determinant vectors.
    n: usize,
    /// Original pairs in contraction form, indexed by their position in the operator.
    contracted: Option<DeviceContractedPairs<T>>,
    /// Same row assignment as the host factorisation for the remaining Wick products.
    factor_partition: (usize, usize),
    /// Largest first contraction `n_t1 x n_s2` of any factorised or transient pair.
    nscratch: usize,
    /// Entries per factor buffer, sufficient for a batch of either spin of any transient pair.
    batch_entries: usize,
    /// Largest contraction order of any transient pair.
    lmax: usize,
    /// Blocks of the factor-row grid.
    grid: u32,
    /// Kernels for real and for complex Krylov vectors, loaded when first applied.
    kernels: [OnceLock<DeviceOneBodyKernels>; 2],
}

impl DeviceFactorStrings {
    /// Upload the host's excitation cache, expanding higher ranks once from their complete masks.
    /// # Arguments:
    /// - `device`: GPU receiving the string data.
    /// - `reps`: Spin strings in the parent layout.
    /// # Returns:
    /// - `Result<Self, DriverError>`: Device descriptors and contiguous orbital labels.
    /// # Errors:
    /// - Allocation or transfer of the device data fails.
    fn new(
        device: &Device,
        reps: &[SpinStringData],
    ) -> Result<Self, DriverError> {
        let mut states = Vec::with_capacity(reps.len());
        let mut orbitals = Vec::new();
        let mut max_rank = 0;

        // Each descriptor points to its first substitution. The kernel applies the
        // cached phase once, regardless of how the orbital labels were obtained.
        for rep in reps {
            let cache = &rep.cache;
            let rank = usize::from(cache.rank);
            max_rank = max_rank.max(rank);

            states.push(FactorString {
                offset: orbitals.len() as u64,
                rank: rank as u64,
                phase: rep.phase,
            });

            // A string beyond the cache capacity needs all substitutions from its masks.
            // Iterating both masks in ascending order preserves the CPU's canonical pairing.
            if rank <= cache.holes.len() {
                orbitals.extend((0..rank).map(|k| [cache.holes[k], cache.particles[k]]));
            } else {
                orbitals.extend(
                    rep.excitation
                        .holes
                        .ones()
                        .zip(rep.excitation.parts.ones())
                        .map(|(hole, particle)| [hole as u8, particle as u8]),
                );
            }
        }

        // Keep a valid base pointer even when all strings are unexcited.
        if orbitals.is_empty() {
            orbitals.push([0, 0]);
        }

        Ok(Self {
            states: device.stream.clone_htod(&states)?,
            orbitals: device.stream.clone_htod(&orbitals)?,
            max_rank,
        })
    }
}

impl DeviceOneBodyLayout {
    /// Upload the determinant layout of one parent pair contracted in factorised form, with the
    /// sources grouped by second-spin string so column `s_2` of `D_{s_1 s_2}` is contiguous.
    /// # Arguments:
    /// - `device`: GPU to upload to.
    /// - `parents`: Target parent `Q` and source parent `P`.
    /// - `alpha`: Whether alpha is the first spin.
    /// - `target_entries`: Targets in the order consumed by the second contraction.
    /// # Returns:
    /// - `Result<DeviceOneBodyLayout, DriverError>`: The layout on the GPU.
    /// # Errors:
    /// - Allocation or transfer of the device data fails.
    fn new(
        device: &Device,
        parents: (&ParentSpinSpace, &ParentSpinSpace),
        alpha: bool,
        target_entries: impl Iterator<Item = FactorEntry>,
    ) -> Result<Self, DriverError> {
        let stream = &device.stream;
        let (target, source) = parents;

        // Index arrays are uploaded as `u64`, and each `(a, b)` string pair is reordered into
        // `(first, second)` spin order.
        let index = |values: Vec<usize>| values.into_iter().map(|v| v as u64).collect::<Vec<u64>>();
        let split = |a: usize, b: usize| if alpha { (a, b) } else { (b, a) };

        // String counts in first/second spin order.
        let (n_s1, n_t1, n_s2) = if alpha {
            (source.areps.len(), target.areps.len(), source.breps.len())
        } else {
            (source.breps.len(), target.breps.len(), source.areps.len())
        };

        // Sources grouped by their second-spin string, with their first-spin strings.
        let mut grouped = vec![Vec::new(); n_s2];
        for entry in &source.entries {
            let (first, second) = split(entry.a, entry.b);
            grouped[second].push((first, entry.det));
        }

        // Flatten the groups into compressed columns, `offsets[s_2]..offsets[s_2 + 1]` of
        // `first` and `sources` being the sources of second-spin string `s_2`.
        let mut offsets = vec![0usize];
        let (mut first, mut sources) = (Vec::new(), Vec::new());
        for group in &grouped {
            for &(s1, det) in group {
                first.push(s1);
                sources.push(det);
            }
            offsets.push(first.len());
        }

        // Preserve the caller's order so a transient batch can slice all three arrays
        // with the same range of target determinants.
        let (mut targets, mut t1, mut t2) = (Vec::new(), Vec::new(), Vec::new());
        for entry in target_entries {
            let (first, second) = split(entry.a, entry.b);
            targets.push(entry.det);
            t1.push(first);
            t2.push(second);
        }

        // Upload the layout.
        Ok(Self {
            n_s1: n_s1 as u64,
            n_t1: n_t1 as u64,
            n_s2: n_s2 as u64,
            offsets: stream.clone_htod(&index(offsets))?,
            first: stream.clone_htod(&index(first))?,
            sources: stream.clone_htod(&index(sources))?,
            ntarget: targets.len() as u64,
            targets: stream.clone_htod(&index(targets))?,
            t1: stream.clone_htod(&index(t1))?,
            t2: stream.clone_htod(&index(t2))?,
        })
    }
}

impl<T: NOCIScalar> DeviceOneBodyFactorisation<T> {
    /// Upload a one-body factorisation to this rank's GPU. Returns `None` when the factorisation
    /// cannot run there, with transient pairs but without the Wick intermediates on the GPU.
    /// # Arguments:
    /// - `one_body`: Host factorisation, with its factor tables built.
    /// - `data`: Shared NOCI data over the determinant space the factorisation was built on.
    /// - `fock`: Fock data the factorisation was built from.
    /// # Returns:
    /// - `Option<Result<DeviceOneBodyFactorisation<T>, DriverError>>`: The device operator, a driver
    ///   error, or `None` when the factorisation stays on the host.
    /// # Errors
    /// - If the device cannot be opened or the operator cannot be uploaded.
    pub(super) fn new(
        one_body: &OneBodyFactorisation<T>,
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
    ) -> Option<Result<Self, DriverError>> {
        // Only transient pairs need resident Wick intermediates to regenerate factor rows.
        let supported = one_body.blocks.iter().all(|block| match block {
            OneBodyBlock::Factorised(_)
            | OneBodyBlock::Orthogonal(_)
            | OneBodyBlock::Contracted(_) => true,
            OneBodyBlock::Transient(_) => data.device.is_some(),
        });
        if !supported {
            return None;
        }

        Some(Self::upload(one_body, data, fock))
    }

    /// Upload every parent pair.
    /// # Arguments:
    /// - `one_body`: Host factorisation.
    /// - `data`: Shared NOCI data over the determinant space the factorisation was built on.
    /// - `fock`: Fock data the factorisation was built from.
    /// # Returns:
    /// - `Result<DeviceOneBodyFactorisation<T>, DriverError>`: The device operator.
    /// # Errors:
    /// - The device cannot allocate or copy the operator data.
    fn upload(
        one_body: &OneBodyFactorisation<T>,
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
    ) -> Result<Self, DriverError> {
        let device = Device::new()?;
        let stream = &device.stream;
        let n = data.space.len();

        // Index arrays are uploaded as `u64`.
        let index = |values: Vec<usize>| values.into_iter().map(|v| v as u64).collect::<Vec<u64>>();

        // All pairs reuse the same buffers, sized for the largest first contraction,
        // transient factor batch and Wick contraction order respectively.
        let mut blocks = Vec::with_capacity(one_body.blocks.len());
        let (mut nscratch, mut batch_entries, mut lmax) = (0, 0, 0);

        // A parent can occur on either side of several pairs. Keep one copy of its
        // string descriptors per spin and share it between those pairs.
        let mut strings = vec![[None, None]; one_body.spin.nparents()];
        let mut spin_strings =
            |parent: usize, spin: usize| -> Result<Arc<DeviceFactorStrings>, DriverError> {
                let slot = &mut strings[parent][spin];
                if let Some(cached) = slot.as_ref() {
                    return Ok(Arc::clone(cached));
                }

                // Only spins used in transient contractions need orbital labels.
                let p = &one_body.spin.parents[parent];
                let reps = if spin == 0 { &p.areps } else { &p.breps };
                let cached = DeviceFactorStrings::new(&device, reps)?;

                Ok(Arc::clone(slot.insert(Arc::new(cached))))
            };

        let mut contracted = Vec::new();

        // Keep the CPU block order so each pair contributes to the same targets in turn.
        for block in &one_body.blocks {
            match block {
                OneBodyBlock::Factorised(block) => {
                    // Parents and stored tables `F^\alpha`, `S^\alpha`, `F^\beta`, `S^\beta`.
                    let parents = (
                        &one_body.spin.parents[block.target_parent],
                        &one_body.spin.parents[block.source_parent],
                    );
                    let (sa, fa, sb, fb) = block.factors.factors();

                    // Label the tables by contraction order to match the determinant layout.
                    let alpha = matches!(block.contraction, OneBodyContraction::AFirst);
                    let ((f1, s1), (f2, s2)) = if alpha {
                        ((fa, sa), (fb, sb))
                    } else {
                        ((fb, sb), (fa, sa))
                    };

                    // The first contraction `T^F_{t_1 s_2}` is `n_t1 x n_s2`.
                    let layout = DeviceOneBodyLayout::new(
                        &device,
                        parents,
                        alpha,
                        parents.0.entries.iter().copied(),
                    )?;
                    nscratch = nscratch.max((layout.n_t1 * layout.n_s2) as usize);

                    blocks.push(DeviceOneBodyBlock::Factorised(Box::new(
                        DeviceFactorisedOneBodyBlock {
                            f1: upload(stream, f1)?,
                            s1: upload(stream, s1)?,
                            f2: upload(stream, f2)?,
                            s2: upload(stream, s2)?,
                            layout,
                        },
                    )));
                }
                OneBodyBlock::Transient(block) => {
                    // Empty parent blocks have no source amplitudes or no targets to update.
                    let (target, source) = (
                        &one_body.spin.parents[block.target_parent],
                        &one_body.spin.parents[block.source_parent],
                    );
                    if target.entries.is_empty() || source.entries.is_empty() {
                        continue;
                    }

                    // Wick matrices use the earlier parent as bra. If the target is the ket,
                    // the factor kernel conjugates both elements to recover target-source order.
                    let (lp, gp, target_left) = block.wick;

                    // Group targets by the second spin. In an alpha-first contraction,
                    // every determinant in one group consumes the same beta factor row.
                    let alpha = matches!(block.contraction, OneBodyContraction::AFirst);
                    let (groups, n_t2) = if alpha {
                        (&target.entries_by_b, target.breps.len())
                    } else {
                        (&target.entries_by_a, target.areps.len())
                    };

                    // A batch of rows `[i, j)` owns the contiguous target range
                    // `target_offsets[i]..target_offsets[j]`. Empty groups have zero width.
                    let mut target_offsets = Vec::with_capacity(n_t2 + 1);
                    let mut count = 0;
                    for group in groups {
                        target_offsets.push(count);
                        count += group.len();
                    }
                    target_offsets.resize(n_t2 + 1, count);

                    // Recover both string indices in group order while retaining each
                    // determinant's original position in the output vector.
                    let entries = groups.iter().flatten().map(|&k| target.entries[k]);
                    let layout =
                        DeviceOneBodyLayout::new(&device, (target, source), alpha, entries)?;

                    // Spin indices are 0 for alpha and 1 for beta on both sides of the pair.
                    let first = usize::from(!alpha);
                    let mut spin_block = |spin| -> Result<_, DriverError> {
                        let targets = spin_strings(block.target_parent, spin)?;
                        let sources = spin_strings(block.source_parent, spin)?;

                        // Each target row spans all source strings. The two spins reuse
                        // the larger batch allocation for both Fock and overlap factors.
                        let (nt, ns) = (targets.states.len(), sources.states.len());
                        batch_entries =
                            batch_entries.max(ns * nt.min(factor_batch_rows::<T::Device>(ns)));

                        // Fixed ranks use local arrays. Otherwise the largest Wick matrix
                        // has order `L = \max r_{\text{target}} + \max r_{\text{source}}`.
                        let scratch_order =
                            if targets.max_rank.max(sources.max_rank) > crate::config::MAXEXCIT {
                                targets.max_rank + sources.max_rank
                            } else {
                                0
                            };
                        lmax = lmax.max(scratch_order);

                        Ok(DeviceTransientSpin {
                            targets,
                            sources,
                            scratch_order: scratch_order as u64,
                        })
                    };

                    // The complete first contraction survives all batches of the second spin.
                    let spins = [spin_block(first)?, spin_block(1 - first)?];
                    nscratch = nscratch.max((layout.n_t1 * layout.n_s2) as usize);

                    blocks.push(DeviceOneBodyBlock::Transient(Box::new(
                        DeviceTransientOneBodyBlock {
                            pair: (lp * one_body.nparent + gp) as u64,
                            target_left,
                            spin: first,
                            spins,
                            target_offsets,
                            layout,
                        },
                    )));
                }
                OneBodyBlock::Orthogonal(block) => {
                    let parent = &one_body.spin.parents[block.parent];

                    // The host's compressed rows of single couplings `F_{ts}` and of
                    // identical-occupation terms `F_{ts}` and `S_{ts}`, split by field.
                    let single_offsets = block.starts.clone();
                    let (single_source, single_f): (Vec<usize>, Vec<T>) =
                        block.singles.iter().copied().unzip();
                    let same_offsets = block.same_starts.clone();
                    let mut same_source = Vec::with_capacity(block.same.len());
                    let mut same_f = Vec::with_capacity(block.same.len());
                    let mut same_s = Vec::with_capacity(block.same.len());
                    for &(source, f, s) in &block.same {
                        same_source.push(source);
                        same_f.push(f);
                        same_s.push(s);
                    }

                    // Target positions and the alpha strings that assign rows to workers.
                    let targets = parent.entries.iter().map(|e| e.det).collect::<Vec<_>>();
                    let alphas = parent.entries.iter().map(|e| e.a).collect::<Vec<_>>();

                    // Upload the compressed rows.
                    blocks.push(DeviceOneBodyBlock::Orthogonal(Box::new(
                        DeviceOrthogonalOneBodyBlock {
                            single_offsets: stream.clone_htod(&index(single_offsets))?,
                            single_source: stream.clone_htod(&index(single_source))?,
                            single_f: upload(stream, &single_f)?,
                            same_offsets: stream.clone_htod(&index(same_offsets))?,
                            same_source: stream.clone_htod(&index(same_source))?,
                            same_f: upload(stream, &same_f)?,
                            same_s: upload(stream, &same_s)?,
                            ntarget: targets.len() as u64,
                            targets: stream.clone_htod(&index(targets))?,
                            alphas: stream.clone_htod(&index(alphas))?,
                        },
                    )));
                }
                OneBodyBlock::Contracted(block) => {
                    let owner = block.target_parent * one_body.nparent + block.source_parent;
                    blocks.push(DeviceOneBodyBlock::Contracted(contracted.len(), owner));
                    contracted.push(vec![block]);
                }
            }
        }
        let contracted = if contracted.is_empty() {
            None
        } else {
            Some(DeviceContractedPairs::new(
                stream,
                &one_body.spin,
                contracted,
            )?)
        };
        let generators = one_body
            .generators
            .as_ref()
            .map(|host| DeviceGeneratorContractions::new(stream, host))
            .transpose()?;

        // The factor-row grid launches up to `BLOCKS` blocks per multiprocessor, and the
        // diagonal pairs of orthonormal parents read their Slater-Condon integrals.
        let grid = (BLOCKS * device.sms).max(1) as u32;
        let orthogonal = DeviceOrthogonal::build_fock_mo_cache_device(stream, fock.fock_mocache)?;

        Ok(Self {
            kernels: [OnceLock::new(), OnceLock::new()],
            orthogonal,
            device,
            blocks,
            generators,
            n,
            contracted,
            factor_partition: one_body.factor_partition,
            nscratch,
            batch_entries,
            lmax,
            grid,
        })
    }

    /// The kernels for Krylov scalar `R`, loaded the first time a vector of that scalar is
    /// applied.
    /// # Arguments:
    /// - `self`: Device operator.
    /// # Returns:
    /// - `Result<&DeviceOneBodyKernels, DriverError>`: The kernels compiled for `T` and `R`.
    /// # Errors:
    /// - The module or one of its required kernels cannot be loaded.
    fn kernels<R: NOCIScalar>(&self) -> Result<&DeviceOneBodyKernels, DriverError> {
        // Real Krylov scalars take slot `0` and complex ones slot `1`.
        let slot = &self.kernels[R::LANES - 1];
        if let Some(kernels) = slot.get() {
            return Ok(kernels);
        }

        // Load the fatbin compiled for this `(T, R)` pairing.
        let module = self.device.load(KERNELS.select::<T, R>())?;
        let kernels = DeviceOneBodyKernels {
            first: module.load_function("apply_one_body_factorised_first")?,
            second: module.load_function("apply_one_body_factorised_second")?,
            orthogonal: module.load_function("apply_one_body_orthogonal")?,
            factors: module.load_function("build_spin_one_body_factor_rows")?,
            diagonals: module.load_function("diagonals")?,
            contracted: DeviceContractedKernels::new::<T, R>(&self.device)?,
        };

        Ok(slot.get_or_init(|| kernels))
    }

    /// Allocate the work buffers, the counterpart of `OneBodyFactorisation::scratch`.
    /// # Arguments:
    /// - `self`: Device operator.
    /// # Returns:
    /// - `Result<DeviceOneBodyScratch<T,R>, DriverError>`: Zeroed buffers.
    /// # Errors:
    /// - Workspace for the contraction cannot be allocated.
    pub(super) fn scratch_device<R: NOCIScalar>(
        &self
    ) -> Result<DeviceOneBodyScratch<T, R>, DriverError> {
        let stream = &self.device.stream;

        Ok(DeviceOneBodyScratch {
            contracted: self
                .contracted
                .as_ref()
                .map(|v| v.scratch_device(stream))
                .transpose()?,
            generators: self
                .generators
                .as_ref()
                .map(|v| v.scratch_device(stream))
                .transpose()?,
            first_f: stream.alloc_zeros(self.nscratch.max(1))?,
            first_s: stream.alloc_zeros(self.nscratch.max(1))?,
        })
    }

    /// Apply `y = (F + \lambda S) x` on the GPU, the counterpart of
    /// `OneBodyFactorisation::apply_one_body`. Rows and contracted pairs are shared among workers
    /// as on the host.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `wicks`: Wick intermediates on the GPU, needed by transient pairs.
    /// - `x`: Source determinant vector on the GPU.
    /// - `lambda`: Overlap shift `\lambda`.
    /// - `scratch`: Work buffers.
    /// - `partition`: Worker index and worker count for target rows.
    /// # Returns:
    /// - `Result<CudaSlice<R::Device>, DriverError>`: The partial or complete product `y` on the
    ///   GPU.
    /// # Panics
    /// - If a transient pair lacks Wick intermediates or factor buffers, or the worker count is zero.
    /// # Errors:
    /// - A device operation fails during the contraction.
    pub(crate) fn apply_one_body_device<R: NOCIScalar + From<T>>(
        &self,
        wicks: Option<&DeviceWicks<T>>,
        x: &CudaSlice<R::Device>,
        lambda: R,
        scratch: &mut DeviceOneBodyScratch<T, R>,
        partition: (usize, usize),
    ) -> Result<CudaSlice<R::Device>, DriverError> {
        let kernels = self.kernels::<R>()?;
        let stream = &self.device.stream;

        // The product `y = (F + \lambda S) x`, accumulated pair by pair over this worker's rows.
        let mut y = stream.alloc_zeros(self.n)?;
        let (worker, nworker) = partition;

        // Both spins reuse the same factor buffers. Each thread evaluating runtime ranks
        // needs `6 L^2` scalars for one spin's contraction, cofactor and LU matrices.
        let mut rows = if self.batch_entries > 0 {
            let lmax = self.lmax;
            let wick = 6 * lmax * lmax * self.grid as usize * THREADS as usize;

            Some(DeviceTransientRows::<T> {
                f: stream.alloc_zeros(self.batch_entries)?,
                s: stream.alloc_zeros(self.batch_entries)?,
                wick: stream.alloc_zeros(wick.max(1))?,
            })
        } else {
            None
        };

        // Launches run in order on one stream, so the pairs' additions into `y` never overlap.
        for block in &self.blocks {
            match block {
                DeviceOneBodyBlock::Factorised(block) => {
                    // Stored tables cover all target rows in one batch. Form both
                    // `T^F = F_1 D` and `T^S = S_1 D` from the source amplitudes.
                    self.contract_first(
                        kernels,
                        &block.layout,
                        (&block.f1, &block.s1),
                        x,
                        0..block.layout.n_t1,
                        scratch,
                        self.factor_partition,
                    )?;

                    // Combine the two intermediates with the second spin's tables.
                    self.contract_second(
                        kernels,
                        &block.layout,
                        (&block.f2, &block.s2),
                        &mut y,
                        lambda,
                        0,
                        0..block.layout.ntarget as usize,
                        scratch,
                        self.factor_partition,
                    )?;
                }
                DeviceOneBodyBlock::Transient(block) => {
                    let wicks = wicks.expect("transient pairs need the Wick intermediates");
                    let rows = rows.as_mut().expect("transient pairs need factor rows");

                    self.apply_one_body_transient_device(
                        kernels,
                        block,
                        wicks,
                        rows,
                        (x, &mut y),
                        lambda,
                        scratch,
                        self.factor_partition,
                    )?;
                }
                // Each contracted pair is applied whole by one worker.
                DeviceOneBodyBlock::Contracted(index, owner) if owner % nworker == worker => {
                    self.contracted
                        .as_ref()
                        .expect("contracted pairs")
                        .apply_device::<R>(
                            &kernels.contracted,
                            stream,
                            (x, &mut y),
                            lambda,
                            scratch.contracted.as_mut().expect("contracted scratch"),
                            Some(*index),
                        )?;
                }
                DeviceOneBodyBlock::Contracted(..) => {}
                DeviceOneBodyBlock::Orthogonal(block) => self.apply_one_body_orthogonal_device(
                    kernels,
                    block,
                    (x, &mut y),
                    lambda,
                    partition,
                )?,
            }
        }

        if let Some(generators) = &self.generators {
            generators.apply_device(
                &kernels.contracted,
                stream,
                x,
                &mut y,
                lambda,
                scratch.generators.as_mut().expect("generator scratch"),
            )?;
        }

        Ok(y)
    }

    /// Diagonals `F_{II}` and `S_{II}` of every determinant, the counterpart of
    /// `OneBodyFactorisation::diagonals`, by the general pair dispatch. The
    /// Wick route needs the intermediates on the GPU, so without them every parent must be
    /// orthonormal.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `data`: Shared NOCI data with the GPU copy of the Wick intermediates, if any.
    /// # Returns:
    /// - `Result<(Vec<T>, Vec<T>), DriverError>`: Diagonal of `F` and diagonal of `S`.
    /// # Errors:
    /// - A diagonal kernel or a transfer of the results fails.
    pub(crate) fn diagonals_device(
        &self,
        data: &NOCIData<'_, T>,
    ) -> Result<(Vec<T>, Vec<T>), DriverError> {
        let kernels = self.kernels::<T>()?;
        let stream = &self.device.stream;
        let ndet = data.space.len();

        // The coupling and diagonal kernels use the same determinant records. Outside
        // SNOCI the factorisation may also be built without precomputed coupling rows.
        let owned;
        let rows = if let Some(rows) = data.device_space {
            rows
        } else {
            let indices = (0..ndet).map(NOCIIndex).collect::<Vec<_>>();
            owned = DeviceNOCISpace::new(stream, data.space, &indices)?;
            &owned
        };
        let rank = rows.rank;

        // A diagonal pair contracts both strings of a spin, so `L = 2 \max(\text{rank})`, with
        // `11 L^2 + 2 L` Wick scratch entries for every thread of the grid.
        let lmax = (2 * rank).max(1);
        let wick = (11 * lmax * lmax + 2 * lmax) * self.grid as usize * THREADS as usize;

        // Allocate the Wick scratch and both diagonals.
        let mut scratch = stream.alloc_zeros::<T::Device>(wick)?;
        let mut f_diag = stream.alloc_zeros::<T::Device>(ndet.max(1))?;
        let mut s_diag = stream.alloc_zeros::<T::Device>(ndet.max(1))?;

        // Kernel scalars and the grid-stride launch over the factor-row grid.
        let (ndet64, lmax64) = (ndet as u64, lmax as u64);
        let config = LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };

        // Without the Wick intermediates on the GPU the Wick route is never taken, and null
        // pointers stand in for them.
        let none = 0u64;
        let nref = data.device.map_or(0, |wicks| wicks.nref as u64);

        // Evaluate `F_{II}` and `S_{II}` of every determinant.
        let mut launch = stream.launch_builder(&kernels.diagonals);
        match data.device {
            Some(wicks) => {
                launch.arg(&wicks.pairs).arg(&wicks.combinations);
                launch.arg(&nref).arg(&wicks.slab)
            }
            None => launch.arg(&none).arg(&none).arg(&none).arg(&none),
        };
        launch
            .arg(&self.orthogonal.parents)
            .arg(&self.orthogonal.integrals);
        launch.arg(&rows.determinants).arg(&ndet64);
        launch.arg(&mut scratch).arg(&lmax64);
        launch.arg(&mut f_diag).arg(&mut s_diag);
        unsafe { launch.launch(config) }?;

        // Download both diagonals, dropping the padding of an empty space.
        let mut f_diag = download(stream, &f_diag)?;
        let mut s_diag = download(stream, &s_diag)?;
        f_diag.truncate(ndet);
        s_diag.truncate(ndet);

        Ok((rows.unsort(f_diag, 0), rows.unsort(s_diag, 0)))
    }

    /// Contract `(F_1 D, S_1 D)` for the global target `rows` into `scratch`.
    /// Row zero of each factor buffer corresponds to `rows.start`. The two intermediates keep
    /// global row indices so the second contraction can gather any owned first-spin row.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `kernels`: Kernels for this scalar combination.
    /// - `layout`: String and determinant indices of the parent pair.
    /// - `factors`: First-spin tables `(F_1, S_1)` for the current batch.
    /// - `x`: Input amplitudes.
    /// - `rows`: First-spin target rows in the current batch.
    /// - `scratch`: Intermediates for the second contraction.
    /// - `partition`: Worker index and number of workers.
    /// # Returns:
    /// - `Result<(), DriverError>`: Writes the two first-spin intermediates.
    /// # Errors:
    /// - The first-spin contraction kernel cannot be launched.
    #[allow(clippy::too_many_arguments)]
    fn contract_first<R: NOCIScalar>(
        &self,
        kernels: &DeviceOneBodyKernels,
        layout: &DeviceOneBodyLayout,
        factors: (&CudaSlice<T::Device>, &CudaSlice<T::Device>),
        x: &CudaSlice<R::Device>,
        rows: Range<u64>,
        scratch: &mut DeviceOneBodyScratch<T, R>,
        partition: (usize, usize),
    ) -> Result<(), DriverError> {
        let (worker, nworker) = (partition.0 as u64, partition.1 as u64);
        let count = rows.end - rows.start;

        // Gather each nonzero column of the source matrix D from its compressed
        // determinant indices. The factor tables begin at local row zero.
        let mut launch = self.device.stream.launch_builder(&kernels.first);
        launch.arg(factors.0).arg(factors.1).arg(&layout.n_s1);
        launch
            .arg(&layout.offsets)
            .arg(&layout.first)
            .arg(&layout.sources);

        // One thread writes both products at the global index `(t_1, s_2)`.
        launch.arg(x).arg(&rows.start).arg(&count).arg(&layout.n_s2);
        launch.arg(&worker).arg(&nworker);
        launch.arg(&mut scratch.first_f).arg(&mut scratch.first_s);
        unsafe { launch.launch(threads((count * layout.n_s2) as usize)) }?;

        Ok(())
    }

    /// Accumulate the targets that use these second-spin rows, one warp per determinant.
    /// `targets` indexes the pair's determinant layout and `row_start` is the global
    /// second-spin string at row zero of both factor buffers.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `kernels`: Kernels for this scalar combination.
    /// - `layout`: String and determinant indices of the parent pair.
    /// - `factors`: Second-spin tables `(F_2, S_2)` for the current batch.
    /// - `y`: Accumulated product.
    /// - `lambda`: Coefficient of the overlap.
    /// - `row_start`: Global index of the first factor row.
    /// - `targets`: Target determinant range.
    /// - `scratch`: First-spin intermediates.
    /// - `partition`: Worker index and number of workers.
    /// # Returns:
    /// - `Result<(), DriverError>`: Adds the contribution from the target range to `y`.
    /// # Panics
    /// - If the target range extends beyond the determinant layout.
    /// # Errors:
    /// - The second-spin contraction kernel cannot be launched.
    #[allow(clippy::too_many_arguments)]
    fn contract_second<R: NOCIScalar>(
        &self,
        kernels: &DeviceOneBodyKernels,
        layout: &DeviceOneBodyLayout,
        factors: (&CudaSlice<T::Device>, &CudaSlice<T::Device>),
        y: &mut CudaSlice<R::Device>,
        lambda: R,
        row_start: u64,
        targets: Range<usize>,
        scratch: &DeviceOneBodyScratch<T, R>,
        partition: (usize, usize),
    ) -> Result<(), DriverError> {
        let (worker, nworker) = (partition.0 as u64, partition.1 as u64);
        let count = targets.len() as u64;

        // Select the same determinants in all three arrays. The kernel indexes the full
        // first contraction by `t_1` and the current batch by `t_2 - t_{\text{start}}`.
        let indices = layout.targets.slice(targets.clone());
        let t1 = layout.t1.slice(targets.clone());
        let t2 = layout.t2.slice(targets);

        // Each warp sums one target's `T^F S_2^T + T^S (F_2 + \lambda S_2)^T` over
        // source strings. The factors already have target-source orientation.
        let lambda = lambda.to_device();
        let mut launch = self.device.stream.launch_builder(&kernels.second);
        launch.arg(&scratch.first_f).arg(&scratch.first_s);
        launch.arg(factors.0).arg(factors.1).arg(&layout.n_s2);
        launch
            .arg(&indices)
            .arg(&t1)
            .arg(&t2)
            .arg(&row_start)
            .arg(&count);
        launch.arg(&worker).arg(&nworker).arg(&lambda).arg(y);
        unsafe { launch.launch(threads((u64::from(WARP) * count) as usize)) }?;

        Ok(())
    }

    /// Generate and consume batches of first-spin rows, then second-spin rows, in the host's
    /// contraction order. A stream orders each read before the next batch overwrites the factors.
    /// # Arguments:
    /// - `self`: Resident one-body operator.
    /// - `kernels`: First- and second-spin contractions.
    /// - `block`: Ordered parent pair and determinant layout.
    /// - `wicks`: Wick intermediates for the parent pair.
    /// - `rows`: Reusable factor rows and per-thread Wick matrices.
    /// - `vectors`: Input and accumulated output amplitudes.
    /// - `lambda`: Coefficient of the overlap.
    /// - `scratch`: First-spin intermediates.
    /// - `partition`: Worker index and number of workers.
    /// # Returns:
    /// - `Result<(), DriverError>`: Accumulates the product using transient factor rows.
    /// # Errors:
    /// - A device operation fails during the contraction.
    #[allow(clippy::too_many_arguments)]
    fn apply_one_body_transient_device<R: NOCIScalar>(
        &self,
        kernels: &DeviceOneBodyKernels,
        block: &DeviceTransientOneBodyBlock,
        wicks: &DeviceWicks<T>,
        rows: &mut DeviceTransientRows<T>,
        vectors: (&CudaSlice<R::Device>, &mut CudaSlice<R::Device>),
        lambda: R,
        scratch: &mut DeviceOneBodyScratch<T, R>,
        partition: (usize, usize),
    ) -> Result<(), DriverError> {
        let layout = &block.layout;
        let target_left = i32::from(block.target_left);

        // Use the same grid for all batches so each thread can reuse its Wick matrices.
        let config = LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };

        // The first stage uses the spin chosen by the host. Flipping its low bit
        // selects the opposite spin for the second contraction.
        for (stage, part) in block.spins.iter().enumerate() {
            let (targets, sources) = (&part.targets, &part.sources);
            let spin = (block.spin ^ stage) as i32;
            let nsource = sources.states.len() as u64;
            let batch = factor_batch_rows::<T::Device>(sources.states.len());

            // Workers own first-spin strings. Each worker can encounter any second-spin
            // string among its determinants, so it must generate every second-spin row.
            let (worker, nworker) = if stage == 0 { partition } else { (0, 1) };
            let (worker, nworker) = (worker as u64, nworker as u64);

            for start in (0..targets.states.len()).step_by(batch) {
                // Global target strings `[start, end)` fill local rows `[0, count)`.
                let end = (start + batch).min(targets.states.len());
                let row_start = start as u64;
                let count = (end - start) as u64;

                // Locate the reference pair and orient its Wick intermediates for this spin.
                let mut launch = self.device.stream.launch_builder(&kernels.factors);
                launch
                    .arg(&wicks.pairs)
                    .arg(&wicks.combinations)
                    .arg(&wicks.slab);
                launch.arg(&block.pair).arg(&target_left).arg(&spin);

                // Pair the current target strings with all source strings of this spin.
                launch
                    .arg(&targets.states)
                    .arg(&targets.orbitals)
                    .arg(&row_start)
                    .arg(&count)
                    .arg(&sources.states)
                    .arg(&sources.orbitals)
                    .arg(&nsource);

                // Generate `S_{ts}` and `F_{ts}` together from the same substitutions.
                launch
                    .arg(&worker)
                    .arg(&nworker)
                    .arg(&mut rows.wick)
                    .arg(&part.scratch_order);
                launch.arg(&mut rows.s).arg(&mut rows.f);
                unsafe { launch.launch(config) }?;

                let factors = (&rows.f, &rows.s);
                if stage == 0 {
                    // Keep the first-spin products in global row order across batches.
                    self.contract_first(
                        kernels,
                        layout,
                        factors,
                        vectors.0,
                        row_start..end as u64,
                        scratch,
                        partition,
                    )?;
                } else {
                    // Each second-spin row serves a contiguous group of determinants.
                    // Only those groups need to gather the completed first-spin products.
                    let dets = block.target_offsets[start]..block.target_offsets[end];
                    self.contract_second(
                        kernels, layout, factors, vectors.1, lambda, row_start, dets, scratch,
                        partition,
                    )?;
                }
            }
        }

        Ok(())
    }

    /// Apply one same-parent orthogonal pair, the counterpart of
    /// `OneBodyFactorisation::apply_one_body_orthogonal`, one thread per target.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `kernels`: Kernels of the Krylov scalar.
    /// - `block`: Same-parent orthogonal pair.
    /// - `vectors`: Source vector `x` and the product `y` being accumulated.
    /// - `lambda`: Overlap shift `\lambda`.
    /// - `partition`: Worker index and worker count for target alpha rows.
    /// # Returns:
    /// - `Result<(), DriverError>`: Adds this pair's contribution into `y`.
    /// # Errors:
    /// - A device operation fails during the contraction.
    fn apply_one_body_orthogonal_device<R: NOCIScalar>(
        &self,
        kernels: &DeviceOneBodyKernels,
        block: &DeviceOrthogonalOneBodyBlock<T>,
        vectors: (&CudaSlice<R::Device>, &mut CudaSlice<R::Device>),
        lambda: R,
        partition: (usize, usize),
    ) -> Result<(), DriverError> {
        let (x, y) = vectors;
        let (worker, nworker) = (partition.0 as u64, partition.1 as u64);
        let lambda = lambda.to_device();

        let stream = &self.device.stream;

        // `y_t += \sum_s F_{ts} x_s` over single couplings and
        // `y_t += \sum_s (F_{ts} + \lambda S_{ts}) x_s` over identical occupations, one thread per
        // target in this worker's alpha rows.
        let mut launch = stream.launch_builder(&kernels.orthogonal);
        launch
            .arg(&block.single_offsets)
            .arg(&block.single_source)
            .arg(&block.single_f);
        launch.arg(&block.same_offsets).arg(&block.same_source);
        launch.arg(&block.same_f).arg(&block.same_s);
        launch
            .arg(&block.targets)
            .arg(&block.alphas)
            .arg(&block.ntarget);
        launch.arg(&worker).arg(&nworker).arg(x);
        launch.arg(&lambda).arg(y);
        let items = block.ntarget as usize;
        unsafe { launch.launch(threads(items)) }?;

        Ok(())
    }
}

/// Number of complete rows of `nsource` factors that fit in the combined byte budget.
/// A row wider than the budget runs on its own.
/// # Arguments:
/// - `nsource`: Number of source strings per row.
/// # Returns:
/// - `usize`: Number of target rows that fit, with at least one row per batch.
fn factor_batch_rows<T>(nsource: usize) -> usize {
    (FACTORBATCHBYTES / (2 * size_of::<T>()) / nsource.max(1)).max(1)
}

/// Count the extra device allocations when regenerating Wick rows. Descriptors
/// are shared by all uses of one layout, and batches reuse the same workspace.
/// # Arguments:
/// - `spin`: Original and restricted string layouts.
/// - `blocks`: Products that require Wick rows.
/// - `sms`: Streaming multiprocessors of the assigned device.
/// # Returns:
/// - Bytes for descriptors, target offsets, row batches and runtime-rank Wick scratch.
pub(super) fn transient_bytes_device<'a, T: NOCIScalar>(
    spin: &SpinFactorisation,
    blocks: impl Iterator<Item = &'a TransientOneBodyBlock>,
    sms: usize,
) -> u128 {
    let mut ranks = vec![[None; 2]; spin.nparents()];
    let (mut descriptors, mut offsets, mut batch, mut lmax) = (0u128, 0u128, 0usize, 0usize);
    for block in blocks {
        let target = &spin.parents[block.target_parent];
        let second = match block.contraction {
            OneBodyContraction::AFirst => target.breps.len(),
            OneBodyContraction::BFirst => target.areps.len(),
        };
        offsets += (second + 1) as u128 * size_of::<u64>() as u128;
        for slot in 0..2 {
            let mut strings = |parent: usize| {
                let p = &spin.parents[parent];
                let reps = if slot == 0 { &p.areps } else { &p.breps };
                let rank = ranks[parent][slot].get_or_insert_with(|| {
                    let mut order = 0;
                    let mut labels = 0u128;
                    for rep in reps {
                        order = order.max(usize::from(rep.cache.rank));
                        labels += u128::from(rep.cache.rank);
                    }
                    descriptors += reps.len() as u128 * size_of::<FactorString>() as u128
                        + labels.max(1) * size_of::<[u8; 2]>() as u128;
                    order
                });
                (reps.len(), *rank)
            };
            let (nt, rt) = strings(block.target_parent);
            let (ns, rs) = strings(block.source_parent);
            batch = batch.max(ns * nt.min(factor_batch_rows::<T::Device>(ns)));
            if rt.max(rs) > crate::config::MAXEXCIT {
                lmax = lmax.max(rt + rs);
            }
        }
    }
    let grid = (BLOCKS * sms).max(1);
    let wick = 6 * lmax * lmax * grid * THREADS as usize;
    descriptors + offsets + (2 * batch + wick) as u128 * size_of::<T::Device>() as u128
}
