// noci/factorise/onebody/device.rs
//! `DeviceOneBody`, the GPU counterpart of `OneBodyFactorisation` in `onebody.rs`, with its kernels
//! in `device.cu`. Each type and method mirrors the host one of the same name: `DeviceOneBodyBlock`
//! for `OneBodyBlock`, with `DeviceFactorisedOneBodyBlock`, `DeviceTransientOneBodyBlock` and
//! `DeviceOrthogonalOneBodyBlock` for its forms, `DeviceOneBodyScratch` for `OneBodyScratch`, and
//! `apply_one_body`, `apply_one_body_factorised`, `apply_one_body_transient` and
//! `apply_one_body_orthogonal` for the host methods, with contraction-form pairs applied by
//! `DeviceContractedPair` in `contracted/device.rs`. The factor tables of factorised pairs, the
//! spin strings of transient pairs, the contraction points of contracted pairs and the index arrays
//! of the source and target determinants are uploaded once per factorisation; transient pairs
//! regenerate their tables from the device Wick intermediates on every application, as the host
//! does. `apply_one_body` takes and returns vectors resident on the same GPU. The operator keeps
//! the chemistry scalar `T` of the host factorisation and acts on vectors of any Krylov scalar `R`
//! the host pairs with it, with the kernels of each pairing loaded the first time it is applied.

// Standard library imports.
use std::sync::OnceLock;

// External crate imports.
use cudarc::driver::{CudaFunction, CudaSlice, DriverError, LaunchConfig, PushKernelArg};

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{DeviceDeterminant, DeviceSpinString, NOCIIndex, SpinStringData};
use crate::elements::nonorthogonalwicks::DeviceWicks;
use crate::elements::{
    DeviceOrthogonal, FockData, NOCIData, calculate_f_pair_orthogonal, calculate_s_pair_orthogonal,
};
use crate::gpu::{Device, Fatbins, download, fatbins, threads, upload};

// Parent/sibling imports.
use super::super::contracted::{DeviceContractedKernels, DeviceContractedPair};
use super::super::{ParentSpinSpace, ordered_parent_pair};
use super::{OneBodyBlock, OneBodyContraction, OneBodyFactorisation};

/// Kernels of `device.cu`, compiled by `build/build.rs`.
const KERNELS: Fatbins = fatbins!("noci/factorise/onebody/device");

/// Threads per warp, matching `WARP` in `device.cu`.
const WARP: u64 = 32;

/// Threads per block of the factor-row kernel.
const THREADS: u32 = 128;

/// Resident blocks per streaming multiprocessor the factor-row grid aims for.
const BLOCKS: usize = 4;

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

/// Device counterpart of `TransientOneBodyBlock`: one factorised parent pair whose factor tables
/// are regenerated from the Wick intermediates on every application.
struct DeviceTransientOneBodyBlock {
    /// Ordered reference pair `x * nref + w` of the Wick intermediates.
    pair: u64,
    /// Whether the target strings are the bra of the reference pair.
    target_left: bool,
    /// First spin, `0` for alpha-first pairs and `1` for beta-first pairs.
    spin: usize,
    /// Target first-spin strings.
    targets1: CudaSlice<DeviceSpinString>,
    /// Source first-spin strings.
    sources1: CudaSlice<DeviceSpinString>,
    /// Target second-spin strings.
    targets2: CudaSlice<DeviceSpinString>,
    /// Source second-spin strings.
    sources2: CudaSlice<DeviceSpinString>,
    /// Number of target second-spin strings.
    n_t2: u64,
    /// Largest contraction order of either table.
    lmax: u64,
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
    /// Pair applied in contraction form.
    Contracted(Box<DeviceContractedPair<T>>),
    /// Same-parent orthogonal pair.
    Orthogonal(Box<DeviceOrthogonalOneBodyBlock<T>>),
}

/// Work buffers, the counterpart of `OneBodyScratch`, in the Krylov scalar `R`.
pub(crate) struct DeviceOneBodyScratch<R: NOCIScalar> {
    /// First contraction `T^F` of the current factorised pair, sized for the largest pair.
    first_f: CudaSlice<R::Device>,
    /// First contraction `T^S` of the current factorised pair, sized for the largest pair.
    first_s: CudaSlice<R::Device>,
}

/// The factor tables of the transient pair in hand and the Wick scratch that regenerates them,
/// made for one application as the host makes its factor rows within one.
struct DeviceTransientOneBodyTables<T: NOCIScalar> {
    /// Regenerated first-spin Fock factors.
    f1: CudaSlice<T::Device>,
    /// Regenerated first-spin overlap factors.
    s1: CudaSlice<T::Device>,
    /// Regenerated second-spin Fock factors.
    f2: CudaSlice<T::Device>,
    /// Regenerated second-spin overlap factors.
    s2: CudaSlice<T::Device>,
    /// Wick scratch of every thread of the factor-row grid.
    wick: CudaSlice<T::Device>,
}

/// The kernels of `device.cu` and `contracted/device.cu` compiled for one Krylov scalar.
struct DeviceOneBodyKernels {
    /// Kernel `apply_one_body_factorised_first`.
    first: CudaFunction,
    /// Kernel `apply_one_body_factorised_second`.
    second: CudaFunction,
    /// Kernel `apply_one_body_orthogonal`.
    orthogonal: CudaFunction,
    /// Kernel `build_spin_one_body_factor_rows`.
    factors: CudaFunction,
    /// Kernel `one_body_diagonals`.
    diagonals: CudaFunction,
    /// Kernels of the contraction form with their cuBLAS handle.
    contracted: DeviceContractedKernels,
}

/// The spin-factorised one-body operator on a GPU.
pub(crate) struct DeviceOneBody<T: NOCIScalar> {
    /// GPU and the stream every transfer and launch is issued on.
    pub(crate) device: Device,
    /// Parent pairs in the host factorisation's order.
    blocks: Vec<DeviceOneBodyBlock<T>>,
    /// Slater-Condon integrals of the orthonormal parents under the factorisation's Fock, read by
    /// the diagonal pairs.
    orthogonal: DeviceOrthogonal<T>,
    /// Length of the determinant vectors.
    n: usize,
    /// Number of parents, which with a contracted pair's parents decides the worker applying it.
    nparent: usize,
    /// Largest first contraction `n_t1 x n_s2` of any factorised or transient pair.
    nscratch: usize,
    /// Largest first-spin table of any transient pair.
    ntable1: usize,
    /// Largest second-spin table of any transient pair.
    ntable2: usize,
    /// Largest contraction order of any transient pair.
    lmax: usize,
    /// Blocks of the factor-row grid.
    grid: u32,
    /// Kernels for real and for complex Krylov vectors, loaded when first applied.
    kernels: [OnceLock<DeviceOneBodyKernels>; 2],
}

impl DeviceOneBodyLayout {
    /// Upload the determinant layout of one parent pair contracted in factorised form, with the
    /// sources grouped by second-spin string so column `s_2` of `D_{s_1 s_2}` is contiguous.
    /// # Arguments:
    /// - `device`: GPU to upload to.
    /// - `parents`: Target parent `Q` and source parent `P`.
    /// - `alpha`: Whether alpha is the first spin.
    /// # Returns:
    /// - `Result<DeviceOneBodyLayout, DriverError>`: The layout on the GPU.
    fn new(
        device: &Device,
        parents: (&ParentSpinSpace, &ParentSpinSpace),
        alpha: bool,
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

        // Targets with their first- and second-spin strings.
        let (mut targets, mut t1, mut t2) = (Vec::new(), Vec::new(), Vec::new());
        for entry in &target.entries {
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

impl<T: NOCIScalar> DeviceOneBody<T> {
    /// Upload a one-body factorisation to this rank's GPU. Returns `None` when the factorisation
    /// cannot run there, with transient pairs but without the Wick intermediates on the GPU.
    /// # Arguments:
    /// - `one_body`: Host factorisation, with its factor tables built.
    /// - `data`: Shared NOCI data over the determinant space the factorisation was built on.
    /// - `fock`: Fock data the factorisation was built from.
    /// # Returns:
    /// - `Option<Result<DeviceOneBody<T>, DriverError>>`: The device operator, a driver error, or
    ///   `None` when the factorisation stays on the host.
    pub(super) fn new(
        one_body: &OneBodyFactorisation<T>,
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
    ) -> Option<Result<Self, DriverError>> {
        // Transient pairs regenerate their tables from the Wick intermediates, so they need the
        // intermediates on the GPU.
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
    /// - `Result<DeviceOneBody<T>, DriverError>`: The device operator.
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

        // Upload each parent pair in the host order, tracking the largest first contraction, the
        // largest transient tables and the largest contraction order for the work buffers.
        let mut blocks = Vec::with_capacity(one_body.blocks.len());
        let (mut nscratch, mut ntable1, mut ntable2, mut lmax) = (0, 0, 0, 0);

        for block in &one_body.blocks {
            match block {
                OneBodyBlock::Factorised(block) => {
                    // Parents and stored tables `F^\alpha`, `S^\alpha`, `F^\beta`, `S^\beta`.
                    let parents = (
                        &one_body.spin.parents[block.target_parent],
                        &one_body.spin.parents[block.source_parent],
                    );
                    let (sa, fa, sb, fb) = block.factors.factors();

                    // The first spin is contracted first: alpha for alpha-first pairs.
                    let alpha = matches!(block.contraction, OneBodyContraction::AFirst);
                    let ((f1, s1), (f2, s2)) = if alpha {
                        ((fa, sa), (fb, sb))
                    } else {
                        ((fb, sb), (fa, sa))
                    };

                    // The first contraction `T^F_{t_1 s_2}` is `n_t1 x n_s2`.
                    let layout = DeviceOneBodyLayout::new(&device, parents, alpha)?;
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
                    // The ordered reference pair `(x, w)` orienting the Wick intermediates, and
                    // whether the target is its bra.
                    let (target, source) = (
                        &one_body.spin.parents[block.target_parent],
                        &one_body.spin.parents[block.source_parent],
                    );
                    let (lp, gp, target_left) = ordered_parent_pair(
                        &one_body.spin,
                        block.target_parent,
                        block.source_parent,
                    );

                    let alpha = matches!(block.contraction, OneBodyContraction::AFirst);
                    let layout = DeviceOneBodyLayout::new(&device, (target, source), alpha)?;

                    // Each spin's strings with their occupations in their parent's frame.
                    let references = data.space.parents();
                    let strings = |reps: &[SpinStringData], parent: usize, s: usize| {
                        let reference = &references[parent];
                        let occupation = if s == 0 { reference.oa } else { reference.ob };
                        reps.iter()
                            .map(|rep| {
                                let excited =
                                    (occupation & !rep.excitation.holes) | rep.excitation.parts;
                                DeviceSpinString::new(excited, rep, parent)
                            })
                            .collect::<Vec<_>>()
                    };

                    // Spin index and target/source strings of the first and second spins.
                    let ((first, t1, s1), (second, t2, s2)) = if alpha {
                        (
                            (0, &target.areps, &source.areps),
                            (1, &target.breps, &source.breps),
                        )
                    } else {
                        (
                            (1, &target.breps, &source.breps),
                            (0, &target.areps, &source.areps),
                        )
                    };

                    // The largest contraction order of either table bounds its Wick scratch.
                    let rank = |reps: &[SpinStringData]| {
                        reps.iter()
                            .map(|rep| usize::from(rep.cache.rank))
                            .max()
                            .unwrap_or(0)
                    };
                    let order = (rank(t1) + rank(s1)).max(rank(t2) + rank(s2)).max(1);

                    // Track the sizes of `T^F_{t_1 s_2}`, both tables and the Wick scratch.
                    nscratch = nscratch.max((layout.n_t1 * layout.n_s2) as usize);
                    ntable1 = ntable1.max(t1.len() * s1.len());
                    ntable2 = ntable2.max(t2.len() * s2.len());
                    lmax = lmax.max(order);

                    // Upload the strings with their occupations; the tables are made per
                    // application.
                    blocks.push(DeviceOneBodyBlock::Transient(Box::new(
                        DeviceTransientOneBodyBlock {
                            pair: (lp * one_body.nparent + gp) as u64,
                            target_left,
                            spin: first,
                            targets1: stream.clone_htod(&strings(
                                t1,
                                block.target_parent,
                                first,
                            ))?,
                            sources1: stream.clone_htod(&strings(
                                s1,
                                block.source_parent,
                                first,
                            ))?,
                            targets2: stream.clone_htod(&strings(
                                t2,
                                block.target_parent,
                                second,
                            ))?,
                            sources2: stream.clone_htod(&strings(
                                s2,
                                block.source_parent,
                                second,
                            ))?,
                            n_t2: t2.len() as u64,
                            lmax: order as u64,
                            layout,
                        },
                    )));
                }
                OneBodyBlock::Orthogonal(block) => {
                    let parent = &one_body.spin.parents[block.parent];
                    let cache = &fock.fock_mocache[block.parent];

                    // Compressed rows of single couplings `F_{ts}`.
                    let mut single_offsets = vec![0usize];
                    let (mut single_source, mut single_f) = (Vec::new(), Vec::new());

                    // Compressed rows of identical-occupation terms `F_{ts}` and `S_{ts}`.
                    let mut same_offsets = vec![0usize];
                    let (mut same_source, mut same_f, mut same_s) =
                        (Vec::new(), Vec::new(), Vec::new());

                    // Target positions and the alpha strings that assign rows to workers.
                    let mut targets = Vec::with_capacity(parent.entries.len());
                    let mut alphas = Vec::with_capacity(parent.entries.len());

                    // Tabulate the couplings row by row over the target determinants.
                    for (k, entry) in parent.entries.iter().enumerate() {
                        let target = NOCIIndex(entry.det);
                        targets.push(entry.det);
                        alphas.push(entry.a);

                        // The tabulated single-excitation couplings of this row.
                        for &(source, f) in &block.singles[block.starts[k]..block.starts[k + 1]] {
                            single_source.push(source);
                            single_f.push(f);
                        }
                        single_offsets.push(single_source.len());

                        // Sources sharing this row's spin strings, with their `F` and `S` elements.
                        let state = data.space.spin_string_pair(target);
                        let group = &block.groups[block.opos[&(state.aid, state.bid)]];
                        for source in &group.targets {
                            let s = NOCIIndex(source.det);
                            same_source.push(source.det);
                            same_f.push(calculate_f_pair_orthogonal(cache, data.space, target, s));
                            same_s.push(calculate_s_pair_orthogonal(data.space, target, s));
                        }
                        same_offsets.push(same_source.len());
                    }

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
                    // The orbital dimensions of the ket, as `ContractedPair::apply_pair` reads
                    // them.
                    let ket = &data.space.parents()[block.source_parent];
                    let dims = (
                        ket.ca.ncols(),
                        ket.oa.count_ones() as usize,
                        ket.ob.count_ones() as usize,
                    );

                    blocks.push(DeviceOneBodyBlock::Contracted(Box::new(
                        DeviceContractedPair::new(stream, block, &one_body.spin, dims)?,
                    )));
                }
            }
        }

        // The factor-row grid aims for `BLOCKS` resident blocks per multiprocessor, and the
        // diagonal pairs of orthonormal parents read their Slater-Condon integrals.
        let grid = (BLOCKS * device.sms).max(1) as u32;
        let orthogonal = DeviceOrthogonal::new(stream, data, Some(fock))?;

        Ok(Self {
            kernels: [OnceLock::new(), OnceLock::new()],
            orthogonal,
            device,
            blocks,
            n,
            nparent: one_body.nparent,
            nscratch,
            ntable1,
            ntable2,
            lmax: lmax.max(1),
            grid,
        })
    }

    /// The kernels for Krylov scalar `R`, loaded the first time a vector of that scalar is
    /// applied.
    /// # Arguments:
    /// - `self`: Device operator.
    /// # Returns:
    /// - `Result<&DeviceOneBodyKernels, DriverError>`: The kernels compiled for `T` and `R`.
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
            diagonals: module.load_function("one_body_diagonals")?,
            contracted: DeviceContractedKernels::new::<T, R>(&self.device)?,
        };

        Ok(slot.get_or_init(|| kernels))
    }

    /// Allocate the work buffers, the counterpart of `OneBodyFactorisation::scratch`.
    /// # Arguments:
    /// - `self`: Device operator.
    /// # Returns:
    /// - `Result<DeviceOneBodyScratch<R>, DriverError>`: Zeroed buffers.
    pub(super) fn scratch<R: NOCIScalar>(&self) -> Result<DeviceOneBodyScratch<R>, DriverError> {
        let stream = &self.device.stream;

        Ok(DeviceOneBodyScratch {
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
    pub(crate) fn apply_one_body<R: NOCIScalar>(
        &self,
        wicks: Option<&DeviceWicks<T>>,
        x: &CudaSlice<R::Device>,
        lambda: R,
        scratch: &mut DeviceOneBodyScratch<R>,
        partition: (usize, usize),
    ) -> Result<CudaSlice<R::Device>, DriverError> {
        let kernels = self.kernels::<R>()?;
        let stream = &self.device.stream;

        // The product `y = (F + \lambda S) x`, accumulated pair by pair over this worker's rows.
        let mut y = stream.alloc_zeros(self.n)?;
        let (worker, nworker) = partition;

        // The tables of transient pairs, made once for the application when it has any. `11 L^2 +
        // 2 L` Wick scratch entries for every thread of the factor-row grid, as `wick_scratch`
        // in `elements/nonorthogonalwicks/eval/device.cuh` lays them out.
        let transient = self
            .blocks
            .iter()
            .any(|block| matches!(block, DeviceOneBodyBlock::Transient(_)));

        let mut tables = if transient {
            let lmax = self.lmax;
            let wick = (11 * lmax * lmax + 2 * lmax) * self.grid as usize * THREADS as usize;
            Some(DeviceTransientOneBodyTables::<T> {
                f1: stream.alloc_zeros(self.ntable1.max(1))?,
                s1: stream.alloc_zeros(self.ntable1.max(1))?,
                f2: stream.alloc_zeros(self.ntable2.max(1))?,
                s2: stream.alloc_zeros(self.ntable2.max(1))?,
                wick: stream.alloc_zeros(wick)?,
            })
        } else {
            None
        };

        // Launches run in order on one stream, so the pairs' additions into `y` never overlap.
        for block in &self.blocks {
            match block {
                DeviceOneBodyBlock::Factorised(block) => {
                    let tables = [&block.f1, &block.s1, &block.f2, &block.s2];
                    let first = (&mut scratch.first_f, &mut scratch.first_s);
                    self.apply_one_body_factorised(
                        kernels,
                        &block.layout,
                        tables,
                        (x, &mut y),
                        lambda,
                        first,
                        partition,
                    )?
                }
                DeviceOneBodyBlock::Transient(block) => {
                    let wicks = wicks.expect("transient pairs need the Wick intermediates");
                    let tables = tables
                        .as_mut()
                        .expect("tables are made for transient pairs");
                    self.apply_one_body_transient(
                        kernels,
                        block,
                        wicks,
                        tables,
                        (x, &mut y),
                        lambda,
                        scratch,
                        partition,
                    )?
                }
                // Each contracted pair is applied whole by one worker.
                DeviceOneBodyBlock::Contracted(block)
                    if (block.target_parent * self.nparent + block.source_parent) % nworker
                        == worker =>
                {
                    block.apply_pair(&kernels.contracted, stream, (x, &mut y), lambda)?
                }
                DeviceOneBodyBlock::Contracted(_) => {}
                DeviceOneBodyBlock::Orthogonal(block) => {
                    self.apply_one_body_orthogonal(kernels, block, (x, &mut y), lambda, partition)?
                }
            }
        }

        Ok(y)
    }

    /// Diagonals `M_{II} = F_{II} + \lambda S_{II}` and `S_{II}` of every determinant, the
    /// counterpart of `OneBodyFactorisation::one_body_diagonals`, by the general pair dispatch. The
    /// Wick route needs the intermediates on the GPU, so without them every parent must be
    /// orthonormal.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `data`: Shared NOCI data with the GPU copy of the Wick intermediates, if any.
    /// - `lambda`: Scalar overlap shift in `F + \lambda S`.
    /// # Returns:
    /// - `Result<(Vec<T>, Vec<T>), DriverError>`: Diagonal of `F + \lambda S` and diagonal of `S`.
    pub(crate) fn one_body_diagonals(
        &self,
        data: &NOCIData<'_, T>,
        lambda: T,
    ) -> Result<(Vec<T>, Vec<T>), DriverError> {
        let kernels = self.kernels::<T>()?;
        let stream = &self.device.stream;
        let ndet = data.space.len();

        // Every determinant in vector order, with the largest excitation rank of either spin
        // bounding the contraction order of a diagonal pair.
        let indices = (0..ndet).map(NOCIIndex).collect::<Vec<_>>();
        let dets = indices
            .iter()
            .map(|&i| DeviceDeterminant::new(data.space, i))
            .collect::<Vec<_>>();
        let rank = indices
            .iter()
            .map(|&i| {
                let alpha = usize::from(data.space.alpha(i).data.cache.rank);
                let beta = usize::from(data.space.beta(i).data.cache.rank);
                alpha.max(beta)
            })
            .max()
            .unwrap_or(0);

        // A diagonal pair contracts both strings of a spin, so `L = 2 \max(\text{rank})`, with
        // `11 L^2 + 2 L` Wick scratch entries for every thread of the grid.
        let lmax = (2 * rank).max(1);
        let wick = (11 * lmax * lmax + 2 * lmax) * self.grid as usize * THREADS as usize;

        // Upload the determinants and allocate the Wick scratch and both diagonals.
        let dets = stream.clone_htod(&dets)?;
        let mut scratch = stream.alloc_zeros::<T::Device>(wick)?;
        let mut m_diag = stream.alloc_zeros::<T::Device>(ndet.max(1))?;
        let mut s_diag = stream.alloc_zeros::<T::Device>(ndet.max(1))?;

        // Kernel scalars and the grid-stride launch over the factor-row grid.
        let (ndet64, lmax64, lambda) = (ndet as u64, lmax as u64, lambda.to_device());
        let config = LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };

        // Without the Wick intermediates on the GPU the Wick route is never taken, and null
        // pointers stand in for them.
        let none = 0u64;
        let nref = data.device.map_or(0, |wicks| wicks.nref as u64);

        // Evaluate `M_{II} = F_{II} + \lambda S_{II}` and `S_{II}` of every determinant.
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
        launch.arg(&dets).arg(&ndet64);
        launch.arg(&mut scratch).arg(&lmax64).arg(&lambda);
        launch.arg(&mut m_diag).arg(&mut s_diag);
        unsafe { launch.launch(config) }?;

        // Download both diagonals, dropping the padding of an empty space.
        let mut m_diag = download(stream, &m_diag)?;
        let mut s_diag = download(stream, &s_diag)?;
        m_diag.truncate(ndet);
        s_diag.truncate(ndet);

        Ok((m_diag, s_diag))
    }

    /// Apply one factorised parent pair, the counterpart of
    /// `OneBodyFactorisation::apply_one_body_factorised`: the first contractions `T^F = F_1 D`
    /// and `T^S = S_1 D`, then the second contraction added into `y`, one warp per target.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `kernels`: Kernels of the Krylov scalar.
    /// - `layout`: Determinant layout of the pair.
    /// - `tables`: First-spin Fock and overlap factors, then the second-spin ones.
    /// - `vectors`: Source vector `x` and the product `y` being accumulated.
    /// - `lambda`: Overlap shift `\lambda`.
    /// - `first`: First-contraction buffers `T^F` and `T^S`.
    /// - `partition`: Worker index and worker count for target first-spin rows.
    /// # Returns:
    /// - `Result<(), DriverError>`: Adds this pair's contribution into `y`.
    #[allow(clippy::too_many_arguments)]
    fn apply_one_body_factorised<R: NOCIScalar>(
        &self,
        kernels: &DeviceOneBodyKernels,
        layout: &DeviceOneBodyLayout,
        tables: [&CudaSlice<T::Device>; 4],
        vectors: (&CudaSlice<R::Device>, &mut CudaSlice<R::Device>),
        lambda: R,
        first: (&mut CudaSlice<R::Device>, &mut CudaSlice<R::Device>),
        partition: (usize, usize),
    ) -> Result<(), DriverError> {
        let [f1, s1, f2, s2] = tables;
        let (x, y) = vectors;
        let (first_f, first_s) = first;

        let (worker, nworker) = (partition.0 as u64, partition.1 as u64);
        let lambda = lambda.to_device();
        let stream = &self.device.stream;

        // First contraction `T^F_{t_1 s_2} = \sum_{s_1} F_{1, t_1 s_1} D_{s_1 s_2}` and likewise
        // `T^S` with `S_1`, one thread per element in this worker's rows.
        let mut launch = stream.launch_builder(&kernels.first);
        launch.arg(f1).arg(s1).arg(&layout.n_s1);
        launch
            .arg(&layout.offsets)
            .arg(&layout.first)
            .arg(&layout.sources);
        launch.arg(x).arg(&layout.n_t1).arg(&layout.n_s2);
        launch.arg(&worker).arg(&nworker);
        launch.arg(&mut *first_f).arg(&mut *first_s);
        let items = (layout.n_t1 * layout.n_s2) as usize;
        unsafe { launch.launch(threads(items)) }?;

        // Second contraction, one warp per target,
        // `y_{(t_1, t_2)} += \sum_{s_2} T^F_{t_1 s_2} S_{2, t_2 s_2}`
        // `+ T^S_{t_1 s_2} (F_{2, t_2 s_2} + \lambda S_{2, t_2 s_2})`.
        let mut launch = stream.launch_builder(&kernels.second);
        launch.arg(&*first_f).arg(&*first_s);
        launch.arg(f2).arg(s2).arg(&layout.n_s2);
        launch
            .arg(&layout.targets)
            .arg(&layout.t1)
            .arg(&layout.t2)
            .arg(&layout.ntarget);
        launch.arg(&worker).arg(&nworker);
        launch.arg(&lambda).arg(y);
        let items = (WARP * layout.ntarget) as usize;
        unsafe { launch.launch(threads(items)) }?;

        Ok(())
    }

    /// Apply one transient parent pair, the counterpart of
    /// `OneBodyFactorisation::apply_one_body_transient_a_first` and `_b_first`: regenerate both
    /// spins' factor tables from the Wick intermediates, then contract them as a factorised pair.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `kernels`: Kernels of the Krylov scalar.
    /// - `block`: Transient parent pair.
    /// - `wicks`: Wick intermediates on the GPU.
    /// - `tables`: Factor tables and Wick scratch of the application.
    /// - `vectors`: Source vector `x` and the product `y` being accumulated.
    /// - `lambda`: Overlap shift `\lambda`.
    /// - `scratch`: Work buffers.
    /// - `partition`: Worker index and worker count for target first-spin rows.
    /// # Returns:
    /// - `Result<(), DriverError>`: Adds this pair's contribution into `y`.
    #[allow(clippy::too_many_arguments)]
    fn apply_one_body_transient<R: NOCIScalar>(
        &self,
        kernels: &DeviceOneBodyKernels,
        block: &DeviceTransientOneBodyBlock,
        wicks: &DeviceWicks<T>,
        tables: &mut DeviceTransientOneBodyTables<T>,
        vectors: (&CudaSlice<R::Device>, &mut CudaSlice<R::Device>),
        lambda: R,
        scratch: &mut DeviceOneBodyScratch<R>,
        partition: (usize, usize),
    ) -> Result<(), DriverError> {
        let (worker, nworker) = (partition.0 as u64, partition.1 as u64);
        let stream = &self.device.stream;

        let layout = &block.layout;
        let target_left = i32::from(block.target_left);

        // Grid-stride launch over the factor-row grid, each thread with its own Wick scratch.
        let config = LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };

        // First-spin tables `S_{1, t_1 s_1}` and `F_{1, t_1 s_1}`, `n_t1 x n_s1`, in this
        // worker's rows.
        let first = block.spin as i32;
        let mut launch = stream.launch_builder(&kernels.factors);
        launch
            .arg(&wicks.pairs)
            .arg(&wicks.combinations)
            .arg(&wicks.slab);
        launch.arg(&block.pair).arg(&target_left).arg(&first);
        launch.arg(&block.targets1).arg(&layout.n_t1);
        launch.arg(&block.sources1).arg(&layout.n_s1);
        launch.arg(&worker).arg(&nworker);
        launch.arg(&mut tables.wick).arg(&block.lmax);
        launch.arg(&mut tables.s1).arg(&mut tables.f1);
        unsafe { launch.launch(config) }?;

        // Second-spin tables `S_{2, t_2 s_2}` and `F_{2, t_2 s_2}`, `n_t2 x n_s2`, in every row.
        let second = 1 - first;
        let mut launch = stream.launch_builder(&kernels.factors);
        launch
            .arg(&wicks.pairs)
            .arg(&wicks.combinations)
            .arg(&wicks.slab);
        launch.arg(&block.pair).arg(&target_left).arg(&second);
        launch.arg(&block.targets2).arg(&block.n_t2);
        launch.arg(&block.sources2).arg(&layout.n_s2);
        launch.arg(&0u64).arg(&1u64);
        launch.arg(&mut tables.wick).arg(&block.lmax);
        launch.arg(&mut tables.s2).arg(&mut tables.f2);
        unsafe { launch.launch(config) }?;

        // Contract the regenerated tables as a factorised pair.
        let factors = [&tables.f1, &tables.s1, &tables.f2, &tables.s2];
        let first = (&mut scratch.first_f, &mut scratch.first_s);
        self.apply_one_body_factorised(kernels, layout, factors, vectors, lambda, first, partition)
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
    fn apply_one_body_orthogonal<R: NOCIScalar>(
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
