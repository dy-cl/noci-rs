// noci/factorise/onebody/device.rs
//! `DeviceOneBodyFactorisation`, the GPU counterpart of `OneBodyFactorisation` in `onebody.rs`,
//! with its kernels in `device.cu`. Each type and method mirrors the host one of the same name: `DeviceOneBodyBlock`
//! for `OneBodyBlock`, with `DeviceFactorisedOneBodyBlock`, `DeviceTransientOneBodyBlock` and
//! `DeviceOrthogonalOneBodyBlock` for its forms, `DeviceOneBodyScratch` for `OneBodyScratch`, and
//! `apply_one_body`, `apply_one_body_factorised`, `apply_one_body_transient` and
//! `apply_one_body_orthogonal` for the host methods, with contraction-form pairs applied by
//! `DeviceContractedPair` in `contracted/device.rs`. The factor tables of factorised pairs, the
//! spin strings of transient pairs, the contraction points of contracted pairs and the index arrays
//! of the source and target determinants are uploaded once per factorisation; transient pairs
//! regenerate batches of rows from the device Wick intermediates on every application, as the host
//! does. `apply_one_body` takes and returns vectors resident on the same GPU. The operator keeps
//! the chemistry scalar `T` of the host factorisation and acts on vectors of any Krylov scalar `R`
//! the host pairs with it, with the kernels of each pairing loaded the first time it is applied.

// Standard library imports.
use std::sync::OnceLock;

// External crate imports.
use cudarc::driver::{CudaFunction, CudaSlice, DriverError, LaunchConfig, PushKernelArg};

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{DeviceNOCISpace, DeviceSpinString, NOCIIndex, SpinStringData};
use crate::elements::nonorthogonalwicks::DeviceWicks;
use crate::elements::{DeviceOrthogonal, FockData, NOCIData};
use crate::gpu::{BLOCKS, Device, Fatbins, THREADS, WARP, download, fatbins, threads, upload};

// Parent/sibling imports.
use super::super::contracted::{DeviceContractedKernels, DeviceContractedPair};
use super::super::{ParentSpinSpace, ordered_parent_pair};
use super::{OneBodyBlock, OneBodyContraction, OneBodyFactorisation};

/// Kernels of `device.cu`, compiled by `build/build.rs`.
const KERNELS: Fatbins = fatbins!("noci/factorise/onebody/device");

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
    /// One batch of Fock factors, shared by the two spins.
    fock: CudaSlice<T::Device>,
    /// One batch of overlap factors.
    overlap: CudaSlice<T::Device>,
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
    /// Slater-Condon integrals of the orthonormal parents under the factorisation's Fock, read by
    /// the diagonal pairs.
    orthogonal: DeviceOrthogonal<T>,
    /// Length of the determinant vectors.
    n: usize,
    /// Number of parents, which with a contracted pair's parents decides the worker applying it.
    nparent: usize,
    /// Largest first contraction `n_t1 x n_s2` of any factorised or transient pair.
    nscratch: usize,
    /// Entries in one batch of transient factor rows, shared across spins and pairs.
    ntable: usize,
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
    /// # Errors:
    /// - Allocation or transfer of the device data fails.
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

        // Upload each parent pair in the host order, tracking the largest first contraction, the
        // largest transient tables and the largest contraction order for the work buffers.
        let mut blocks = Vec::with_capacity(one_body.blocks.len());
        let (mut nscratch, mut ntable, mut lmax) = (0, 0, 0);

        // Aim for one grid of factors at a time. Always fit at least one complete source row.
        let capacity = BLOCKS * device.sms * THREADS as usize;
        let batch = |ntarget: usize, nsource: usize| (ntarget * nsource).min(capacity.max(nsource));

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
                    ntable = ntable
                        .max(batch(t1.len(), s1.len()))
                        .max(batch(t2.len(), s2.len()));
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

        // The factor-row grid launches up to `BLOCKS` blocks per multiprocessor, and the
        // diagonal pairs of orthonormal parents read their Slater-Condon integrals.
        let grid = (BLOCKS * device.sms).max(1) as u32;
        let orthogonal = DeviceOrthogonal::build_fock_mo_cache_device(stream, fock.fock_mocache)?;

        Ok(Self {
            kernels: [OnceLock::new(), OnceLock::new()],
            orthogonal,
            device,
            blocks,
            n,
            nparent: one_body.nparent,
            nscratch,
            ntable,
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
    /// - `Result<DeviceOneBodyScratch<R>, DriverError>`: Zeroed buffers.
    /// # Errors:
    /// - Workspace for the contraction cannot be allocated.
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
    /// # Errors:
    /// - A device operation fails during the contraction.
    pub(crate) fn apply_one_body<R: NOCIScalar + From<T>>(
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

        // Both spins reuse the same bounded batch of factors, consumed before the next
        // batch is generated. Size the Wick scratch for the threads that can have work.
        let mut tables = if self.ntable > 0 {
            let lmax = self.lmax;
            let blocks = self
                .ntable
                .div_ceil(THREADS as usize)
                .min(self.grid as usize);
            let wick = (11 * lmax * lmax + 2 * lmax) * blocks * THREADS as usize;
            Some(DeviceTransientOneBodyTables::<T> {
                fock: stream.alloc_zeros(self.ntable)?,
                overlap: stream.alloc_zeros(self.ntable)?,
                wick: stream.alloc_zeros(wick)?,
            })
        } else {
            None
        };

        // Launches run in order on one stream, so the pairs' additions into `y` never overlap.
        for block in &self.blocks {
            match block {
                DeviceOneBodyBlock::Factorised(block) => {
                    // Stored factors cover every row in a single batch.
                    let layout = &block.layout;
                    self.apply_one_body_factorised_first::<R>(
                        kernels,
                        layout,
                        [&block.f1, &block.s1],
                        (0, layout.n_t1),
                        (x, scratch),
                        partition,
                    )?;
                    let count = block.s2.len() as u64 / layout.n_s2;
                    self.apply_one_body_factorised_second::<R>(
                        kernels,
                        layout,
                        [&block.f2, &block.s2],
                        (0, count),
                        (scratch, &mut y, lambda),
                        partition,
                    )?;
                }
                DeviceOneBodyBlock::Transient(block) => {
                    let wicks = wicks.expect("transient pairs need the Wick intermediates");
                    if let Some(tables) = &mut tables {
                        self.apply_one_body_transient(
                            kernels,
                            (block, wicks),
                            tables,
                            (x, &mut y, lambda),
                            scratch,
                            partition,
                        )?;
                    }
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

        Ok((rows.unsort(f_diag), rows.unsort(s_diag)))
    }

    /// First contraction of `apply_one_body_factorised`, shared with the transient path.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `kernels`: Kernels of the Krylov scalar.
    /// - `layout`: Determinant layout.
    /// - `factors`: First-spin Fock and overlap rows.
    /// - `rows`: First target row and number of rows in this batch.
    /// - `vectors`: Source vector and first-contraction buffers.
    /// - `partition`: Worker index and count.
    /// # Returns
    /// - `()`: Writes this worker's rows of `T^F = F_1 D` and `T^S = S_1 D`.
    /// # Errors
    /// - If the contraction kernel cannot launch.
    fn apply_one_body_factorised_first<R: NOCIScalar>(
        &self,
        kernels: &DeviceOneBodyKernels,
        layout: &DeviceOneBodyLayout,
        factors: [&CudaSlice<T::Device>; 2],
        rows: (u64, u64),
        vectors: (&CudaSlice<R::Device>, &mut DeviceOneBodyScratch<R>),
        partition: (usize, usize),
    ) -> Result<(), DriverError> {
        let (start, count) = rows;
        let (x, scratch) = vectors;
        let (worker, nworker) = (partition.0 as u64, partition.1 as u64);

        // Each thread writes one first-contraction element in its global target row.
        let mut launch = self.device.stream.launch_builder(&kernels.first);
        launch.arg(factors[0]).arg(factors[1]).arg(&layout.n_s1);
        launch
            .arg(&layout.offsets)
            .arg(&layout.first)
            .arg(&layout.sources);
        launch.arg(x).arg(&start).arg(&count).arg(&layout.n_s2);
        launch.arg(&worker).arg(&nworker);
        launch.arg(&mut scratch.first_f).arg(&mut scratch.first_s);
        unsafe { launch.launch(threads((count * layout.n_s2) as usize)) }?;

        Ok(())
    }

    /// Second contraction of `apply_one_body_factorised`, shared with the transient path.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `kernels`: Kernels of the Krylov scalar.
    /// - `layout`: Determinant layout.
    /// - `factors`: Second-spin Fock and overlap rows.
    /// - `rows`: First target row and number of rows in this batch.
    /// - `vectors`: First-contraction buffers, product vector and overlap shift.
    /// - `partition`: Worker index and count.
    /// # Returns
    /// - `()`: Accumulates the second contraction for targets in this batch.
    /// # Errors
    /// - If the contraction kernel cannot launch.
    fn apply_one_body_factorised_second<R: NOCIScalar>(
        &self,
        kernels: &DeviceOneBodyKernels,
        layout: &DeviceOneBodyLayout,
        factors: [&CudaSlice<T::Device>; 2],
        rows: (u64, u64),
        vectors: (&DeviceOneBodyScratch<R>, &mut CudaSlice<R::Device>, R),
        partition: (usize, usize),
    ) -> Result<(), DriverError> {
        let (start, count) = rows;
        let (scratch, y, lambda) = vectors;
        let (worker, nworker) = (partition.0 as u64, partition.1 as u64);
        let lambda = lambda.to_device();

        // One warp per target gathers adjacent second-spin entries of the first contraction.
        let mut launch = self.device.stream.launch_builder(&kernels.second);
        launch.arg(&scratch.first_f).arg(&scratch.first_s);
        launch.arg(factors[0]).arg(factors[1]).arg(&layout.n_s2);
        launch
            .arg(&layout.targets)
            .arg(&layout.t1)
            .arg(&layout.t2)
            .arg(&layout.ntarget);
        launch.arg(&start).arg(&count).arg(&worker).arg(&nworker);
        launch.arg(&lambda).arg(y);
        unsafe { launch.launch(threads((u64::from(WARP) * layout.ntarget) as usize)) }?;

        Ok(())
    }

    /// Apply a transient parent pair, as in `apply_one_body_transient_a_first` and `_b_first`.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `kernels`: Kernels of the Krylov scalar.
    /// - `pair`: Transient block and its Wick intermediates.
    /// - `tables`: Reusable batch of factor rows and Wick scratch.
    /// - `vectors`: Source vector, product vector and overlap shift.
    /// - `scratch`: First-contraction buffers.
    /// - `partition`: Worker index and count for first-spin rows.
    /// # Returns
    /// - `()`: Adds this pair's contribution into the product.
    /// # Errors
    /// - If a factor or contraction kernel cannot launch.
    fn apply_one_body_transient<R: NOCIScalar>(
        &self,
        kernels: &DeviceOneBodyKernels,
        pair: (&DeviceTransientOneBodyBlock, &DeviceWicks<T>),
        tables: &mut DeviceTransientOneBodyTables<T>,
        vectors: (&CudaSlice<R::Device>, &mut CudaSlice<R::Device>, R),
        scratch: &mut DeviceOneBodyScratch<R>,
        partition: (usize, usize),
    ) -> Result<(), DriverError> {
        let (block, wicks) = pair;
        let (x, y, lambda) = vectors;
        let layout = &block.layout;
        let target_left = i32::from(block.target_left);

        // Complete the first contraction before reusing the factor buffers for spin two.
        let spins = [
            (&block.targets1, &block.sources1, layout.n_t1, layout.n_s1),
            (&block.targets2, &block.sources2, block.n_t2, layout.n_s2),
        ];
        for (i, (targets, sources, nt, ns)) in spins.into_iter().enumerate() {
            if ns == 0 || nt == 0 {
                return Ok(());
            }
            let spin = (block.spin ^ i) as i32;
            let (worker, nworker) = if i == 0 {
                (partition.0 as u64, partition.1 as u64)
            } else {
                (0, 1)
            };

            // Cut only between complete rows. The last batch may occupy fewer blocks.
            let batch = self.ntable / ns as usize;
            for start in (0..nt).step_by(batch) {
                let count = (nt - start).min(batch as u64);
                let blocks = (count * ns)
                    .div_ceil(u64::from(THREADS))
                    .min(u64::from(self.grid));
                let config = LaunchConfig {
                    grid_dim: (blocks as u32, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                };

                // Regenerate `S` and `F` for this batch in global worker order.
                let mut launch = self.device.stream.launch_builder(&kernels.factors);
                launch
                    .arg(&wicks.pairs)
                    .arg(&wicks.combinations)
                    .arg(&wicks.slab);
                launch.arg(&block.pair).arg(&target_left).arg(&spin);
                launch.arg(targets).arg(&start).arg(&count);
                launch.arg(sources).arg(&ns).arg(&worker).arg(&nworker);
                launch.arg(&mut tables.wick).arg(&block.lmax);
                launch.arg(&mut tables.overlap).arg(&mut tables.fock);
                unsafe { launch.launch(config) }?;

                // The same stream consumes the batch before its storage is overwritten.
                let factors = [&tables.fock, &tables.overlap];
                if i == 0 {
                    self.apply_one_body_factorised_first::<R>(
                        kernels,
                        layout,
                        factors,
                        (start, count),
                        (x, scratch),
                        partition,
                    )?;
                } else {
                    self.apply_one_body_factorised_second::<R>(
                        kernels,
                        layout,
                        factors,
                        (start, count),
                        (scratch, y, lambda),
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
