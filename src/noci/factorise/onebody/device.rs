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
//! does. `apply_one_body` takes and returns vectors resident on the same GPU. Real operators and
//! vectors only; a factorisation with complex factors stays on the host.

// External crate imports.
use cudarc::driver::{CudaFunction, CudaSlice, DriverError, LaunchConfig, PushKernelArg};
use num_complex::Complex64;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{DeviceSpinString, NOCIIndex, SpinStringData};
use crate::elements::nonorthogonalwicks::DeviceWicks;
use crate::elements::{
    FockData, NOCIData, calculate_f_pair_orthogonal, calculate_s_pair_orthogonal,
};
use crate::gpu::Device;

// Parent/sibling imports.
use super::super::contracted::{DeviceContractedKernels, DeviceContractedPair};
use super::super::{ParentSpinSpace, ordered_parent_pair};
use super::{OneBodyBlock, OneBodyContraction, OneBodyFactorisation};

/// Kernels of `device.cu`, compiled by `build/build.rs`.
const KERNELS: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/noci/factorise/onebody/device.fatbin"
));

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
struct DeviceFactorisedOneBodyBlock {
    /// First-spin Fock factors, `n_t1 x n_s1`.
    f1: CudaSlice<f64>,
    /// First-spin overlap factors, `n_t1 x n_s1`.
    s1: CudaSlice<f64>,
    /// Second-spin Fock factors, `n_t2 x n_s2`.
    f2: CudaSlice<f64>,
    /// Second-spin overlap factors, `n_t2 x n_s2`.
    s2: CudaSlice<f64>,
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
struct DeviceOrthogonalOneBodyBlock {
    /// Start of each row's single couplings, `ntarget + 1` entries.
    single_offsets: CudaSlice<u64>,
    /// Source position of each single coupling.
    single_source: CudaSlice<u64>,
    /// Fock element of each single coupling.
    single_f: CudaSlice<f64>,
    /// Start of each row's identical-occupation terms, `ntarget + 1` entries.
    same_offsets: CudaSlice<u64>,
    /// Source position of each identical-occupation term.
    same_source: CudaSlice<u64>,
    /// Fock element of each identical-occupation term.
    same_f: CudaSlice<f64>,
    /// Overlap element of each identical-occupation term.
    same_s: CudaSlice<f64>,
    /// Vector position of each target determinant.
    targets: CudaSlice<u64>,
    /// Alpha string of each target determinant, which decides the worker applying its row.
    alphas: CudaSlice<u64>,
    /// Number of target determinants.
    ntarget: u64,
}

/// Device counterpart of `OneBodyBlock`: one parent pair.
enum DeviceOneBodyBlock {
    /// Spin-factorised nonorthogonal pair with stored tables.
    Factorised(Box<DeviceFactorisedOneBodyBlock>),
    /// Spin-factorised nonorthogonal pair with regenerated tables.
    Transient(Box<DeviceTransientOneBodyBlock>),
    /// Pair applied in contraction form.
    Contracted(Box<DeviceContractedPair>),
    /// Same-parent orthogonal pair.
    Orthogonal(Box<DeviceOrthogonalOneBodyBlock>),
}

/// Work buffers, the counterpart of `OneBodyScratch`.
pub(crate) struct DeviceOneBodyScratch {
    /// First contraction `T^F` of the current factorised pair, sized for the largest pair.
    first_f: CudaSlice<f64>,
    /// First contraction `T^S` of the current factorised pair, sized for the largest pair.
    first_s: CudaSlice<f64>,
    /// Regenerated first-spin Fock factors of the current transient pair.
    f1: CudaSlice<f64>,
    /// Regenerated first-spin overlap factors of the current transient pair.
    s1: CudaSlice<f64>,
    /// Regenerated second-spin Fock factors of the current transient pair.
    f2: CudaSlice<f64>,
    /// Regenerated second-spin overlap factors of the current transient pair.
    s2: CudaSlice<f64>,
    /// Wick scratch of every thread of the factor-row grid.
    wick: CudaSlice<f64>,
}

/// The spin-factorised one-body operator on a GPU.
pub(crate) struct DeviceOneBody {
    /// GPU and the stream every transfer and launch is issued on.
    pub(crate) device: Device,
    /// Parent pairs in the host factorisation's order.
    blocks: Vec<DeviceOneBodyBlock>,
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
    /// Kernel `apply_one_body_factorised_first`.
    first: CudaFunction,
    /// Kernel `apply_one_body_factorised_second`.
    second: CudaFunction,
    /// Kernel `apply_one_body_orthogonal`.
    orthogonal: CudaFunction,
    /// Kernel `build_spin_one_body_factor_rows`.
    factors: CudaFunction,
    /// Kernels of the contraction form with their cuBLAS handle.
    contracted: DeviceContractedKernels,
}

impl DeviceOneBodyLayout {
    /// Upload the determinant layout of one parent pair contracted in factorised form.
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
        let index = |values: Vec<usize>| values.into_iter().map(|v| v as u64).collect::<Vec<u64>>();
        let split = |a: usize, b: usize| if alpha { (a, b) } else { (b, a) };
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

impl DeviceOneBody {
    /// Upload a one-body factorisation to this rank's GPU. Returns `None` when the factorisation
    /// cannot run there: complex scalars, or transient pairs without the Wick intermediates on the
    /// GPU.
    /// # Arguments:
    /// - `one_body`: Host factorisation, with its factor tables built.
    /// - `data`: Shared NOCI data over the determinant space the factorisation was built on.
    /// - `fock`: Fock data the factorisation was built from.
    /// # Returns:
    /// - `Option<Result<DeviceOneBody, DriverError>>`: The device operator, a driver error, or
    ///   `None` when the factorisation stays on the host.
    pub(super) fn new<T: NOCIScalar>(
        one_body: &OneBodyFactorisation<T>,
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
    ) -> Option<Result<Self, DriverError>> {
        let supported = one_body.blocks.iter().all(|block| match block {
            OneBodyBlock::Factorised(_)
            | OneBodyBlock::Orthogonal(_)
            | OneBodyBlock::Contracted(_) => true,
            OneBodyBlock::Transient(_) => data.device.is_some(),
        });
        // A real scalar keeps only the real part of `i`.
        let real = T::from_complex(Complex64::i()).im() == 0.0;
        if !real || !supported {
            return None;
        }

        Some(Self::upload(one_body, data, fock))
    }

    /// Upload every parent pair and load the kernels.
    /// # Arguments:
    /// - `one_body`: Host factorisation of real pairs in factorised, transient or orthogonal form.
    /// - `data`: Shared NOCI data over the determinant space the factorisation was built on.
    /// - `fock`: Fock data the factorisation was built from.
    /// # Returns:
    /// - `Result<DeviceOneBody, DriverError>`: The device operator.
    fn upload<T: NOCIScalar>(
        one_body: &OneBodyFactorisation<T>,
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
    ) -> Result<Self, DriverError> {
        let device = Device::new()?;
        let stream = &device.stream;
        let n = data.space.len();
        let real = |values: &[T]| values.iter().map(|v| v.re()).collect::<Vec<f64>>();
        let index = |values: Vec<usize>| values.into_iter().map(|v| v as u64).collect::<Vec<u64>>();

        let mut blocks = Vec::with_capacity(one_body.blocks.len());
        let (mut nscratch, mut ntable1, mut ntable2, mut lmax) = (0, 0, 0, 0);
        for block in &one_body.blocks {
            match block {
                OneBodyBlock::Factorised(block) => {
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
                    let layout = DeviceOneBodyLayout::new(&device, parents, alpha)?;
                    nscratch = nscratch.max((layout.n_t1 * layout.n_s2) as usize);

                    blocks.push(DeviceOneBodyBlock::Factorised(Box::new(
                        DeviceFactorisedOneBodyBlock {
                            f1: stream.clone_htod(&real(f1))?,
                            s1: stream.clone_htod(&real(s1))?,
                            f2: stream.clone_htod(&real(f2))?,
                            s2: stream.clone_htod(&real(s2))?,
                            layout,
                        },
                    )));
                }
                OneBodyBlock::Transient(block) => {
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
                    nscratch = nscratch.max((layout.n_t1 * layout.n_s2) as usize);
                    ntable1 = ntable1.max(t1.len() * s1.len());
                    ntable2 = ntable2.max(t2.len() * s2.len());
                    lmax = lmax.max(order);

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

                    let mut single_offsets = vec![0usize];
                    let (mut single_source, mut single_f) = (Vec::new(), Vec::new());
                    let mut same_offsets = vec![0usize];
                    let (mut same_source, mut same_f, mut same_s) =
                        (Vec::new(), Vec::new(), Vec::new());
                    let mut targets = Vec::with_capacity(parent.entries.len());
                    let mut alphas = Vec::with_capacity(parent.entries.len());

                    for (k, entry) in parent.entries.iter().enumerate() {
                        let target = NOCIIndex(entry.det);
                        targets.push(entry.det);
                        alphas.push(entry.a);

                        // The tabulated single-excitation couplings of this row.
                        for &(source, f) in &block.singles[block.starts[k]..block.starts[k + 1]] {
                            single_source.push(source);
                            single_f.push(f.re());
                        }
                        single_offsets.push(single_source.len());

                        // Sources sharing this row's spin strings, with their `F` and `S` elements.
                        let state = data.space.spin_string_pair(target);
                        let group = &block.groups[block.opos[&(state.aid, state.bid)]];
                        for source in &group.targets {
                            let s = NOCIIndex(source.det);
                            same_source.push(source.det);
                            same_f.push(
                                calculate_f_pair_orthogonal(cache, data.space, target, s).re(),
                            );
                            same_s.push(calculate_s_pair_orthogonal(data.space, target, s).re());
                        }
                        same_offsets.push(same_source.len());
                    }

                    blocks.push(DeviceOneBodyBlock::Orthogonal(Box::new(
                        DeviceOrthogonalOneBodyBlock {
                            single_offsets: stream.clone_htod(&index(single_offsets))?,
                            single_source: stream.clone_htod(&index(single_source))?,
                            single_f: stream.clone_htod(&single_f)?,
                            same_offsets: stream.clone_htod(&index(same_offsets))?,
                            same_source: stream.clone_htod(&index(same_source))?,
                            same_f: stream.clone_htod(&same_f)?,
                            same_s: stream.clone_htod(&same_s)?,
                            ntarget: targets.len() as u64,
                            targets: stream.clone_htod(&index(targets))?,
                            alphas: stream.clone_htod(&index(alphas))?,
                        },
                    )));
                }
                OneBodyBlock::Contracted(block) => {
                    // The orbital dimensions of the ket, as `ContractedPair::apply_pair` reads them.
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

        let module = device.load(KERNELS)?;
        let grid = (BLOCKS * device.sms).max(1) as u32;

        Ok(Self {
            first: module.load_function("apply_one_body_factorised_first")?,
            second: module.load_function("apply_one_body_factorised_second")?,
            orthogonal: module.load_function("apply_one_body_orthogonal")?,
            factors: module.load_function("build_spin_one_body_factor_rows")?,
            contracted: DeviceContractedKernels::new(&device)?,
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

    /// Allocate the work buffers, the counterpart of `OneBodyFactorisation::scratch`.
    /// # Arguments:
    /// - `self`: Device operator.
    /// # Returns:
    /// - `Result<DeviceOneBodyScratch, DriverError>`: Zeroed buffers.
    pub(super) fn scratch(&self) -> Result<DeviceOneBodyScratch, DriverError> {
        let stream = &self.device.stream;

        // `11 L^2 + 2 L` Wick scratch entries for every thread of the factor-row grid, as
        // `wick_scratch_size` in `elements/nonorthogonalwicks/eval/device.cuh` lays them out.
        let lmax = self.lmax;
        let wick = (11 * lmax * lmax + 2 * lmax) * self.grid as usize * THREADS as usize;

        Ok(DeviceOneBodyScratch {
            first_f: stream.alloc_zeros(self.nscratch.max(1))?,
            first_s: stream.alloc_zeros(self.nscratch.max(1))?,
            f1: stream.alloc_zeros(self.ntable1.max(1))?,
            s1: stream.alloc_zeros(self.ntable1.max(1))?,
            f2: stream.alloc_zeros(self.ntable2.max(1))?,
            s2: stream.alloc_zeros(self.ntable2.max(1))?,
            wick: stream.alloc_zeros(wick)?,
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
    /// - `Result<CudaSlice<f64>, DriverError>`: The partial or complete product `y` on the GPU.
    pub(crate) fn apply_one_body(
        &self,
        wicks: Option<&DeviceWicks>,
        x: &CudaSlice<f64>,
        lambda: f64,
        scratch: &mut DeviceOneBodyScratch,
        partition: (usize, usize),
    ) -> Result<CudaSlice<f64>, DriverError> {
        let mut y = self.device.stream.alloc_zeros(self.n)?;
        let (worker, nworker) = partition;

        // Launches run in order on one stream, so the pairs' additions into `y` never overlap.
        for block in &self.blocks {
            match block {
                DeviceOneBodyBlock::Factorised(block) => {
                    let tables = (&block.f1, &block.s1, &block.f2, &block.s2);
                    let first = (&mut scratch.first_f, &mut scratch.first_s);
                    self.apply_one_body_factorised(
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
                    self.apply_one_body_transient(
                        block,
                        wicks,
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
                    let stream = &self.device.stream;
                    block.apply_pair(&self.contracted, stream, (x, &mut y), lambda)?
                }
                DeviceOneBodyBlock::Contracted(_) => {}
                DeviceOneBodyBlock::Orthogonal(block) => {
                    self.apply_one_body_orthogonal(block, (x, &mut y), lambda, partition)?
                }
            }
        }

        Ok(y)
    }

    /// Apply one factorised parent pair, the counterpart of
    /// `OneBodyFactorisation::apply_one_body_factorised`: the first contractions `T^F = F_1 D`
    /// and `T^S = S_1 D`, then the second contraction added into `y`, one warp per target.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `layout`: Determinant layout of the pair.
    /// - `tables`: First-spin Fock and overlap factors, then the second-spin ones.
    /// - `vectors`: Source vector `x` and the product `y` being accumulated.
    /// - `lambda`: Overlap shift `\lambda`.
    /// - `first`: First-contraction buffers `T^F` and `T^S`.
    /// - `partition`: Worker index and worker count for target first-spin rows.
    /// # Returns:
    /// - `Result<(), DriverError>`: Adds this pair's contribution into `y`.
    fn apply_one_body_factorised(
        &self,
        layout: &DeviceOneBodyLayout,
        tables: (
            &CudaSlice<f64>,
            &CudaSlice<f64>,
            &CudaSlice<f64>,
            &CudaSlice<f64>,
        ),
        vectors: (&CudaSlice<f64>, &mut CudaSlice<f64>),
        lambda: f64,
        first: (&mut CudaSlice<f64>, &mut CudaSlice<f64>),
        partition: (usize, usize),
    ) -> Result<(), DriverError> {
        let (f1, s1, f2, s2) = tables;
        let (x, y) = vectors;
        let (first_f, first_s) = first;
        let (worker, nworker) = (partition.0 as u64, partition.1 as u64);
        let stream = &self.device.stream;

        let mut launch = stream.launch_builder(&self.first);
        launch.arg(f1).arg(s1).arg(&layout.n_s1);
        launch
            .arg(&layout.offsets)
            .arg(&layout.first)
            .arg(&layout.sources);
        launch.arg(x).arg(&layout.n_t1).arg(&layout.n_s2);
        launch.arg(&worker).arg(&nworker);
        launch.arg(&mut *first_f).arg(&mut *first_s);
        let threads = (layout.n_t1 * layout.n_s2).max(1) as u32;
        unsafe { launch.launch(LaunchConfig::for_num_elems(threads)) }?;

        let mut launch = stream.launch_builder(&self.second);
        launch.arg(&*first_f).arg(&*first_s);
        launch.arg(f2).arg(s2).arg(&layout.n_s2);
        launch
            .arg(&layout.targets)
            .arg(&layout.t1)
            .arg(&layout.t2)
            .arg(&layout.ntarget);
        launch.arg(&worker).arg(&nworker);
        launch.arg(&lambda).arg(y);
        let threads = (WARP * layout.ntarget).max(1) as u32;
        unsafe { launch.launch(LaunchConfig::for_num_elems(threads)) }?;

        Ok(())
    }

    /// Apply one transient parent pair, the counterpart of
    /// `OneBodyFactorisation::apply_one_body_transient_a_first` and `_b_first`: regenerate both
    /// spins' factor tables from the Wick intermediates, then contract them as a factorised pair.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `block`: Transient parent pair.
    /// - `wicks`: Wick intermediates on the GPU.
    /// - `vectors`: Source vector `x` and the product `y` being accumulated.
    /// - `lambda`: Overlap shift `\lambda`.
    /// - `scratch`: Work buffers.
    /// - `partition`: Worker index and worker count for target first-spin rows.
    /// # Returns:
    /// - `Result<(), DriverError>`: Adds this pair's contribution into `y`.
    fn apply_one_body_transient(
        &self,
        block: &DeviceTransientOneBodyBlock,
        wicks: &DeviceWicks,
        vectors: (&CudaSlice<f64>, &mut CudaSlice<f64>),
        lambda: f64,
        scratch: &mut DeviceOneBodyScratch,
        partition: (usize, usize),
    ) -> Result<(), DriverError> {
        let (worker, nworker) = (partition.0 as u64, partition.1 as u64);
        let stream = &self.device.stream;
        let layout = &block.layout;
        let target_left = i32::from(block.target_left);
        let config = LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };

        // First-spin table, `n_t1 x n_s1`, in this worker's rows.
        let first = block.spin as i32;
        let mut launch = stream.launch_builder(&self.factors);
        launch
            .arg(&wicks.pairs)
            .arg(&wicks.combinations)
            .arg(&wicks.slab);
        launch.arg(&block.pair).arg(&target_left).arg(&first);
        launch.arg(&block.targets1).arg(&layout.n_t1);
        launch.arg(&block.sources1).arg(&layout.n_s1);
        launch.arg(&worker).arg(&nworker);
        launch.arg(&mut scratch.wick).arg(&block.lmax);
        launch.arg(&mut scratch.s1).arg(&mut scratch.f1);
        unsafe { launch.launch(config) }?;

        // Second-spin table, `n_t2 x n_s2`, in every row.
        let second = 1 - first;
        let mut launch = stream.launch_builder(&self.factors);
        launch
            .arg(&wicks.pairs)
            .arg(&wicks.combinations)
            .arg(&wicks.slab);
        launch.arg(&block.pair).arg(&target_left).arg(&second);
        launch.arg(&block.targets2).arg(&block.n_t2);
        launch.arg(&block.sources2).arg(&layout.n_s2);
        launch.arg(&0u64).arg(&1u64);
        launch.arg(&mut scratch.wick).arg(&block.lmax);
        launch.arg(&mut scratch.s2).arg(&mut scratch.f2);
        unsafe { launch.launch(config) }?;

        // Contract the regenerated tables as a factorised pair.
        let tables = (&scratch.f1, &scratch.s1, &scratch.f2, &scratch.s2);
        let first = (&mut scratch.first_f, &mut scratch.first_s);
        self.apply_one_body_factorised(layout, tables, vectors, lambda, first, partition)
    }

    /// Apply one same-parent orthogonal pair, the counterpart of
    /// `OneBodyFactorisation::apply_one_body_orthogonal`, one thread per target.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `block`: Same-parent orthogonal pair.
    /// - `vectors`: Source vector `x` and the product `y` being accumulated.
    /// - `lambda`: Overlap shift `\lambda`.
    /// - `partition`: Worker index and worker count for target alpha rows.
    /// # Returns:
    /// - `Result<(), DriverError>`: Adds this pair's contribution into `y`.
    fn apply_one_body_orthogonal(
        &self,
        block: &DeviceOrthogonalOneBodyBlock,
        vectors: (&CudaSlice<f64>, &mut CudaSlice<f64>),
        lambda: f64,
        partition: (usize, usize),
    ) -> Result<(), DriverError> {
        let (x, y) = vectors;
        let (worker, nworker) = (partition.0 as u64, partition.1 as u64);
        let stream = &self.device.stream;

        let mut launch = stream.launch_builder(&self.orthogonal);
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
        let threads = block.ntarget.max(1) as u32;
        unsafe { launch.launch(LaunchConfig::for_num_elems(threads)) }?;

        Ok(())
    }
}
