// noci/factorise/onebody/device.rs
//! `DeviceOneBodyFactorisation`, the GPU counterpart of `OneBodyFactorisation` in `onebody.rs`,
//! with its kernels in `device.cu`. Device types use the `Device` prefix and paired
//! operations use the `_device` suffix. `DeviceGeneratorContractions` applies the
//! selected-generator rows with the same `DeviceContractedPair` as original references.
//! The factorisation uploads the stored spin factors, excitation descriptors,
//! contraction points and determinant indices once. On each application, transient
//! pairs generate one packed spin table at a time from the device Wick intermediates.
//! `apply_one_body_device` takes and returns vectors resident on the same GPU. The operator keeps
//! the chemistry scalar `T` of the host factorisation and acts on vectors of any Krylov scalar `R`
//! the host pairs with it, with the kernels of each pairing loaded the first time it is applied.

// Standard library imports.
use std::marker::PhantomData;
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
use crate::gpu::{Device, Fatbins, download, fatbins, threads, upload};

// Parent/sibling imports.
use super::super::contracted::{
    DeviceContractedKernels, DeviceContractedPairs, DeviceContractedScratch,
};
use super::generators::DeviceGeneratorContractions;
use super::{
    OneBodyBlock, OneBodyContraction, OneBodyFactorisation, OneBodyLayout, SpinFactorisation,
};

/// Kernels of `device.cu`, compiled by `build/build.rs`.
const KERNELS: Fatbins = fatbins!("noci/factorise/onebody/device");

/// Side of the shared transpose tile in `transform_intermediate_device`.
const TILE: usize = 32;

/// Threads per block of the factor-row kernel.
const THREADS: u32 = 128;

/// Resident blocks per streaming multiprocessor the factor-row grid aims for.
const BLOCKS: usize = 4;

/// Parent-local spin indices and the original vector index `(a, b, I)`.
type DeviceFactorEntries = Arc<CudaSlice<[u64; 3]>>;

/// Device counterpart of `OneBodyLayout`. Each determinant list is shared by
/// all products involving that group, regardless of the first spin.
struct DeviceOneBodyLayout {
    /// String dimensions `[s_1, s_2, t_1, t_2]` in contraction order.
    dimensions: [usize; 4],
    /// First spin, zero for `\alpha` or one for `\beta`.
    first: usize,
    /// First-spin target rows owned by this rank.
    rows: Range<usize>,
    /// Source positions for packing `C^P`.
    sources: DeviceFactorEntries,
    /// Target positions for gathering `Y^Q`.
    targets: DeviceFactorEntries,
}

/// Both storage modes use successive overlap and Fock rows for each target string.
enum DeviceOneBodyFactors<T: NOCIScalar> {
    /// Stored tables in contraction order.
    Stored([CudaSlice<T::Device>; 2]),
    /// Original Wick descriptors for regenerating each table.
    Transient(DeviceTransientOneBodyBlock),
}

/// Grouped cross-frame product with stored or regenerated spin factors.
struct DeviceFactorisedOneBodyBlock<T: NOCIScalar> {
    /// Ordered group pair and its row partition.
    layout: DeviceOneBodyLayout,
    /// Packed factors or their Wick descriptors.
    factors: DeviceOneBodyFactors<T>,
}

/// Canonical spin string for a transient Wick row, matching `FactorString` in device.cu.
#[repr(C)]
#[derive(Clone, Copy)]
struct FactorString {
    offset: u64,
    rank: u64,
    phase: f64,
}

// Plain C-layout scalars with the same representation on the device.
unsafe impl DeviceRepr for FactorString {}

/// Excitation descriptors shared by all transient pairs using one spin of one parent.
struct DeviceFactorStrings {
    states: CudaSlice<FactorString>,
    /// Ascending (hole, particle) labels of every string, starting at its offset.
    orbitals: CudaSlice<[u8; 2]>,
    /// Maximum excitation rank, used to size the generic Wick workspace.
    max_rank: usize,
}

/// Strings for one spin contraction and the order needed by its runtime-rank evaluator.
struct DeviceTransientSpin {
    targets: Arc<DeviceFactorStrings>,
    sources: Arc<DeviceFactorStrings>,
    scratch_order: u64,
}

/// Wick data for the two spins of one transient group pair.
struct DeviceTransientOneBodyBlock {
    /// Ordered reference pair `x * nref + w` of the Wick intermediates.
    pair: u64,
    /// Whether the target strings are the bra of the reference pair.
    target_left: bool,
    /// First and second spin contractions in the order chosen by the CPU.
    spins: [DeviceTransientSpin; 2],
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
    /// Spin-factorised pair with stored or regenerated factors.
    Factorised(Box<DeviceFactorisedOneBodyBlock<T>>),
    /// Index into the packed pairs and the ordered parent-pair index for MPI.
    Contracted(usize, usize),
    /// Same-parent orthogonal pair.
    Orthogonal(Box<DeviceOrthogonalOneBodyBlock<T>>),
}

/// Counterpart of `OneBodyScratch` with separate chemistry planes for each Krylov entry.
pub(crate) struct DeviceOneBodyScratch<T: NOCIScalar, R: NOCIScalar> {
    /// Intermediates in the chemistry scalar for ordinary pairs and generators.
    contracted: Option<DeviceContractedScratch<T>>,
    generators: Option<DeviceContractedScratch<T>>,
    /// Input coefficients, then the shifted and transposed intermediate.
    coefficients: CudaSlice<T::Device>,
    /// First product, then the dense result on the target group.
    product: CudaSlice<T::Device>,
    /// One packed factor table, reused between the two products.
    transient: Option<DeviceTransientRows<T>>,
    /// The number of rows per string depends on the Krylov scalar.
    scalar: PhantomData<R>,
}

/// Workspace for generating either spin table from the Wick intermediates.
struct DeviceTransientRows<T: NOCIScalar> {
    factors: CudaSlice<T::Device>,
    /// Wick scratch of every thread of the factor-row grid.
    wick: CudaSlice<T::Device>,
}

/// The kernels of `device.cu` and `contracted/device.cu` compiled for one Krylov scalar.
struct DeviceOneBodyKernels {
    pack: CudaFunction,
    transform: CudaFunction,
    unpack: CudaFunction,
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
    /// Largest coefficient and product buffers in units of the Krylov scalar.
    nscratch: [usize; 2],
    /// Elements in the largest transient packed spin table.
    nfactors: usize,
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
    /// - `Self`: Device descriptors and contiguous orbital labels.
    /// # Errors:
    /// - Allocation or transfer of the device data fails.
    fn new(
        device: &Device,
        reps: &[SpinStringData],
    ) -> Result<Self, DriverError> {
        let mut states = Vec::with_capacity(reps.len());
        let labels = reps
            .iter()
            .map(|rep| usize::from(rep.cache.rank))
            .sum::<usize>();
        let mut orbitals = Vec::with_capacity(labels.max(1));
        let mut max_rank = 0;
        for rep in reps {
            let cache = &rep.cache;
            let rank = usize::from(cache.rank);
            max_rank = max_rank.max(rank);
            states.push(FactorString {
                offset: orbitals.len() as u64,
                rank: rank as u64,
                phase: rep.phase,
            });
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
    /// Upload the entries of a source and target group, sharing each list by parent ID.
    /// # Arguments:
    /// - `device`: GPU applying the factorisation.
    /// - `layout`: Host group dimensions and spin order.
    /// - `spin`: Host spin strings in the original frames or compact groups.
    /// - `rows`: First-spin target rows assigned to this rank.
    /// - `entries`: Previously uploaded determinant lists.
    /// # Returns:
    /// - `Self`: Dimensions and entries used by both matrix products.
    /// # Errors:
    /// - Allocation or transfer of the determinant lists fails.
    fn new(
        device: &Device,
        layout: &OneBodyLayout,
        spin: &SpinFactorisation,
        rows: Range<usize>,
        entries: &mut [Option<DeviceFactorEntries>],
    ) -> Result<Self, DriverError> {
        let mut upload_entries = |id: usize| -> Result<_, DriverError> {
            let slot = &mut entries[id];
            if let Some(cached) = slot {
                return Ok(Arc::clone(cached));
            }

            // Equal string pairs are contiguous and summed in determinant order.
            let mut indices = spin.parents[id]
                .entries
                .iter()
                .map(|e| [e.a as u64, e.b as u64, e.det as u64])
                .collect::<Vec<_>>();
            indices.sort_unstable();
            let uploaded = Arc::new(device.stream.clone_htod(&indices)?);
            Ok(Arc::clone(slot.insert(uploaded)))
        };

        Ok(Self {
            dimensions: layout.dimensions(spin),
            first: usize::from(matches!(layout.contraction, OneBodyContraction::BFirst)),
            rows,
            sources: upload_entries(layout.source_parent)?,
            targets: upload_entries(layout.target_parent)?,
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
        // Transient pairs need the Wick intermediates on the GPU.
        let supported = one_body.blocks.iter().all(|block| match block {
            OneBodyBlock::Factorised(block) => block.factors.is_some() || data.device.is_some(),
            OneBodyBlock::Orthogonal(_) | OneBodyBlock::Contracted(_) => true,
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

        // Each rank needs only its first-spin target rows but all second-spin factors.
        let mut blocks = Vec::with_capacity(one_body.blocks.len());
        let mut entries = vec![None; one_body.spin.nparents()];
        let (nscratch, nfactors) = one_body.scratch_lengths();
        let mut lmax = 0;

        let mut strings = vec![[None, None]; one_body.spin.nparents()];
        let mut spin_strings =
            |parent: usize, spin: usize| -> Result<Arc<DeviceFactorStrings>, DriverError> {
                let slot = &mut strings[parent][spin];
                if let Some(cached) = slot.as_ref() {
                    return Ok(Arc::clone(cached));
                }
                let p = &one_body.spin.parents[parent];
                let reps = if spin == 0 { &p.areps } else { &p.breps };
                let cached = DeviceFactorStrings::new(&device, reps)?;
                Ok(Arc::clone(slot.insert(Arc::new(cached))))
            };

        let mut contracted = Vec::new();
        for block in &one_body.blocks {
            match block {
                OneBodyBlock::Factorised(block) => {
                    let host = &block.layout;
                    let rows = host.rows(&one_body.spin, one_body.factor_partition);
                    if rows.is_empty()
                        || one_body.spin.parents[host.source_parent].entries.is_empty()
                    {
                        continue;
                    }
                    let layout = DeviceOneBodyLayout::new(
                        &device,
                        host,
                        &one_body.spin,
                        rows,
                        &mut entries,
                    )?;
                    let factors = if let Some(stored) = &block.factors {
                        let s1 = layout.dimensions[0];
                        // Consecutive overlap and Fock rows of the two spin tables.
                        let (alpha, beta) = stored.factors();
                        let (first, second) = if layout.first == 0 {
                            (alpha, beta)
                        } else {
                            (beta, alpha)
                        };
                        let owned = 2 * s1 * layout.rows.start..2 * s1 * layout.rows.end;
                        DeviceOneBodyFactors::Stored([
                            upload(stream, &first[owned])?,
                            upload(stream, second)?,
                        ])
                    } else {
                        let mut spin_block = |spin| -> Result<_, DriverError> {
                            let targets = spin_strings(host.target_parent, spin)?;
                            let sources = spin_strings(host.source_parent, spin)?;
                            let scratch_order = if targets.max_rank.max(sources.max_rank)
                                > crate::config::MAXEXCIT
                            {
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
                        let spins = [spin_block(layout.first)?, spin_block(1 - layout.first)?];
                        let (lp, gp, target_left) = host.wick;
                        DeviceOneBodyFactors::Transient(DeviceTransientOneBodyBlock {
                            pair: (lp * one_body.nparent + gp) as u64,
                            target_left,
                            spins,
                        })
                    };
                    blocks.push(DeviceOneBodyBlock::Factorised(Box::new(
                        DeviceFactorisedOneBodyBlock { layout, factors },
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

        // The factor-row grid aims for `BLOCKS` resident blocks per multiprocessor, and the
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
            nscratch,
            nfactors,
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
            pack: module.load_function("pack_coefficients_device")?,
            transform: module.load_function("transform_intermediate_device")?,
            unpack: module.load_function("unpack_coefficients_device")?,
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

        let parts = R::LANES / T::LANES;
        let transient = if self.nfactors == 0 {
            None
        } else {
            let wick = 6 * self.lmax * self.lmax * self.grid as usize * THREADS as usize;
            Some(DeviceTransientRows {
                factors: stream.alloc_zeros(self.nfactors)?,
                wick: stream.alloc_zeros(wick.max(1))?,
            })
        };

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
            coefficients: stream.alloc_zeros((self.nscratch[0] * parts).max(1))?,
            product: stream.alloc_zeros((self.nscratch[1] * parts).max(1))?,
            transient,
            scalar: PhantomData,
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
    pub(crate) fn apply_one_body_device<R: NOCIScalar>(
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

        // Launches run in order on one stream, so the pairs' additions into `y` never overlap.
        for block in &self.blocks {
            match block {
                DeviceOneBodyBlock::Factorised(block) => self.apply_one_body_factorised_device(
                    kernels,
                    block,
                    wicks,
                    (x, &mut y),
                    lambda,
                    scratch,
                )?,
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

    /// Apply a grouped spin product of `F + \lambda S`, with the contracted spin first.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `kernels`: Packing kernels and cuBLAS handle.
    /// - `block`: Source and target layouts and their factor tables or Wick labels.
    /// - `wicks`: Device Wick intermediates for transient products.
    /// - `vectors`: Input and accumulated output in the original determinant order.
    /// - `lambda`: Overlap shift.
    /// - `scratch`: Dense coefficients and products, reused between stages.
    /// # Returns:
    /// - `()`: Adds this group's contribution to the target vector.
    /// # Errors:
    /// - A kernel launch or a device operation fails.
    /// # Panics
    /// - If a transient product lacks its Wick intermediates or scratch, or cuBLAS fails.
    fn apply_one_body_factorised_device<R: NOCIScalar>(
        &self,
        kernels: &DeviceOneBodyKernels,
        block: &DeviceFactorisedOneBodyBlock<T>,
        wicks: Option<&DeviceWicks<T>>,
        vectors: (&CudaSlice<R::Device>, &mut CudaSlice<R::Device>),
        lambda: R,
        scratch: &mut DeviceOneBodyScratch<T, R>,
    ) -> Result<(), DriverError> {
        let layout = &block.layout;
        let [s1, s2, _, t2] = layout.dimensions;
        let t1 = layout.rows.len();
        let parts = R::LANES / T::LANES;
        let stream = &self.device.stream;
        let (x, y) = vectors;
        let (c, product) = (&mut scratch.coefficients, &mut scratch.product);

        // Scatter `C_{s_1 s_2}` into the zeroed rectangle, including both parts
        // of a complex vector when the chemistry is real.
        stream.memset_zeros(&mut c.slice_mut(..parts * s1 * s2))?;
        unsafe {
            stream
                .launch_builder(&kernels.pack)
                .arg(layout.sources.as_ref())
                .arg(&(layout.sources.len() as u64))
                .arg(&(layout.first as u64))
                .arg(&(s1 as u64))
                .arg(x)
                .arg(&mut *c)
                .launch(threads(layout.sources.len()))?;
        }

        // First form `(\Theta,\Theta^F)`. After transposition and application
        // of the shift, contract `(\Theta^F + \lambda\Theta, \Theta)` with `(S_2,F_2)`.
        let shapes = [(parts * s2, 2 * t1, s1), (parts * t1, t2, 2 * s2)];
        for (stage, (m, n, k)) in shapes.into_iter().enumerate() {
            let factors = match &block.factors {
                DeviceOneBodyFactors::Stored(tables) => &tables[stage],
                DeviceOneBodyFactors::Transient(transient) => {
                    let rows = scratch
                        .transient
                        .as_mut()
                        .expect("transient factor scratch");
                    self.build_spin_one_body_factors_device(
                        kernels,
                        layout,
                        transient,
                        wicks.expect("Wick intermediates"),
                        stage,
                        rows,
                    )?;
                    &rows.factors
                }
            };
            // cuBLAS uses the ordinary transpose of the already oriented factors.
            kernels.contracted.blas.gemm(
                (false, true),
                (m, n, k),
                (k, k, n),
                (&*c, factors),
                (T::from_real(1.), T::from_real(0.)),
                (1, [0; 3]),
                product,
            );

            if stage == 0 {
                // The input coefficients have been consumed, so the transposed
                // intermediate can occupy the same allocation.
                let tiles = t1.div_ceil(TILE) * s2.div_ceil(TILE);
                let config = LaunchConfig {
                    grid_dim: (tiles as u32, 1, 1),
                    block_dim: (TILE as u32, 8, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    stream
                        .launch_builder(&kernels.transform)
                        .arg(&*product)
                        .arg(&(t1 as u64))
                        .arg(&(s2 as u64))
                        .arg(&lambda.to_device())
                        .arg(&mut *c)
                        .launch(config)?;
                }
            }
        }

        // Gather only actual target determinants on this worker's first-spin rows.
        unsafe {
            stream
                .launch_builder(&kernels.unpack)
                .arg(layout.targets.as_ref())
                .arg(&(layout.targets.len() as u64))
                .arg(&(layout.first as u64))
                .arg(&(layout.rows.start as u64))
                .arg(&(t1 as u64))
                .arg(&(t2 as u64))
                .arg(&*product)
                .arg(y)
                .launch(threads(layout.targets.len()))?;
        }
        Ok(())
    }

    /// Form packed `[S,F]` rows for the current spin directly from the Wick intermediates.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `kernels`: Kernels for this scalar pairing.
    /// - `layout`: Spin order and target row ownership.
    /// - `block`: Wick pair and excitation descriptors.
    /// - `wicks`: Shared Wick intermediates for all pairs.
    /// - `stage`: Zero for the first multiplication and one for the second.
    /// - `rows`: Factor table and Wick scratch reused between the two stages.
    /// # Returns:
    /// - `()`: Writes the packed factors in the order consumed by cuBLAS.
    /// # Errors:
    /// - The factor kernel cannot be launched.
    fn build_spin_one_body_factors_device(
        &self,
        kernels: &DeviceOneBodyKernels,
        layout: &DeviceOneBodyLayout,
        block: &DeviceTransientOneBodyBlock,
        wicks: &DeviceWicks<T>,
        stage: usize,
        rows: &mut DeviceTransientRows<T>,
    ) -> Result<(), DriverError> {
        let part = &block.spins[stage];
        let (targets, sources) = (&part.targets, &part.sources);
        let spin = (layout.first ^ stage) as i32;
        let owned = if stage == 0 {
            layout.rows.clone()
        } else {
            0..targets.states.len()
        };
        let config = LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };

        // The shared stream orders the first product before reuse of its factor table.
        unsafe {
            self.device
                .stream
                .launch_builder(&kernels.factors)
                .arg(&wicks.pairs)
                .arg(&wicks.combinations)
                .arg(&wicks.slab)
                .arg(&block.pair)
                .arg(&i32::from(block.target_left))
                .arg(&spin)
                .arg(&targets.states)
                .arg(&targets.orbitals)
                .arg(&(owned.start as u64))
                .arg(&(owned.len() as u64))
                .arg(&sources.states)
                .arg(&sources.orbitals)
                .arg(&(sources.states.len() as u64))
                .arg(&mut rows.wick)
                .arg(&part.scratch_order)
                .arg(&mut rows.factors)
                .launch(config)?;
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

/// Count the extra device allocations when regenerating Wick rows. Descriptors
/// are shared by all uses of a layout and both spins reuse the same workspace.
/// # Arguments:
/// - `spin`: Original and restricted string layouts.
/// - `blocks`: Products that require Wick rows.
/// - `sms`: Streaming multiprocessors of the assigned device.
/// # Returns:
/// - Host staging bytes and device bytes for packed factors, descriptors and Wick scratch.
pub(super) fn transient_bytes_device<'a, T: NOCIScalar>(
    spin: &SpinFactorisation,
    blocks: impl Iterator<Item = &'a OneBodyLayout>,
    sms: usize,
) -> (u128, u128) {
    let mut ranks = vec![[None; 2]; spin.nparents()];
    let (mut descriptors, mut staging, mut factors, mut lmax) = (0u128, 0u128, 0u128, 0usize);
    for block in blocks {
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
                    let bytes = reps.len() as u128 * size_of::<FactorString>() as u128
                        + labels.max(1) * size_of::<[u8; 2]>() as u128;
                    staging = staging.max(bytes);
                    descriptors += bytes;
                    order
                });
                (reps.len(), *rank)
            };
            let (nt, rt) = strings(block.target_parent);
            let (ns, rs) = strings(block.source_parent);
            factors = factors.max(2 * ns as u128 * nt as u128);
            if rt.max(rs) > crate::config::MAXEXCIT {
                lmax = lmax.max(rt + rs);
            }
        }
    }
    if factors == 0 {
        return (0, 0);
    }
    let grid = (BLOCKS * sms).max(1);
    let wick = 6 * lmax * lmax * grid * THREADS as usize;
    let workspace = factors + wick.max(1) as u128;
    (
        staging,
        descriptors + workspace * size_of::<T::Device>() as u128,
    )
}
