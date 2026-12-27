// noci/factorise/gpu/onebody.rs
//! Apply `y = (F + \lambda S) x` in the group order of `cpu/onebody.rs`.
//! The factorisation uploads the stored spin factors, excitation descriptors,
//! contraction points and determinant indices once. A transient pair generates
//! both spin tables from the Wick intermediates and reuses them in both directions.
//! `DeviceGeneratorContractions` batches the generator rows by source parent.
//!
//! `apply_one_body_device` takes and returns vectors resident on the same GPU. The operator keeps
//! the chemistry scalar `T` of the host factorisation. The first application to a vector of
//! Krylov scalar `R` loads the kernels compiled for that pairing of scalars.

// Standard library imports.
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

// External crate imports.
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, DeviceRepr, DriverError, LaunchConfig, PushKernelArg,
};

// Crate-root imports.
use crate::NOCIScalar;
use crate::config::MAXEXCIT;
use crate::determinant::{DeviceNOCISpace, NOCIIndex};
use crate::elements::nonorthogonalwicks::{DeviceWicks, SpinStringSources};
use crate::elements::{DeviceOrthogonal, FockData, NOCIData};
use crate::gpu::{
    BLOCKS, Device, DeviceSlab, Fatbins, THREADS, download, fatbins, threads, upload,
};

// Parent/sibling imports.
use super::super::contracted::{
    DeviceContractedKernels, DeviceContractedPairs, DeviceContractedScratch,
};
use super::generators::DeviceGeneratorContractions;
use super::{
    OneBodyBlock, OneBodyContraction, OneBodyFactorisation, OneBodyLayout, OrthogonalOneBodyBlock,
    SpinFactorisation,
};

/// Kernels of `onebody.cu`, compiled by `build/build.rs`.
const KERNELS: Fatbins = fatbins!("noci/factorise/gpu/onebody");

/// Side of the shared transpose tile in `transform_intermediate_device`.
const TILE: usize = 32;

/// Parent-local spin indices and the original vector index `(a, b, I)`.
type DeviceFactorEntries = Arc<CudaSlice<[u64; 3]>>;

/// Device counterpart of `OneBodyLayout`. Each determinant list is shared by
/// all products involving that group, regardless of the first spin.
pub(in crate::noci::factorise) struct DeviceOneBodyLayout {
    /// String dimensions `[s_1, s_2, t_1, t_2]` in contraction order.
    pub(in crate::noci::factorise) dimensions: [usize; 4],
    /// First spin, zero for `\alpha` or one for `\beta`.
    pub(in crate::noci::factorise) first: usize,
    /// Whether this block also supplies the reverse product.
    paired: bool,
    /// Source positions for packing `C^P`.
    pub(in crate::noci::factorise) sources: DeviceFactorEntries,
    /// Target positions for gathering `Y^Q`.
    pub(in crate::noci::factorise) targets: DeviceFactorEntries,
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
    /// Group pair and its contraction order.
    layout: DeviceOneBodyLayout,
    /// Packed factors or their Wick descriptors.
    factors: DeviceOneBodyFactors<T>,
}

/// Spin string in host packet order, matching `FactorString` in `onebody.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct FactorString {
    /// First (hole, particle) pair in the shared orbital array.
    offset: u64,
    /// Number of substitutions relative to the parent.
    rank: u32,
    /// Original BLAS column before grouping the host packets.
    column: u32,
    /// Fermionic phase of the canonical excitation order.
    phase: f64,
}

// Plain C-layout scalars with the same representation on the device.
unsafe impl DeviceRepr for FactorString {}

/// Excitation descriptors shared by all transient pairs using one spin of one parent.
pub(in crate::noci::factorise) struct DeviceFactorStrings {
    /// String descriptors in canonical parent order.
    states: CudaSlice<FactorString>,
    /// Ascending (hole, particle) labels of every string, starting at its offset.
    orbitals: CudaSlice<[u8; 2]>,
    /// Contiguous rank groups. Higher ranks share the general evaluator.
    groups: Vec<(usize, Range<usize>)>,
    /// Maximum excitation rank, used to size the generic Wick workspace.
    max_rank: usize,
}

/// Strings for one spin contraction and the order needed by its runtime-rank evaluator.
struct DeviceTransientSpin {
    /// Spin strings labelling the factor rows.
    targets: Arc<DeviceFactorStrings>,
    /// Spin strings labelling the factor columns.
    sources: Arc<DeviceFactorStrings>,
    /// A single branch with `m = 0` admits fixed-rank packets.
    m0: bool,
    /// Largest runtime contraction order, zero for fixed ranks.
    scratch_order: u64,
}

/// Wick data for the two spins of one transient group pair.
pub(in crate::noci::factorise) struct DeviceTransientOneBodyBlock {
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
    /// Contraction buffers for selected-generator pairs.
    generators: Option<DeviceContractedScratch<T>>,
    /// Input coefficients, then the shifted and transposed intermediate.
    coefficients: CudaSlice<T::Device>,
    /// First product, then the dense result on the target group.
    product: CudaSlice<T::Device>,
    /// Both packed spin tables, reused for the two directions of one group pair.
    transient: Option<DeviceTransientRows<T>>,
    /// The number of rows per string depends on the Krylov scalar.
    scalar: PhantomData<R>,
}

/// Workspace for generating both spin tables from the Wick intermediates.
pub(in crate::noci::factorise) struct DeviceTransientRows<T: NOCIScalar> {
    /// Packed overlap and Fock factors shared by both product directions.
    pub(in crate::noci::factorise) factors: CudaSlice<T::Device>,
    /// Number of blocks with per-thread Wick scratch.
    grid: u32,
    /// Wick scratch of every thread of the factor-row grid.
    wick: CudaSlice<T::Device>,
}

/// The kernels of `onebody.cu` and `gpu/contracted.cu` compiled for one Krylov scalar.
struct DeviceOneBodyKernels {
    /// Pack coefficients into spin rectangles.
    pack: CudaFunction,
    /// Transpose and shift the first contraction for the second spin.
    transform: CudaFunction,
    /// Accumulate the dense product in target determinant order.
    unpack: CudaFunction,
    /// Kernel `apply_one_body_orthogonal`.
    orthogonal: CudaFunction,
    /// Rank-pair kernels with the general evaluator in slot zero.
    factors: Vec<CudaFunction>,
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
    /// Total elements in the largest pair of transient spin tables.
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
    /// - `sources`: Spin strings ordered by excitation rank, holes and particles.
    /// # Returns:
    /// - `Result<Self, DriverError>`: Device descriptors and contiguous orbital labels.
    /// # Errors:
    /// - Allocation or transfer of the device data fails.
    fn new(
        device: &Device,
        sources: &SpinStringSources,
    ) -> Result<Self, DriverError> {
        let mut states = Vec::with_capacity(sources.len());
        let labels = sources
            .ordered()
            .map(|(rep, _)| usize::from(rep.cache.rank))
            .sum::<usize>();
        let mut orbitals = Vec::with_capacity(labels.max(1));
        let mut max_rank = 0;

        // Group similar excitation ranks for the kernel while retaining the
        // original column of every string in the dense product.
        for (rep, column) in sources.ordered() {
            let cache = &rep.cache;
            let rank = usize::from(cache.rank);
            max_rank = max_rank.max(rank);

            states.push(FactorString {
                offset: orbitals.len() as u64,
                rank: rank as u32,
                // The BLAS layout bounds both spin dimensions by i32::MAX.
                column: column as u32,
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

        // A launch covers all common-hole packets of one excitation rank.
        let mut groups = Vec::new();
        let rank = |state: &FactorString| (state.rank as usize).min(MAXEXCIT + 1);
        let mut start = 0;
        for group in states.chunk_by(|a, b| rank(a) == rank(b)) {
            let end = start + group.len();
            groups.push((rank(&group[0]), start..end));
            start = end;
        }

        // Keep a valid base pointer even when all strings are unexcited.
        if orbitals.is_empty() {
            orbitals.push([0, 0]);
        }

        Ok(Self {
            states: device.stream.clone_htod(&states)?,
            orbitals: device.stream.clone_htod(&orbitals)?,
            groups,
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
    /// - `entries`: Previously uploaded determinant lists.
    /// # Returns:
    /// - `Self`: Dimensions and entries used by both matrix products.
    /// # Errors:
    /// - Allocation or transfer of the determinant lists fails.
    pub(in crate::noci::factorise) fn new(
        device: &Device,
        layout: &OneBodyLayout,
        spin: &SpinFactorisation,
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
            paired: layout.paired,
            sources: upload_entries(layout.source_parent)?,
            targets: upload_entries(layout.target_parent)?,
        })
    }
}

impl DeviceTransientOneBodyBlock {
    /// Prepare a Wick product, sharing the two lists of strings across group pairs.
    /// # Arguments:
    /// - `device`: GPU receiving the descriptors.
    /// - `data`: Intermediates for the original orbital frames.
    /// - `spin_space`: Original and compact spin layouts.
    /// - `host`: Ordered product in the host plan.
    /// - `first`: First spin in contraction order.
    /// - `strings`: Uploaded lists indexed by group and spin.
    /// - `lmax`: Largest runtime contraction order, updated for both spins.
    /// # Returns:
    /// - `Self`: Pair index, orientation and string descriptors.
    /// # Errors:
    /// - The device cannot allocate or upload the descriptors.
    pub(in crate::noci::factorise) fn new<T: NOCIScalar>(
        device: &Device,
        data: &NOCIData<'_, T>,
        spin_space: &SpinFactorisation,
        host: &OneBodyLayout,
        first: usize,
        strings: &mut [[Option<Arc<DeviceFactorStrings>>; 2]],
        lmax: &mut usize,
    ) -> Result<Self, DriverError> {
        // Reuse a parent's orbital labels across all group pairs that need this spin.
        let mut spin_strings =
            |parent: usize, spin: usize| -> Result<Arc<DeviceFactorStrings>, DriverError> {
                let slot = &mut strings[parent][spin];
                if let Some(cached) = slot.as_ref() {
                    return Ok(Arc::clone(cached));
                }

                let p = &spin_space.parents[parent];
                let sources = if spin == 0 {
                    &p.a_sources
                } else {
                    &p.b_sources
                };

                let cached = DeviceFactorStrings::new(device, sources)?;
                Ok(Arc::clone(slot.insert(Arc::new(cached))))
            };

        // Use the ordered Wick pair to decide whether the target is the bra or ket.
        let (lp, gp, target_left) = host.wick;
        let pair = data.wicks.map(|w| w.pair(lp, gp));

        let mut spin_block = |spin| -> Result<_, DriverError> {
            let targets = spin_strings(host.target_parent, spin)?;
            let sources = spin_strings(host.source_parent, spin)?;

            // Only runtime ranks need global scratch. The sum of the largest
            // target and source ranks bounds the contraction order.
            let highest = targets.max_rank.max(sources.max_rank);
            let scratch_order = if highest > MAXEXCIT {
                targets.max_rank + sources.max_rank
            } else {
                0
            };
            *lmax = (*lmax).max(scratch_order);

            // A zero-overlap or near-zero branch needs the full Wick sum.
            let m0 = pair.is_some_and(|p| {
                let w = if spin == 0 { p.aa } else { p.bb };
                w.nbranches() == 1 && w.m == 0
            });

            Ok(DeviceTransientSpin {
                targets,
                sources,
                m0,
                scratch_order: scratch_order as u64,
            })
        };

        // Both products consume the descriptors in contraction order.
        let spins = [spin_block(first)?, spin_block(1 - first)?];

        Ok(Self {
            pair: (lp * data.space.parents.len() + gp) as u64,
            target_left,
            spins,
        })
    }

    /// Form the two forward overlap tables or the reciprocal `[S,F]` tables.
    /// # Arguments:
    /// - `self`: Wick pair and excitation descriptors.
    /// - `device`: GPU applying the product.
    /// - `kernels`: Factor kernels indexed by bra and ket rank.
    /// - `first`: First spin in contraction order.
    /// - `wicks`: Shared Wick intermediates for all pairs.
    /// - `rows`: Both spin tables and shared Wick scratch.
    /// # Returns:
    /// - `()`: Writes the packed factors in the order consumed by cuBLAS.
    /// # Errors:
    /// - The factor kernel cannot be launched.
    pub(in crate::noci::factorise) fn build_factors_device<T: NOCIScalar, const OVERLAP: bool>(
        &self,
        device: &Device,
        kernels: &[CudaFunction],
        first: usize,
        wicks: &DeviceWicks<T>,
        rows: &mut DeviceTransientRows<T>,
    ) -> Result<(), DriverError> {
        let config = LaunchConfig {
            grid_dim: (rows.grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };

        // The one-body action reverses the first spin to reuse both tables for the
        // reciprocal product. Projection uses two forward overlap tables.
        let planes = if OVERLAP { 1 } else { 2 };
        let mut offset = 0;

        for (stage, part) in self.spins.iter().enumerate() {
            // Switching the spin leaves the Wick pair fixed. Reversing the
            // table swaps the sources and targets and flips the bra flag.
            let spin = (first ^ stage) as i32;
            let (targets, sources, left) = if !OVERLAP && stage == 0 {
                (&part.sources, &part.targets, !self.target_left)
            } else {
                (&part.targets, &part.sources, self.target_left)
            };

            // Overlap alone needs one plane. The one-body product also stores Fock factors.
            let len = planes * targets.states.len() * sources.states.len();
            let mut table = rows.factors.slice_mut(offset..offset + len);

            // Select one kernel per rank pair, as in `xw_spin_factor_row`. The
            // spin strings in each slice retain their original BLAS columns.
            for (rt, t) in &targets.groups {
                for (rs, u) in &sources.groups {
                    let (rx, rw) = if left { (*rt, *rs) } else { (*rs, *rt) };
                    let index = if part.m0 && rx <= MAXEXCIT && rw <= MAXEXCIT {
                        rx * (MAXEXCIT + 1) + rw
                    } else {
                        0
                    };

                    let nt = t.len() as u64;
                    let ns = u.len() as u64;
                    let stride = sources.states.len() as u64;

                    // SAFETY: the slices cover this rank pair and their original
                    // column indices address distinct entries in the complete table.
                    unsafe {
                        device
                            .stream
                            .launch_builder(&kernels[index])
                            .arg(&wicks.pairs)
                            .arg(&wicks.combinations)
                            .arg(&wicks.slab)
                            .arg(&self.pair)
                            .arg(&i32::from(left))
                            .arg(&spin)
                            .arg(&targets.states.slice(t.clone()))
                            .arg(&targets.orbitals)
                            .arg(&nt)
                            .arg(&sources.states.slice(u.clone()))
                            .arg(&sources.orbitals)
                            .arg(&ns)
                            .arg(&stride)
                            .arg(&mut rows.wick)
                            .arg(&part.scratch_order)
                            .arg(&mut table)
                            .launch(config)?;
                    }
                }
            }
            offset += len;
        }
        Ok(())
    }
}

impl<T: NOCIScalar> DeviceTransientRows<T> {
    /// Allocate both spin tables and the workspace of the runtime Wick evaluator.
    /// # Arguments:
    /// - `device`: GPU generating the factors.
    /// - `nfactors`: Maximum combined length of the spin tables.
    /// - `lmax`: Largest runtime contraction order.
    /// # Returns:
    /// - `Self`: Reusable tables and per-thread scratch.
    /// # Errors:
    /// - The device cannot allocate the workspace.
    pub(in crate::noci::factorise) fn new(
        device: &Device,
        nfactors: usize,
        lmax: usize,
    ) -> Result<Self, DriverError> {
        let grid = (BLOCKS * device.sms).max(1);
        let wick = 6 * lmax * lmax * grid * THREADS as usize;
        Ok(Self {
            factors: device.stream.alloc_zeros(nfactors)?,
            grid: grid as u32,
            wick: device.stream.alloc_zeros(wick.max(1))?,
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

        // The host has assigned each complete group pair to one rank.
        let mut blocks = Vec::with_capacity(one_body.blocks.len());
        let mut entries = vec![None; one_body.spin.nparents()];
        let (nscratch, nfactors) = one_body.scratch_lengths();
        let mut lmax = 0;

        // A parent can occur on either side of several pairs. Keep one copy of its
        // string descriptors per spin and share it between those pairs.
        let mut strings = vec![[None, None]; one_body.spin.nparents()];
        let mut contracted = Vec::new();

        // Keep the CPU block order so each pair contributes to the same targets in turn.
        for block in &one_body.blocks {
            match block {
                OneBodyBlock::Factorised(block) => {
                    let host = &block.layout;
                    let layout =
                        DeviceOneBodyLayout::new(&device, host, &one_body.spin, &mut entries)?;

                    let factors = if let Some(stored) = &block.factors {
                        // The host stores the first spin as `PQ` and the second as `QP`.
                        let (alpha, beta) = stored.factors();
                        let (first, second) = if layout.first == 0 {
                            (alpha, beta)
                        } else {
                            (beta, alpha)
                        };

                        DeviceOneBodyFactors::Stored([
                            upload(stream, first)?,
                            upload(stream, second)?,
                        ])
                    } else {
                        // The same transient descriptors also serve projected overlap products.
                        DeviceOneBodyFactors::Transient(DeviceTransientOneBodyBlock::new(
                            &device,
                            data,
                            &one_body.spin,
                            host,
                            layout.first,
                            &mut strings,
                            &mut lmax,
                        )?)
                    };

                    blocks.push(DeviceOneBodyBlock::Factorised(Box::new(
                        DeviceFactorisedOneBodyBlock { layout, factors },
                    )));
                }
                OneBodyBlock::Orthogonal(block) => {
                    let rows =
                        build_orthogonal_one_body_block_device(&device, &one_body.spin, block)?;
                    blocks.push(DeviceOneBodyBlock::Orthogonal(Box::new(rows)));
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
            factors: factor_kernels(&module, "build_spin_one_body_factor_rows")?,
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
            Some(DeviceTransientRows::new(
                &self.device,
                self.nfactors,
                self.lmax,
            )?)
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
    /// `OneBodyFactorisation::apply_one_body`. Workers share the same-parent Slater–Condon
    /// rows and own whole group pairs as on the host.
    /// # Arguments:
    /// - `self`: Device operator.
    /// - `wicks`: Wick intermediates on the GPU, needed by transient pairs.
    /// - `x`: Source determinant vector on the GPU.
    /// - `lambda`: Overlap shift `\lambda`.
    /// - `scratch`: Work buffers.
    /// - `partition`: Worker index and worker count for the fixed blocks.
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

        // The product `y = (F + \lambda S) x`, accumulated over this worker's contributions.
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
        let [s1, s2, t1, t2] = layout.dimensions;
        let parts = R::LANES / T::LANES;
        let stream = &self.device.stream;
        let (x, y) = vectors;
        let (c, product) = (&mut scratch.coefficients, &mut scratch.product);

        // Store one table per spin. The reverse product reuses them in the opposite order.
        // The shared stream completes both directions before overwriting the transient rows.
        let (a, b) = match &block.factors {
            DeviceOneBodyFactors::Stored([a, b]) => (a.as_view(), b.as_view()),
            DeviceOneBodyFactors::Transient(transient) => {
                let rows = scratch
                    .transient
                    .as_mut()
                    .expect("transient factor scratch");
                transient.build_factors_device::<T, false>(
                    &self.device,
                    &kernels.factors,
                    layout.first,
                    wicks.expect("Wick intermediates"),
                    rows,
                )?;
                rows.factors.split_at(2 * s1 * t1)
            }
        };

        // Exchanging `P` and `Q` exchanges the first and second spins too, preserving
        // the size `t_1 s_2` of the intermediate. The shift is unchanged.
        let (p, q) = (&layout.sources, &layout.targets);
        let directions = [
            (p, q, layout.first, [s1, s2, t1, t2], &a, &b),
            (q, p, 1 - layout.first, [t2, t1, s2, s1], &b, &a),
        ];
        let count = 1 + usize::from(layout.paired);
        for (source, target, first, [s1, s2, t1, t2], left, right) in
            directions.into_iter().take(count)
        {
            // Pack `C^P` with the first spin contiguous in each chemistry plane.
            stream.memset_zeros(&mut c.slice_mut(..parts * s1 * s2))?;
            unsafe {
                stream
                    .launch_builder(&kernels.pack)
                    .arg(source.as_ref())
                    .arg(&(source.len() as u64))
                    .arg(&(first as u64))
                    .arg(&(s1 as u64))
                    .arg(x)
                    .arg(&mut *c)
                    .launch(threads(source.len()))?;
            }

            // `A^{PQ} = (A^{QP})^\dagger`. The packing and transpose kernels
            // conjugate complex chemistry on either side of this first product.
            kernels.contracted.blas.gemm(
                (false, false),
                ((parts * s2, 2 * t1, s1), (s1, 2 * t1, 2 * t1)),
                (&*c, left),
                (T::from_real(1.), T::from_real(0.)),
                (1, [0; 3]),
                product,
            );

            // Transpose `(\Theta,\Theta^F)` to `(\Theta^F + \lambda\Theta,\Theta)`
            // in the allocation previously occupied by the source coefficients.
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

            // `Y^Q = (\Theta^F + \lambda\Theta) (B^{QP})^T + \Theta (F^{\beta,QP})^T`.
            kernels.contracted.blas.gemm(
                (false, true),
                ((parts * t1, t2, 2 * s2), (2 * s2, 2 * s2, t2)),
                (&*c, right),
                (T::from_real(1.), T::from_real(0.)),
                (1, [0; 3]),
                product,
            );

            // Gather only actual target determinants.
            unsafe {
                stream
                    .launch_builder(&kernels.unpack)
                    .arg(target.as_ref())
                    .arg(&(target.len() as u64))
                    .arg(&(first as u64))
                    .arg(&(t2 as u64))
                    .arg(&*product)
                    .arg(&mut *y)
                    .launch(threads(target.len()))?;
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

/// Load the overlap-only evaluators for the chemistry scalar.
/// # Arguments:
/// - `device`: GPU generating the overlap tables.
/// # Returns:
/// - `Vec<CudaFunction>`: Rank-pair kernels sharing the one-body Wick descriptors.
/// # Errors:
/// - The module or a kernel cannot be loaded.
pub(in crate::noci::factorise) fn overlap_factor_kernels<T: NOCIScalar>(
    device: &Device
) -> Result<Vec<CudaFunction>, DriverError> {
    let module = device.load(KERNELS.select::<T, T>())?;
    factor_kernels(&module, "build_spin_overlap_factor_rows")
}

/// Load the general evaluator and one kernel per generated rank pair.
/// # Arguments:
/// - `module`: Fatbin for this scalar pairing.
/// - `name`: Base name of the overlap or one-body factor kernel.
/// # Returns:
/// - `Vec<CudaFunction>`: Kernels in the host's rank order.
/// # Errors:
/// - A kernel cannot be loaded.
fn factor_kernels(
    module: &Arc<CudaModule>,
    name: &str,
) -> Result<Vec<CudaFunction>, DriverError> {
    // Slot (0, 0) uses the general kernel, as do ranks beyond MAXEXCIT.
    let mut factors = vec![module.load_function(name)?];
    for rx in 0..=MAXEXCIT {
        for rw in 0..=MAXEXCIT {
            if rx + rw > 0 {
                let name = format!("{name}_{rx}_{rw}");
                factors.push(module.load_function(&name)?);
            }
        }
    }
    Ok(factors)
}

/// Upload the same-parent couplings built by `build_orthogonal_one_body_block`.
/// # Arguments:
/// - `device`: GPU assigned to this rank.
/// - `spin`: Parent entries in the same order as the compressed rows.
/// - `block`: This rank's identical-occupation and single-excitation couplings.
/// # Returns
/// - `DeviceOrthogonalOneBodyBlock<T>`: Compressed rows in device memory.
/// # Errors
/// - Propagates allocation and transfer failures.
fn build_orthogonal_one_body_block_device<T: NOCIScalar>(
    device: &Device,
    spin: &SpinFactorisation,
    block: &OrthogonalOneBodyBlock<T>,
) -> Result<DeviceOrthogonalOneBodyBlock<T>, DriverError> {
    // Split the host tuples into fields lazily so only one slab is live at a time.
    let targets = &spin.parents[block.parent].entries;
    let singles = &block.singles;
    let same = &block.same;
    let offsets = |rows: &[usize]| upload_field_device(device, rows.iter().map(|&i| i as u64));

    Ok(DeviceOrthogonalOneBodyBlock {
        single_offsets: offsets(&block.starts)?,
        single_source: upload_field_device(device, singles.iter().map(|&(i, _)| i as u64))?,
        single_f: upload_field_device(device, singles.iter().map(|&(_, f)| f.to_device()))?,
        same_offsets: offsets(&block.same_starts)?,
        same_source: upload_field_device(device, same.iter().map(|&(i, _, _)| i as u64))?,
        same_f: upload_field_device(device, same.iter().map(|&(_, f, _)| f.to_device()))?,
        same_s: upload_field_device(device, same.iter().map(|&(_, _, s)| s.to_device()))?,
        targets: upload_field_device(device, targets.iter().map(|e| e.det as u64))?,
        alphas: upload_field_device(device, targets.iter().map(|e| e.a as u64))?,
        ntarget: targets.len() as u64,
    })
}

/// Upload one field of the compressed Slater-Condon rows in bounded transfers.
/// # Arguments:
/// - `device`: GPU applying this rank's rows.
/// - `values`: Field entries in the order used by the kernel.
/// # Returns
/// - `CudaSlice<S>`: The field, with a sentinel for an empty array.
/// # Errors
/// - Propagates allocation and transfer failures.
fn upload_field_device<S: DeviceRepr>(
    device: &Device,
    values: impl ExactSizeIterator<Item = S>,
) -> Result<CudaSlice<S>, DriverError> {
    let mut slab = DeviceSlab::new(&device.stream, values.len())?;
    slab.push(values)?;
    slab.finish()
}

/// Count the extra device allocations when regenerating Wick rows. Descriptors
/// are shared by all uses of a layout and both spins reuse the same Wick scratch.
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
        let mut pair = 0;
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
            pair += 2 * ns as u128 * nt as u128;
            if rt.max(rs) > MAXEXCIT {
                lmax = lmax.max(rt + rs);
            }
        }
        factors = factors.max(pair);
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
