// noci/factorise/onebody/memory.rs
//! Per-rank memory checks for the matrix-free NOCI-PT2 operator.

// Standard library imports.
use std::fs::read_to_string;
use std::path::Path;

// External crate imports.
use mpi::collective::{CommunicatorCollectives, SystemOperation};
use mpi::topology::Communicator;
use ndarray::Axis;
use rayon::prelude::*;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{Bits, SpinStringData};
use crate::elements::NOCIData;
use crate::elements::nonorthogonalwicks::{SINGULARTOL, SameSpinBuild};
#[cfg(feature = "gpu")]
use crate::gpu::Device;
use crate::hash::FastMap;
use crate::input::{SNOCIPreconditioner, SNOCIStorage};

// Parent/sibling imports.
use super::super::contracted::{ContractedPair, ContractionPoint, EPSNODES};
#[cfg(feature = "gpu")]
use super::super::contracted::{ContractionSize, STAGING};
use super::super::{FactorEntry, ParentSpinSpace, SpinFactorisation, StringSlot};
use super::generators::GeneratorPairs;
use super::{OneBodyBlock, OneBodyContraction, TransientOneBodyBlock};

/// Allow for allocator overhead, library workspaces and changes in free memory during setup.
const RESERVEPERCENT: u128 = 10;

/// Available bytes after accounting for fixed blocks and the linear solver. Use wide
/// arithmetic because products of string counts can exceed the address space.
#[derive(Clone, Copy)]
pub(super) struct OneBodyMemory {
    /// Host allocations are needed even when the operator is uploaded.
    host: u128,
    /// Only ranks with a usable CUDA context have a second memory constraint.
    pub(super) device: Option<u128>,
    /// Streaming multiprocessors used to dimension the transient Wick workspace.
    #[cfg(feature = "gpu")]
    sms: usize,
}

/// Local reservations for a prefix of the ordered pairs owned by this rank.
pub(super) struct PairBudget {
    /// Common determinant layouts and work arrays have already been charged here.
    base: OneBodyMemory,
    /// Cumulative host and device bytes, including zero pairs. Empty for an
    /// upper bound that fits on every rank without computing the point counts.
    prefix: Vec<(u128, u128)>,
    /// First limiting rank, or `None` when the full representation fits.
    pub(super) limit: Option<String>,
}

impl PairBudget {
    /// Leave room for the complementary Wick products on ranks that can hold them.
    /// # Arguments:
    /// - `self`: Cumulative pair costs in application order.
    /// - `reserve`: Host and device storage for the remaining factorised products.
    /// # Returns:
    /// - Pair count and memory remaining after the selected pairs.
    pub(super) fn take(
        &self,
        reserve: (u128, u128),
    ) -> (usize, OneBodyMemory) {
        if self.prefix.is_empty() {
            return (usize::MAX, self.base);
        }
        let mut remaining = self.base;
        let count = self
            .prefix
            .partition_point(|&(h, d)| remaining.fits(h + reserve.0, d + reserve.1))
            .saturating_sub(1);
        let (ram, vram) = self.prefix[count];
        remaining.host -= ram;
        if let Some(device) = remaining.device.as_mut() {
            *device -= vram;
        }
        (count, remaining)
    }
}

/// Storage for conventional spin products. Work arrays are reused across blocks.
#[derive(Default)]
pub(super) struct FactorMemory {
    /// Two first contractions and the determinant layouts.
    pub(super) work: (u128, u128),
    /// Uncompressed byte count for reporting on ranks that own no Wick rows.
    pub(super) tables: u128,
    /// Total bytes when storing the factors, including any upload buffers.
    stored: (u128, u128),
}

/// Counts common to the host and device representations of one spin of a generator pair.
struct SpinStorage {
    /// Occupied orbitals.
    o: u128,
    /// Virtual orbitals.
    v: u128,
    /// Packed hole pairs.
    holes: u128,
    /// All target strings.
    strings: u128,
    /// Target strings with two replacements.
    doubles: u128,
}

/// Require the same decision on all ranks, including ranks with no local pairs.
/// # Arguments:
/// - `world`: Ranks sharing the product.
/// - `local`: Whether this rank can use the proposed representation.
/// # Returns:
/// - `bool`: Whether every rank can use it.
pub(super) fn unanimous(
    world: &impl Communicator,
    local: bool,
) -> bool {
    let mut all = 0;
    world.all_reduce_into(&i32::from(local), &mut all, SystemOperation::min());
    all != 0
}

/// Read a Linux memory counter in KiB and return bytes.
/// # Arguments:
/// - `path`: Process or system memory statistics.
/// - `key`: Name of the counter including the trailing colon.
/// # Returns:
/// - `Option<u128>`: Bytes if the counter is available.
fn memory_counter(
    path: &str,
    key: &str,
) -> Option<u128> {
    let stats = read_to_string(path).ok()?;
    let value = stats.lines().find_map(|s| s.strip_prefix(key))?;
    Some(value.split_whitespace().next()?.parse::<u128>().ok()? * 1024)
}

/// Share available RAM among local ranks. Respect finite cgroup v2 limits on the job
/// and its ancestors, and any limit on the address space of this process.
/// # Arguments:
/// - `node`: Ranks in the same shared-memory domain.
/// # Returns:
/// - `u128`: Bytes per rank. Without a readable limit retain the previous host policy.
fn available_memory(node: &impl Communicator) -> u128 {
    let mut free = memory_counter("/proc/meminfo", "MemAvailable:").unwrap_or(usize::MAX as u128);
    let root = Path::new("/sys/fs/cgroup");
    if let Ok(groups) = read_to_string("/proc/self/cgroup")
        && let Some(group) = groups.lines().find_map(|s| s.strip_prefix("0::/"))
    {
        let path = root.join(group);
        for dir in path.ancestors().take_while(|p| p.starts_with(root)) {
            let read = |file: &str| {
                read_to_string(dir.join(file))
                    .ok()?
                    .trim()
                    .parse::<u128>()
                    .ok()
            };
            if let Some(limit) = read("memory.max")
                && let Some(used) = read("memory.current")
            {
                free = free.min(limit.saturating_sub(used));
            }
        }
    }
    free /= node.size() as u128;
    if let Ok(limits) = read_to_string("/proc/self/limits")
        && let Some(line) = limits
            .lines()
            .find_map(|s| s.strip_prefix("Max address space"))
        && let Some(limit) = line
            .split_whitespace()
            .next()
            .and_then(|s| s.parse::<u128>().ok())
        && let Some(used) = memory_counter("/proc/self/status", "VmSize:")
    {
        free = free.min(limit.saturating_sub(used));
    }
    free
}

/// Share free device memory only among ranks using this GPU. Ordinals can be remapped
/// independently by the scheduler, so compare UUIDs within the shared-memory domain.
/// # Arguments:
/// - `node`: Ranks on this node, including those without a CUDA context.
/// # Returns:
/// - Free bytes per rank and the multiprocessor count of the selected GPU.
#[cfg(feature = "gpu")]
fn available_memory_device(node: &impl Communicator) -> Option<(u128, usize)> {
    let info = Device::new().ok().and_then(|device| {
        let context = device.stream.context();
        let uuid = context.uuid().ok()?.bytes.map(|b| b as u8);
        Some((uuid, context.mem_get_info().ok()?.0, device.sms))
    });
    let (id, _, _) = info.unwrap_or_default();
    let mut ids = vec![0u8; id.len() * node.size() as usize];
    node.all_gather_into(&id[..], &mut ids[..]);
    let sharers = ids.chunks_exact(id.len()).filter(|&gpu| gpu == id).count();
    let (_, bytes, sms) = info?;
    Some(((bytes / sharers) as u128, sms))
}

/// The device pair record has eleven layout indices, two point offsets and a reference offset.
const DEVICE_PAIR_BYTES: u128 = 14 * size_of::<u64>() as u128;

/// Count the determinant entries, spin slots, single rows and empty-array sentinels.
/// # Arguments:
/// - `parent`: Original or local reference sharing its indices across pairs.
/// # Returns:
/// - `u128`: Device bytes for the shared contraction layout.
fn layout_bytes_device(parent: &ParentSpinSpace) -> u128 {
    let strings = (parent.aslots.len() + parent.bslots.len()) as u128;
    8 * (3 * parent.entries.len() as u128 + 8 * strings + 3)
}

impl SpinStorage {
    /// Count the targets once for all source generators in this row.
    /// # Arguments:
    /// - `n`: Number of orbitals.
    /// - `occupation`: Reference occupation for this spin.
    /// - `slots`: Target spin strings.
    /// # Returns:
    /// - `Self`: Dimensions of the same-spin products.
    fn new(
        n: usize,
        occupation: Bits,
        slots: &[StringSlot],
    ) -> Self {
        let o = occupation.count_ones() as u128;
        Self {
            o,
            v: n as u128 - o,
            holes: o * o.saturating_sub(1) / 2,
            strings: slots.len() as u128,
            doubles: slots.iter().filter(|slot| slot.rank == 2).count() as u128,
        }
    }

    /// Count interpolation points per pair when the upper bound exceeds the memory limit.
    /// Use the same orbital ordering, SVD and singular-value cutoff as `ContractionPoint`.
    /// # Arguments:
    /// - `data`: Generator references with the original AO overlap.
    /// - `alpha`: Whether to use the alpha spin.
    /// - `target`: Bra generator.
    /// - `sources`: Ket generators owned by this rank.
    /// # Returns:
    /// - `Vec<u8>`: Points in source order, capped at the supported interpolation order.
    fn points<T: NOCIScalar>(
        data: &NOCIData<'_, T>,
        alpha: bool,
        target: usize,
        sources: impl Iterator<Item = usize>,
    ) -> Vec<u8> {
        let occupied = |g: usize| {
            let p = &data.space.parents()[g];
            let (c, occ) = if alpha { (&p.ca, p.oa) } else { (&p.cb, p.ob) };
            c.select(Axis(1), &occ.ones().collect::<Vec<_>>())
        };
        let bra = occupied(target);
        if bra.ncols() == 0 {
            return sources.map(|_| 1).collect();
        }
        sources
            .map(|s| {
                let (sv, ..) =
                    SameSpinBuild::perform_ortho_and_svd_and_rotate(&data.ao.s, &bra, &occupied(s));
                (1 + sv.iter().filter(|&&v| v < SINGULARTOL).count()).min(EPSNODES.len()) as u8
            })
            .collect()
    }

    /// Count the triples grouped by occupied pair once per target spin, allowing
    /// for growth of the inner vectors.
    fn indices(&self) -> u128 {
        self.holes * size_of::<Vec<(usize, usize, usize)>>() as u128
            + (2 * self.doubles + 3 * self.holes) * size_of::<(usize, usize, usize)>() as u128
    }

    /// Count host reference products and orbital transformations.
    /// # Arguments:
    /// - `self`: Target dimensions.
    /// - `pairs`: Number of source generators owned by this rank.
    /// - `points`: Sum of interpolation counts for these pairs.
    /// # Returns:
    /// - `u128`: Host bytes for this spin.
    fn storage_bytes<T: NOCIScalar>(
        &self,
        pairs: u128,
        points: u128,
    ) -> u128 {
        let scalar = size_of::<T>() as u128;
        let n = self.o + self.v;
        // G, alpha, beta and Q together have n^2 entries, as does the transformed Fock matrix.
        pairs * 2 * scalar * self.strings
            + points * (size_of::<ContractionPoint<T>>() as u128 + 2 * scalar * n * n)
    }

    /// Count device reference products, packed indices and orbital transformations.
    /// # Arguments:
    /// - `self`: Target dimensions.
    /// - `pairs`: Number of source generators owned by this rank.
    /// - `points`: Sum of interpolation counts for these pairs.
    /// # Returns:
    /// - `u128`: Device bytes for this spin.
    fn storage_bytes_device<T: NOCIScalar>(
        &self,
        pairs: u128,
        points: u128,
    ) -> u128 {
        let scalar = size_of::<T>() as u128;
        let n = self.o + self.v;
        // Only F and S at the reference are pair-specific. The occupied products
        // are expanded in the workspace, never stored for all pairs.
        pairs * 2 * scalar * self.strings + points * scalar * (2 * n * n + self.o * self.v + 2)
    }
}

impl OneBodyMemory {
    /// Set aside the GMRES basis and the full-length working vectors for the projection,
    /// preconditioner, Krylov operations and result. Fixed host blocks are already resident.
    /// # Arguments:
    /// - `data`: Candidate basis and GMRES parameters.
    /// - `spin`: Original spin strings for the fixed contraction layouts.
    /// - `blocks`: Original frame blocks before uploading the operator.
    /// - `world`: Ranks solving this linear system.
    /// # Returns:
    /// - `Self`: Bytes available for optional contractions on this rank.
    pub(super) fn new<T: NOCIScalar, R: NOCIScalar>(
        data: &NOCIData<'_, T>,
        spin: &SpinFactorisation,
        blocks: &[OneBodyBlock<T>],
        world: &impl Communicator,
    ) -> Self {
        let node = world.split_shared(world.rank());
        let free = available_memory(&node);
        #[cfg(feature = "gpu")]
        let (device, sms) = {
            let free = available_memory_device(&node);
            if unanimous(world, free.is_some()) {
                free.unzip()
            } else {
                (None, None)
            }
        };
        #[cfg(not(feature = "gpu"))]
        let device: Option<u128> = None;

        let n = data.space.len();
        let opts = data.input.snoci.as_ref().unwrap();
        let gmres = &opts.gmres;
        let column = size_of::<R>() as u128 * (gmres.restart as u128 + 1);
        // Budget 24 replicated vectors for the projections, preconditioner, GMRES
        // temporaries and solution, in addition to the Arnoldi columns.
        // The wall recurrence also holds the variance, right-hand side, update and metric
        // product. Reuse those buffers at every order, independently of the Arnoldi basis.
        let vectors = match opts.preconditioner {
            SNOCIPreconditioner::WallChebyshev => 28,
            _ => 24,
        };
        let work = vectors * size_of::<R>() as u128 * n as u128;
        let usable = |bytes: u128| bytes * (100 - RESERVEPERCENT) / 100;
        let mut host = usable(free).saturating_sub(work);
        #[cfg(feature = "gpu")]
        let rows =
            crate::maths::gmres::ArnoldiRows::local_rows(world, device.is_some(), n, R::LANES)
                .map_or(n, |rows| rows.len());
        #[cfg(not(feature = "gpu"))]
        let rows = n;
        let mut device =
            device.map(|bytes| usable(bytes).saturating_sub(work + column * rows as u128));
        if let Some(bytes) = device.as_mut() {
            // Compressed same-frame rows are replicated. Upload one block at a time.
            let mut staging = 0;
            let mut layouts = vec![false; spin.nparents()];
            #[cfg(feature = "gpu")]
            let mut size = ContractionSize::default();
            for block in blocks {
                if let OneBodyBlock::Orthogonal(b) = block {
                    let scalar = size_of::<T>() as u128;
                    let indices =
                        b.starts.len() + b.same_starts.len() + 2 * b.starts.len().saturating_sub(1);
                    let rows = (8 + scalar) * b.singles.len() as u128
                        + (8 + 2 * scalar) * b.same.len() as u128
                        + 8 * indices as u128;
                    *bytes = bytes.saturating_sub(rows);
                    staging = staging.max(2 * rows);
                } else if let OneBodyBlock::Contracted(pair) = block {
                    // Original SD pairs also need device transformations, but their
                    // host matrices already contributed to the RAM reading.
                    let t = pair.target_parent;
                    let p = &spin.parents[t];
                    let parent = &data.space.parents()[t];
                    let n = parent.ca.ncols();
                    let alpha = SpinStorage::new(n, parent.oa, &p.aslots);
                    let beta = SpinStorage::new(n, parent.ob, &p.bslots);
                    let (na, nb) = pair.point_counts();
                    *bytes = bytes.saturating_sub(
                        alpha.storage_bytes_device::<T>(1, na as u128)
                            + beta.storage_bytes_device::<T>(1, nb as u128)
                            + DEVICE_PAIR_BYTES,
                    );
                    layouts[t] = true;
                    layouts[pair.source_parent] = true;
                }
            }
            for ((p, parent), upload) in spin.parents.iter().zip(data.space.parents()).zip(layouts)
            {
                if upload {
                    *bytes = bytes.saturating_sub(layout_bytes_device(p));
                    #[cfg(feature = "gpu")]
                    for (occ, slots) in [(parent.oa, &p.aslots), (parent.ob, &p.bslots)] {
                        let o = occ.count_ones() as usize;
                        size.include(o, parent.ca.ncols() - o, slots);
                    }
                    #[cfg(not(feature = "gpu"))]
                    let _ = parent;
                }
            }
            #[cfg(feature = "gpu")]
            {
                let (_, work) = size.capacity::<T>(1);
                *bytes = bytes.saturating_sub(work);
                if work != 0 {
                    staging = staging.max(5 * STAGING as u128);
                }
            }
            host = host.saturating_sub(staging);
        } else {
            host = host.saturating_sub(column * n as u128);
        }

        Self {
            host,
            device,
            #[cfg(feature = "gpu")]
            sms: sms.unwrap_or_default(),
        }
    }

    /// Check both copies. CUDA ranks always keep the host representation as well.
    /// # Arguments:
    /// - `self`: Available storage on this rank.
    /// - `host`: Additional host bytes.
    /// - `device`: Additional device bytes.
    /// # Returns:
    /// - `bool`: Whether this rank can keep both copies.
    pub(super) fn fits(
        &self,
        host: u128,
        device: u128,
    ) -> bool {
        host <= self.host && self.device.is_none_or(|free| device <= free)
    }

    /// Agree on storage before any rank allocates it.
    /// # Arguments:
    /// - `self`: Available storage on this rank.
    /// - `world`: Ranks sharing the operator.
    /// - `host`: Additional host bytes.
    /// - `device`: Additional device bytes.
    /// # Returns:
    /// - `Result<(), String>`: Success or the first limiting memory pool and rank.
    fn check(
        &self,
        world: &impl Communicator,
        host: u128,
        device: u128,
    ) -> Result<(), String> {
        let rank = |short| if short { world.rank() } else { world.size() };
        let local = [
            rank(host > self.host),
            rank(self.device.is_some_and(|free| device > free)),
        ];
        let mut first = [0; 2];
        world.all_reduce_into(&local[..], &mut first[..], SystemOperation::min());
        let limited = first[0].min(first[1]);
        if limited == world.size() {
            return Ok(());
        }

        let pool = if limited == first[0] { "host" } else { "GPU" };
        let location = if world.size() > 1 {
            format!(" on rank {limited}")
        } else {
            String::new()
        };
        Err(format!("insufficient {pool} memory{location}"))
    }

    /// Check the local generator products before allocating any pair transformations.
    /// # Arguments:
    /// - `self`: Remaining bytes after the fixed blocks and GMRES.
    /// - `data`: Local reference occupations within each original orbital frame.
    /// - `spin`: Strings and entries relative to each local reference.
    /// - `plan`: Ordered local targets and sources used in the application.
    /// - `minimum`: Minimum bytes needed to form the local candidate layout.
    /// - `world`: Ranks sharing the product.
    /// # Returns:
    /// - Local prefix costs and the first limiting rank, if any.
    pub(super) fn reserve_generators<T: NOCIScalar>(
        &self,
        data: &NOCIData<'_, T>,
        spin: &SpinFactorisation,
        plan: &GeneratorPairs,
        minimum: (u128, u128),
        world: &impl Communicator,
    ) -> PairBudget {
        let parents = data.space.parents();
        let mut host = 0;
        let mut device = 0;
        let mut scratch = 0;
        #[cfg(feature = "gpu")]
        let mut size = ContractionSize::default();
        // The local spin layouts are shared by all pairs of a generator. The host
        // stores entries in both spin orders and gathers one amplitude for each entry.
        let mut rows = Vec::with_capacity(spin.nparents());
        for (q, t) in plan.targets() {
            let parent = &parents[t];
            let p = &spin.parents[t];
            let n = parent.ca.ncols();
            let spins = [
                SpinStorage::new(n, parent.oa, &p.aslots),
                SpinStorage::new(n, parent.ob, &p.bslots),
            ];
            let count = plan.sources(q, t).count() as u128;
            let entries = p.entries.len() as u128;
            let strings = spins[0].strings + spins[1].strings;
            let groups = 2 * size_of::<Vec<usize>>() + 6 * size_of::<usize>();
            host += (size_of::<StringSlot>() + size_of::<SpinStringData>() + groups) as u128
                * strings
                + 4 * size_of::<FactorEntry>() as u128 * entries;
            device += layout_bytes_device(p);
            // Reserve ten doubles-sized arrays for the overlapping amplitude
            // transformations and same-spin products of a worker.
            #[cfg(feature = "gpu")]
            for (shape, slots) in spins.iter().zip([&p.aslots, &p.bslots]) {
                size.include(shape.o as usize, shape.v as usize, slots);
            }
            for shape in &spins {
                host += shape.indices();
                let ov = shape.o * shape.v;
                scratch = scratch.max(10 * ov * ov * size_of::<T>() as u128);
            }
            rows.push((q, t, spins, count));
        }
        // Target rows run concurrently on the host and sequentially on one CUDA stream.
        host += scratch * rayon::current_num_threads().min(spin.nparents()) as u128;
        #[cfg(feature = "gpu")]
        if self.device.is_some() {
            host += 5 * STAGING as u128;
            device += size.capacity::<T>(spin.nparents()).1;
        }

        // When the upper bound fits, the count needs no SVD. Both backends use
        // the same ordered pairs and interpolation multiplicities.
        let cost = |spins: &[SpinStorage; 2], count: u128, points: [u128; 2]| {
            // Reserve space for the two cache keys, source lists and batch descriptors.
            let mut ram = count * (size_of::<ContractedPair<T>>() as u128 + 512);
            let mut vram = count * DEVICE_PAIR_BYTES;
            for (shape, n) in spins.iter().zip(points) {
                ram += shape.storage_bytes::<T>(count, n);
                vram += shape.storage_bytes_device::<T>(count, n);
            }
            (ram, vram)
        };
        host = host.max(minimum.0);
        device = device.max(minimum.1);
        let active = self.fits(host, device);
        let mut base = *self;
        if active {
            base.host -= host;
            if let Some(free) = base.device.as_mut() {
                *free -= device;
            }
        } else {
            rows.clear();
        }
        let (mut ram, mut vram) = (0, 0);
        for (_, _, spins, count) in &rows {
            let (h, d) = cost(spins, *count, [*count * EPSNODES.len() as u128; 2]);
            ram += h;
            vram += d;
        }
        if unanimous(world, active && base.fits(ram, vram)) {
            base.host -= ram;
            if let Some(free) = base.device.as_mut() {
                *free -= vram;
            }
            return PairBudget {
                base,
                prefix: Vec::new(),
                limit: None,
            };
        }

        // Retain cumulative costs only up to the first pair that cannot fit. The
        // remaining memory for any shorter prefix is then available without a new SVD.
        let mut prefix = vec![(0, 0)];
        let mut seen = FastMap::default();
        (ram, vram) = (0, 0);
        'budget: for chunk in rows.chunks(rayon::current_num_threads()) {
            let points = chunk
                .par_iter()
                .map(|&(q, t, _, _)| {
                    [true, false]
                        .map(|alpha| SpinStorage::points(data, alpha, t, plan.sources(q, t)))
                })
                .collect::<Vec<_>>();
            for (&(q, t, ref spins, _), [alpha, beta]) in chunk.iter().zip(points) {
                for ((a, b), s) in alpha.into_iter().zip(beta).zip(plan.sources(q, t)) {
                    // Charge a shared transformation at its first use, so every
                    // shorter prefix still includes all the points it needs.
                    let nodes = [0, 1].map(|k| {
                        let key = [k, plan.ids[t][k], plan.ids[s][k]];
                        if seen.insert(key, ()).is_none() {
                            [a, b][k] as u128
                        } else {
                            0
                        }
                    });
                    let (h, d) = cost(spins, 1, nodes);
                    ram += h;
                    vram += d;
                    if !base.fits(ram, vram) {
                        break 'budget;
                    }
                    prefix.push((ram, vram));
                }
            }
        }
        let limit = self.check(world, host + ram, device + vram).err();
        PairBudget {
            base,
            prefix,
            limit,
        }
    }

    /// Check the first contraction buffers and then the optional persistent factor tables.
    /// A disk-backed table still has a complete copy on the GPU.
    /// # Arguments:
    /// - `self`: Bytes remaining after the generator products.
    /// - `spin`: Original frame strings.
    /// - `nparent`: Number of original frames before restricting the layouts.
    /// - `blocks`: Uncovered spin products.
    /// - `requested`: Input factor storage policy.
    /// # Returns:
    /// - `FactorMemory`: Requirements with and without persistent tables.
    pub(super) fn factor_memory<'a, T: NOCIScalar, R: NOCIScalar>(
        &self,
        spin: &SpinFactorisation,
        nparent: usize,
        blocks: impl Iterator<Item = &'a TransientOneBodyBlock> + Clone,
        requested: SNOCIStorage,
    ) -> FactorMemory {
        let mut tables = 0;
        let mut scratch = 0;
        let mut indices = 0;
        let mut staging = 0;
        #[cfg(feature = "gpu")]
        let transient = if self.device.is_some() {
            super::device::transient_bytes_device::<T>(spin, blocks.clone(), self.sms)
        } else {
            0
        };
        #[cfg(not(feature = "gpu"))]
        let transient = 0;
        // Compact determinant entries and the two lists indexing them by spin,
        // including the packed Wick sources and the vector headers for each string.
        let mut layouts = 0;
        for p in &spin.parents[nparent..] {
            let strings = (p.areps.len() + p.breps.len()) as u128;
            layouts +=
                64 * p.entries.len() as u128 + (size_of::<SpinStringData>() as u128 + 96) * strings;
        }
        for b in blocks {
            let (ta, tb) = spin.parent_component_counts(b.target_parent);
            let (sa, sb) = spin.parent_component_counts(b.source_parent);
            let alpha = ta as u128 * sa as u128 * size_of::<T>() as u128;
            let beta = tb as u128 * sb as u128 * size_of::<T>() as u128;
            tables += 2 * (alpha + beta);
            staging = staging.max(alpha.max(beta));
            let (first, second) = match b.contraction {
                OneBodyContraction::AFirst => (ta, sb),
                OneBodyContraction::BFirst => (tb, sa),
            };
            scratch = scratch.max(2 * first as u128 * second as u128 * size_of::<R>() as u128);
            let targets = spin.parents[b.target_parent].entries.len() as u128;
            let sources = spin.parents[b.source_parent].entries.len() as u128;
            indices += 8 * (2 * sources + 3 * targets + second as u128 + 1);
        }

        let host = layouts + if self.device.is_some() { 0 } else { scratch };
        let device = scratch + indices;
        let stored = if matches!(requested, SNOCIStorage::RAM) {
            tables
        } else {
            0
        };
        let upload = if self.device.is_some() { staging } else { 0 };
        FactorMemory {
            tables,
            work: (host, device + transient),
            stored: (host + stored + upload, device + tables),
        }
    }

    /// Distribute the complementary factor rows over ranks with enough remaining
    /// memory. All ranks still contribute their own contracted pairs to the same sum.
    /// # Arguments:
    /// - `self`: Free storage after the selected pairs and compact spin layouts.
    /// - `cost`: Requirements of all uncovered rectangles.
    /// - `requested`: Input storage policy.
    /// - `world`: Ranks sharing the product.
    /// # Returns:
    /// - Storage and this rank's row partition, or `None` if no rank fits the work arrays.
    pub(super) fn factor_storage(
        &self,
        cost: &FactorMemory,
        requested: SNOCIStorage,
        world: &impl Communicator,
    ) -> Option<(SNOCIStorage, Option<(usize, usize)>)> {
        let (h, d) = cost.work;
        let local = if !matches!(requested, SNOCIStorage::None)
            && self.fits(cost.stored.0, cost.stored.1)
        {
            2u8
        } else if self.fits(h, d) {
            1
        } else {
            0
        };
        let mut ranks = vec![0u8; world.size() as usize];
        world.all_gather_into(&local, &mut ranks[..]);
        let mode = *ranks.iter().max()?;
        if mode == 0 {
            return None;
        }
        let storage = if mode == 2 {
            requested
        } else {
            SNOCIStorage::None
        };
        let workers = |end: usize| ranks[..end].iter().filter(|&&m| m == mode).count();
        let partition =
            (local == mode).then(|| (workers(world.rank() as usize), workers(ranks.len())));
        Some((storage, partition))
    }
}
