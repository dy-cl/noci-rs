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
use crate::input::SNOCIStorage;

// Parent/sibling imports.
use super::super::contracted::{ContractedPair, ContractionPoint, EPSNODES};
use super::super::{FactorEntry, ParentSpinSpace, SpinFactorisation, StringSlot};
use super::{OneBodyBlock, OneBodyContraction};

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
/// - `Option<u128>`: Bytes per rank on the selected GPU.
#[cfg(feature = "gpu")]
fn available_memory_device(node: &impl Communicator) -> Option<u128> {
    let info = Device::new().ok().and_then(|device| {
        let context = device.stream.context();
        let uuid = context.uuid().ok()?.bytes.map(|b| b as u8);
        Some((uuid, context.mem_get_info().ok()?.0))
    });
    let (id, _) = info.unwrap_or_default();
    let mut ids = vec![0u8; id.len() * node.size() as usize];
    node.all_gather_into(&id[..], &mut ids[..]);
    let sharers = ids.chunks_exact(id.len()).filter(|&gpu| gpu == id).count();
    Some((info?.1 / sharers) as u128)
}

/// Count both views of each determinant, slots, single columns and index sentinels.
/// # Arguments:
/// - `parent`: Original or local reference sharing its indices across pairs.
/// # Returns:
/// - `u128`: Device bytes for the shared contraction layout.
fn layout_bytes_device(parent: &ParentSpinSpace) -> u128 {
    let strings = (parent.aslots.len() + parent.bslots.len()) as u128;
    8 * (6 * parent.entries.len() as u128 + 9 * strings + 27)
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

    /// Count host reference products, grouped doubles and orbital transformations.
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
        // A Vec of triples per hole pair, allowing for growth of the inner vectors.
        let indices = self.holes * size_of::<Vec<(usize, usize, usize)>>() as u128
            + (2 * self.doubles + 3 * self.holes) * size_of::<(usize, usize, usize)>() as u128;
        // G, alpha, beta and Q together have n^2 entries, as does the transformed Fock matrix.
        pairs * (2 * scalar * self.strings + indices)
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
        let indices = (4 * self.doubles + 2 * self.holes + 3) * size_of::<u64>() as u128;
        // The device also retains the packed hole-pair products for cuBLAS.
        let packed = 2 * self.holes * (self.holes + self.o * self.v);
        pairs * (7 * scalar * self.strings + indices) + points * scalar * (2 * n * n + packed)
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
        let device = {
            let free = available_memory_device(&node);
            if unanimous(world, free.is_some()) {
                free
            } else {
                None
            }
        };
        #[cfg(not(feature = "gpu"))]
        let device: Option<u128> = None;

        let n = data.space.len();
        let gmres = &data.input.snoci.as_ref().unwrap().gmres;
        let column = size_of::<R>() as u128 * (gmres.restart as u128 + 1);
        // Budget 24 replicated vectors for the projections, preconditioner, GMRES
        // temporaries and solution, in addition to the Arnoldi columns.
        let work = 24 * size_of::<R>() as u128 * n as u128;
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
                            + beta.storage_bytes_device::<T>(1, nb as u128),
                    );
                    layouts[t] = true;
                    layouts[pair.source_parent] = true;
                }
            }
            for (p, upload) in spin.parents.iter().zip(layouts) {
                if upload {
                    *bytes = bytes.saturating_sub(layout_bytes_device(p));
                }
            }
            host = host.saturating_sub(staging);
        } else {
            host = host.saturating_sub(column * n as u128);
        }

        Self { host, device }
    }

    /// Check both copies. CUDA ranks always keep the host representation as well.
    /// # Arguments:
    /// - `self`: Available storage on this rank.
    /// - `host`: Additional host bytes.
    /// - `device`: Additional device bytes.
    /// # Returns:
    /// - `bool`: Whether this rank can keep both copies.
    fn fits(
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
    pub(super) fn check(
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
    /// - `frames`: Generator indices grouped by original frame.
    /// - `pairs`: Eligible source frames per target frame.
    /// - `owned`: Distribution of ordered generator pairs.
    /// - `world`: Ranks sharing the product.
    /// # Returns:
    /// - Success or the estimated number of pairs that fit across all ranks and the reason.
    pub(super) fn reserve_generators<T: NOCIScalar>(
        &mut self,
        data: &NOCIData<'_, T>,
        spin: &SpinFactorisation,
        frames: &[Vec<usize>],
        pairs: &[Vec<usize>],
        owned: impl Fn(usize, usize) -> bool + Sync + Copy,
        world: &impl Communicator,
    ) -> Result<(), (usize, String)> {
        let parents = data.space.parents();
        let mut host = 0;
        let mut device = 0;
        let mut scratch = 0;
        let sources = |q: usize, t: usize| {
            pairs[q]
                .iter()
                .flat_map(|&p| &frames[p])
                .copied()
                .filter(move |&s| owned(t, s))
        };
        // The local spin layouts are shared by all pairs of a generator. The host
        // stores entries in both spin orders and gathers one amplitude for each entry.
        let mut rows = Vec::with_capacity(spin.nparents());
        for (q, targets) in frames.iter().enumerate() {
            for &t in targets {
                let parent = &parents[t];
                let p = &spin.parents[t];
                let n = parent.ca.ncols();
                let spins = [
                    SpinStorage::new(n, parent.oa, &p.aslots),
                    SpinStorage::new(n, parent.ob, &p.bslots),
                ];
                let count = sources(q, t).count() as u128;
                let entries = p.entries.len() as u128;
                let strings = spins[0].strings + spins[1].strings;
                let groups = 2 * size_of::<Vec<usize>>() + 6 * size_of::<usize>();
                host += (size_of::<StringSlot>() + size_of::<SpinStringData>() + groups) as u128
                    * strings
                    + 4 * size_of::<FactorEntry>() as u128 * entries;
                device += layout_bytes_device(p);
                // Reserve ten doubles-sized arrays for the overlapping amplitude
                // transformations and same-spin products of a worker.
                for shape in &spins {
                    let ov = shape.o * shape.v;
                    scratch = scratch.max(10 * ov * ov * size_of::<T>() as u128);
                }
                rows.push((q, t, spins, count));
            }
        }
        // Target rows run concurrently on the host and sequentially on one CUDA stream.
        host += scratch * rayon::current_num_threads().min(spin.nparents()) as u128;
        device += scratch;

        // When the upper bound fits, the count needs no SVD. Both backends use
        // the same ordered pairs and interpolation multiplicities.
        let cost = |spins: &[SpinStorage; 2], count: u128, points: [u128; 2]| {
            let mut ram = count * size_of::<ContractedPair<T>>() as u128;
            let mut vram = 0;
            for (shape, n) in spins.iter().zip(points) {
                ram += shape.storage_bytes::<T>(count, n);
                vram += shape.storage_bytes_device::<T>(count, n);
            }
            (ram, vram)
        };
        let (mut ram, mut vram) = (host, device);
        let mut fit = 0usize;
        for (_, _, spins, count) in &rows {
            let (h, d) = cost(spins, *count, [*count * EPSNODES.len() as u128; 2]);
            ram += h;
            vram += d;
            fit += *count as usize;
        }

        // For a tight budget count a prefix in target/source order on each rank.
        // Limit the temporary point counts to one row per worker. Stop on the first
        // pair that exceeds either budget, without constructing any pair matrices.
        if !self.fits(ram, vram) {
            (ram, vram) = (host, device);
            fit = 0;
            'budget: for chunk in rows.chunks(rayon::current_num_threads()) {
                if !self.fits(ram, vram) {
                    break;
                }
                let points = chunk
                    .par_iter()
                    .map(|&(q, t, _, _)| {
                        [true, false]
                            .map(|alpha| SpinStorage::points(data, alpha, t, sources(q, t)))
                    })
                    .collect::<Vec<_>>();
                for ((_, _, spins, _), [alpha, beta]) in chunk.iter().zip(points) {
                    for (a, b) in alpha.into_iter().zip(beta) {
                        let (h, d) = cost(spins, 1, [a as u128, b as u128]);
                        ram += h;
                        vram += d;
                        if !self.fits(ram, vram) {
                            break 'budget;
                        }
                        fit += 1;
                    }
                }
            }
        }
        if let Err(reason) = self.check(world, ram, vram) {
            let mut total = 0usize;
            world.all_reduce_into(&fit, &mut total, SystemOperation::sum());
            return Err((total, reason));
        }
        self.host -= ram;
        if let Some(free) = self.device.as_mut() {
            *free -= vram;
        }
        Ok(())
    }

    /// Check the first contraction buffers and then the optional persistent factor tables.
    /// A disk-backed table still has a complete copy on the GPU.
    /// # Arguments:
    /// - `self`: Bytes remaining after the generator products.
    /// - `spin`: Original frame strings.
    /// - `blocks`: Uncovered frame pairs, still marked transient.
    /// - `requested`: Input factor storage policy.
    /// - `world`: Ranks sharing the operator.
    /// # Returns:
    /// - `Option<SNOCIStorage>`: Agreed storage, or `None` if even the first contraction
    ///   buffers do not fit and the operator must use explicit matrix elements.
    pub(super) fn factor_storage<T: NOCIScalar, R: NOCIScalar>(
        &self,
        spin: &SpinFactorisation,
        blocks: &[OneBodyBlock<T>],
        requested: SNOCIStorage,
        world: &impl Communicator,
    ) -> Option<SNOCIStorage> {
        let mut tables = 0;
        let mut scratch = 0;
        let mut indices = 0;
        let mut staging = 0;
        for block in blocks {
            let OneBodyBlock::Transient(b) = block else {
                continue;
            };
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

        let host = if self.device.is_some() { 0 } else { scratch };
        let device = scratch + indices;
        self.check(world, host, device).ok()?;
        if matches!(requested, SNOCIStorage::None) {
            return Some(requested);
        }
        let stored = if matches!(requested, SNOCIStorage::RAM) {
            tables
        } else {
            0
        };
        let upload = if self.device.is_some() { staging } else { 0 };
        if self
            .check(world, host + stored + upload, device + tables)
            .is_ok()
        {
            Some(requested)
        } else {
            Some(SNOCIStorage::None)
        }
    }
}
