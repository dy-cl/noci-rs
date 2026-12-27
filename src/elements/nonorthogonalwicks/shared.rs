// elements/nonorthogonalwicks/shared.rs

// Standard library imports.
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::Arc;

// External crate imports.
#[cfg(feature = "gpu")]
use cudarc::driver::CudaSlice;
use mpi::topology::Communicator;
use ndarray::Array2;

// Crate-root imports.
use crate::AoData;
use crate::NOCIScalar;
use crate::determinant::ParentDeterminant;
use crate::elements::nonorthogonalwicks::types::{PairBranches, PairOffset};
use crate::elements::nonorthogonalwicks::{
    DiffSpinBuild, DiffSpinMeta, PairMeta, PairZeroCounts, SameSpinBuild, SameSpinMeta,
    WICKSDISKCACHEVERSION, WicksDiskMeta, WicksRma, WicksShared, WicksView,
};
use crate::elements::nonorthogonalwicks::{
    assign_offsets, create_wicks_mmap, load_wicks_mmap, write_diff_spin, write_hcol0,
    write_same_spin, write2t,
};
use crate::input::Input;
use crate::input::Spin;
use crate::mpiutils::Sharedffi;
use crate::mpiutils::broadcast;

// Parent/sibling imports.
use super::cpu::build::FockFactors;
#[cfg(feature = "gpu")]
use super::gpu::build::{DeviceFockFactors, DeviceWicksBuild, update_wicks_fock_device};
#[cfg(feature = "gpu")]
use super::gpu::view::DeviceWicks;
use super::pairing::{SpinBranch, SpinPair};
use super::types::SameSpinOffset;

/// Root-independent one-body factors indexed by each spin branch's first Fock offset.
pub(super) struct FockCache<T: NOCIScalar> {
    /// Host factors retained by the builder or populated on first use by a peer rank.
    pub(super) cpu: HashMap<usize, Vec<FockFactors<T>>>,
    /// Resident factors for the rank that evaluates Fock columns on its GPU.
    #[cfg(feature = "gpu")]
    pub(super) gpu: HashMap<usize, Vec<DeviceFockFactors<T>>>,
}

impl<T: NOCIScalar> Default for FockCache<T> {
    /// Start without factors on ranks that inherit the published slab.
    /// # Returns
    /// - `Self`: A cache populated by the first build on each backend.
    fn default() -> Self {
        Self {
            cpu: HashMap::new(),
            #[cfg(feature = "gpu")]
            gpu: HashMap::new(),
        }
    }
}

/// Data kept beyond the initial tensor construction on the node leader.
struct BuildState<T: NOCIScalar> {
    /// Only selected NOCI updates the generalised Fock operator.
    factors: Option<FockCache<T>>,
    /// Resident slab transferred to the evaluator after publishing host data.
    #[cfg(feature = "gpu")]
    resident: Option<CudaSlice<T::Device>>,
}

/// Build all Wick's intermediates and metadata for one reference pair and write the
/// intermediates into the tensor slab. Every near-zero corner of each spin sector is built once,
/// and every combination of alpha- and beta-spin corners receives its own different-spin
/// intermediates and metadata.
/// # Arguments:
/// - `slab`: Contiguous tensor storage.
/// - `layout`: Offsets and branch combinations of every ordered pair.
/// - `state`: Storage for factors reused across roots.
/// - `idx`: Flattened index `i * nref + j` of the ordered reference pair.
/// - `ao`: Contains AO integrals and other system data.
/// - `parents`: Reference determinants.
/// - `tol`: Tolerance for a number being zero.
/// # Returns
/// - `Vec<(usize, PairMeta<T>)>`: Metadata of every branch combination with its pair index.
fn build_wicks_pair_into<T: NOCIScalar>(
    slab: &mut [T],
    layout: (&[PairOffset], &[PairBranches]),
    state: &mut BuildState<T>,
    idx: usize,
    ao: &AoData,
    parents: &[ParentDeterminant<T>],
    tol: f64,
) -> Vec<(usize, PairMeta<T>)> {
    let nref = parents.len();
    let (ri, rj) = (&parents[idx / nref], &parents[idx % nref]);
    let off = layout.0;
    let branches = &layout.1[idx];

    // One Löwdin rotation supplies all corners of a spin sector.
    let build = |spin, count| {
        let pair = SpinPair::new(&ao.s, rj, ri, spin, tol);
        (0..count)
            .map(|k| SameSpinBuild::new(ao, &pair, pair.branch(k)))
            .collect::<Vec<_>>()
    };
    let aa = build(Spin::Alpha, branches.na);
    let bb = build(Spin::Beta, branches.nb);

    for (ia, build) in aa.iter().enumerate() {
        write_same_spin(slab, &off[branches.index(idx, ia, 0)].aa, build);
    }
    for (ib, build) in bb.iter().enumerate() {
        write_same_spin(slab, &off[branches.index(idx, 0, ib)].bb, build);
    }

    // Build the mixed-spin contractions of every branch combination; the evaluator reads them
    // through the paired metadata below.
    let mut meta = Vec::with_capacity(branches.na * branches.nb);
    for (ia, aa) in aa.iter().enumerate() {
        for (ib, bb) in bb.iter().enumerate() {
            let k = branches.index(idx, ia, ib);
            let ab = DiffSpinBuild::new(ao, aa, bb);
            write_diff_spin(slab, &off[k].ab, &ab);

            // The precombined one-column intermediates exist only for all-zero pairs.
            write_hcol0(slab, &off[k], aa.nmo);

            let pair = PairMeta {
                aa: SameSpinMeta {
                    tilde_s_prod: aa.tilde_s_prod,
                    phase: aa.phase,
                    m: aa.m,
                    nmo: aa.nmo,
                    nocc: ri.oa.count_ones() as usize,
                    f0h: aa.f0h,
                    f0f: [T::zero(); 2],
                    v0: aa.v0,
                },
                bb: SameSpinMeta {
                    tilde_s_prod: bb.tilde_s_prod,
                    phase: bb.phase,
                    m: bb.m,
                    nmo: bb.nmo,
                    nocc: ri.ob.count_ones() as usize,
                    f0h: bb.f0h,
                    f0f: [T::zero(); 2],
                    v0: bb.v0,
                },
                ab: DiffSpinMeta {
                    nmo: ab.vab[0][0][0].nrows(),
                    vab0: ab.vab0,
                    vba0: ab.vba0,
                },
            };
            meta.push((k, pair));
        }
    }

    // The mixed-spin build has consumed the Coulomb matrices. Only the factors
    // on either side of a generalised Fock operator are needed again.
    if let Some(cache) = &mut state.factors {
        for (ia, a) in aa.into_iter().enumerate() {
            cache
                .cpu
                .insert(off[branches.index(idx, ia, 0)].aa.ff[0][0], a.factors);
        }
        for (ib, b) in bb.into_iter().enumerate() {
            cache
                .cpu
                .insert(off[branches.index(idx, 0, ib)].bb.ff[0][0], b.factors);
        }
    }

    meta
}

/// Build the intermediates of every ordered reference pair into the tensor slab. The AO-to-MO
/// transformations and AO contractions run on the GPU when one can hold the integrals, and on the
/// host otherwise.
/// # Arguments:
/// - `slab`: Contiguous tensor storage.
/// - `layout`: Offset tables and branch locations for all ordered pairs.
/// - `state`: Destination of the resident slab and reusable factors.
/// - `ao`: Contains AO integrals and other system data.
/// - `parents`: Reference determinants.
/// - `tol`: Tolerance for a number being zero.
/// - `world`: MPI communicator object.
/// # Returns
/// - `Vec<PairMeta<T>>`: Metadata of every branch combination.
fn build_wicks_pairs<T: NOCIScalar>(
    slab: &mut [T],
    layout: (&[PairOffset], &[PairBranches]),
    state: &mut BuildState<T>,
    ao: &AoData,
    parents: &[ParentDeterminant<T>],
    tol: f64,
    world: &impl Communicator,
) -> Vec<PairMeta<T>> {
    let nref = parents.len();

    // Reserve the large work arrays first. If even a later allocation fails,
    // discard the partial device build and form every pair on the host.
    #[cfg(feature = "gpu")]
    match DeviceWicksBuild::build_wicks_pairs_device(
        ao,
        parents,
        tol,
        layout,
        slab.len(),
        world.rank(),
        state.factors.is_some(),
    ) {
        Ok((device, records, factors)) => {
            DeviceWicks::<T>::copy_columns_device(&device, layout.0, parents[0].ca.ncols(), slab);
            state.resident = Some(device);
            if let Some(cache) = &mut state.factors {
                cache.gpu = factors;
            }
            return records;
        }
        Err(e) => println!("  GPU unavailable for the Wick build ({e}). Using the host."),
    }

    let mut meta = vec![PairMeta::<T>::default(); layout.0.len()];
    for i in 0..nref {
        for j in 0..nref {
            println!(
                "Building intermediates for reference pair: {}, {} on world rank {}",
                i,
                j,
                world.rank()
            );
            let built = build_wicks_pair_into(slab, layout, state, i * nref + j, ao, parents, tol);
            for (k, pair) in built {
                meta[k] = pair;
            }
        }
    }
    meta
}

/// Determine pair-specific alpha and beta zero-overlap and near-zero counts needed to allocate only reachable rank-four intermediates.
/// # Arguments:
/// - `ao`: Contains AO integrals and overlap matrix.
/// - `refs`: Reference determinants in the flattened pair ordering.
/// - `tol`: Tolerance for whether a singular value is considered zero.
/// # Returns
/// - `Vec<PairZeroCounts>`: Pair-adaptive zero-overlap and near-zero counts ordered by `idx = i * nref + j`.
fn plan_wicks_pairs<T: NOCIScalar>(
    ao: &AoData,
    refs: &[ParentDeterminant<T>],
    tol: f64,
) -> Vec<PairZeroCounts> {
    let nref = refs.len();
    let mut plans = Vec::with_capacity(nref * nref);

    for ri in refs {
        for rj in refs {
            let (ma, na) = SpinPair::count_zero_overlap_pairs(
                &ao.s,
                rj.ca.as_ref(),
                rj.oa,
                ri.ca.as_ref(),
                ri.oa,
                tol,
            );
            let (mb, nb) = SpinPair::count_zero_overlap_pairs(
                &ao.s,
                rj.cb.as_ref(),
                rj.ob,
                ri.cb.as_ref(),
                ri.ob,
                tol,
            );
            plans.push(PairZeroCounts { ma, mb, na, nb });
        }
    }

    plans
}

/// Build the Wick's per reference-pair intermediates and store in a shared memory access region (per node).
/// This may be in RAM or on disk if requested.
/// # Arguments:
/// - `world`: MPI communicator object.
/// - `ao`: Contains AO integrals and other system data.
/// - `parents`: Selected parent orbital frames in reference order.
/// - `tol`: Tolerance for a number being zero.
/// - `input`: User input specifications.
/// # Returns:
/// - `WicksShared<T>`: Shared-memory storage and view for precomputed Wick's intermediates.
pub fn build_wicks_shared<T: NOCIScalar>(
    world: &impl Communicator,
    ao: &AoData,
    parents: &[ParentDeterminant<T>],
    tol: f64,
    input: &Input,
) -> WicksShared<T> {
    // Plan one contiguous tensor slab and immutable offsets for every parent pair.
    let nref = parents.len();
    let nmo = parents[0].ca.ncols();
    let irank = world.rank();

    let plans = plan_wicks_pairs(ao, parents, tol);
    let (offset, branches, tensor_len) = assign_offsets(&plans, nmo, ao.n);
    drop(plans);
    let nbytes = tensor_len * std::mem::size_of::<T>();

    // Report the shared storage requirement once per MPI world.
    if irank == 0 {
        println!("Number of MOs: {}", ao.n);
        println!(
            "Estimated memory required for Wick's intermediates (MiB): {}",
            nbytes as f64 / (1024.0 * 1024.0)
        );
    }

    let mut state = BuildState {
        factors: input.snoci.as_ref().map(|_| FockCache::default()),
        #[cfg(feature = "gpu")]
        resident: None,
    };
    #[cfg(feature = "gpu")]
    let mut mirrored = true;
    let mut wicks = match input.wicks.storage {
        crate::input::WicksStorage::RAM => {
            // Allocate one slab per shared-memory node; only its local leader populates it.
            let shared = Sharedffi::allocate(world, nbytes);
            let shared_rank = shared.shared_rank;

            let tensor_ptr = shared.base as *mut T;
            let mut meta = vec![PairMeta::<T>::default(); offset.len()];

            if shared_rank == 0 {
                // Build every ordered parent pair directly into its assigned slab slices.
                let tensor: &mut [T] =
                    unsafe { std::slice::from_raw_parts_mut(tensor_ptr, tensor_len) };

                meta = build_wicks_pairs(
                    tensor,
                    (&offset, &branches),
                    &mut state,
                    ao,
                    parents,
                    tol,
                    world,
                );
                // Other local ranks require a complete shared slab before the barrier.
                #[cfg(feature = "gpu")]
                if let Some(slab) = state.resident.as_ref() {
                    mirrored = shared.shared_size > 1;
                    if mirrored {
                        DeviceWicks::<T>::copy_tensors_device(slab, &offset, nmo, tensor);
                    }
                }
            }

            // Publish completed tensor data and identical pair metadata to all ranks.
            shared.barrier();
            broadcast(world, &mut meta);

            // Couple the owning shared allocation to a typed immutable Wick view.
            let rma = WicksRma::<T> {
                base_ptr: shared.base,
                _nbytes: nbytes,
                _shared: shared,
                _marker: std::marker::PhantomData,
            };
            let slab = NonNull::new(tensor_ptr).expect("Should not be null.");
            let view = WicksView {
                fock: Default::default(),
                #[cfg(feature = "gpu")]
                device: None,
                slab,
                slab_len: tensor_len,
                nref,
                off: offset,
                meta,
                branches,
            };

            WicksShared::from_shared(rma, view)
        }

        crate::input::WicksStorage::Disk => {
            // Resolve stable slab and metadata paths for the file-backed cache.
            let cache_dir = PathBuf::from(
                input
                    .wicks
                    .cachedir
                    .clone()
                    .unwrap_or_else(|| ".".to_string()),
            );
            fs::create_dir_all(&cache_dir).unwrap();

            let slab_path = cache_dir.join("wicks.bin");
            let meta_path = cache_dir.join("wicks.meta");

            // Use a minimal shared allocation solely to elect and synchronize a node leader.
            let shared = Sharedffi::allocate(world, 1);
            let shared_rank = shared.shared_rank;

            if shared_rank == 0 {
                // Materialise all ordered parent pairs in the writable memory map.
                println!(
                    "Building Wick's intermediates and writing disk cache on world rank {}: {:?}",
                    world.rank(),
                    cache_dir
                );

                let mut wicks = create_wicks_mmap::<T>(
                    &slab_path,
                    nref,
                    offset.clone(),
                    branches.clone(),
                    tensor_len,
                )
                .unwrap();

                // Build every ordered parent pair directly into the memory map.
                let meta = build_wicks_pairs(
                    wicks.slab_mut(),
                    (&offset, &branches),
                    &mut state,
                    ao,
                    parents,
                    tol,
                    world,
                );
                #[cfg(feature = "gpu")]
                if let Some(slab) = state.resident.as_ref() {
                    DeviceWicks::<T>::copy_tensors_device(slab, &offset, nmo, wicks.slab_mut());
                }
                wicks.view_mut().meta = meta;

                // Flush numerical data before publishing the matching serialized layout metadata.
                wicks.flush_mmap().unwrap();

                let view = wicks.view();
                let disk_meta = WicksDiskMeta::<T> {
                    version: WICKSDISKCACHEVERSION,
                    nref: view.nref,
                    slab_len: view.slab_len,
                    off: view.off.clone(),
                    meta: view.meta.clone(),
                    branches: view.branches.clone(),
                };
                std::fs::write(&meta_path, bincode::serialize(&disk_meta).unwrap()).unwrap();
            }

            // Open read-only views only after the node leader has completed both cache files.
            shared.barrier();
            load_wicks_mmap::<T>(&slab_path, &meta_path).unwrap()
        }
    };

    // Attach the builder's slab directly. Only a host build or another shared-memory
    // rank needs a complete upload. Later updates change the Fock columns in place.
    wicks.factors = state.factors.unwrap_or_default();
    #[cfg(feature = "gpu")]
    wicks.attach_device(state.resident, mirrored);

    wicks
}

/// Update the Wick's intermediates required for fast Fock matrix element evaluation, as these
/// intermediates change per iteration of SNOCI.
/// # Arguments:
/// - `fa`: Fock matrix spin alpha.
/// - `fb`: Fock matrix spin beta.
/// - `parents`: Selected parent orbital frames in reference order.
/// - `s`: AO overlap matrix used to update paired orbitals.
/// - `tol`: Numerical tolerance for the Wick contractions.
/// - `wicks`: Shared memory Wick's intermediates storage.
/// # Returns:
/// - `()`: Updates the stored Fock-related Wick's intermediates in `wicks` in place.
pub(crate) fn update_wicks_fock<T: NOCIScalar>(
    fa: &Array2<T>,
    fb: &Array2<T>,
    parents: &[ParentDeterminant<T>],
    s: &Array2<f64>,
    tol: f64,
    wicks: &mut WicksShared<T>,
) {
    #[cfg(feature = "gpu")]
    if wicks.device().is_some() {
        match update_wicks_fock_device(fa, fb, parents, s, tol, wicks) {
            Ok(true) => return,
            Ok(false) => (),
            Err(e) => println!("  GPU unavailable for the Wick Fock build ({e}). Using the host."),
        }
    }

    // Use the same branch ordering and cache keys as the device update.
    let overlap = crate::maths::real2_as::<T>(s);
    let result: Result<(), std::convert::Infallible> = update_fock_branches(
        &mut wicks.view,
        &mut wicks.factors.cpu,
        parents,
        s,
        tol,
        |pair, branch| Ok(FockFactors::build_cx_xc(&overlap, pair, branch)),
        |alpha, u, off, columns| {
            let op = if alpha { fa } else { fb };
            let f0 = FockFactors::construct_f_scalar(u, op, |i, j, block| {
                write2t(columns, off.ff[i][j] - off.ff[0][0], &block);
            });
            Ok(f0)
        },
    );
    let Ok(()) = result;

    #[cfg(feature = "gpu")]
    wicks.update_device();
}

/// Update each distinct spin branch once, then publish its scalar in every combination.
/// # Arguments:
/// - `view`: Rank-local metadata and root-specific columns.
/// - `cache`: Static factors keyed by the first Fock column of a branch.
/// - `parents`: Reference frames in pair order.
/// - `s`, `tol`: AO overlap and zero tolerance for a rank that inherited the tensor slab.
/// - `build`: Construct missing factors on the current backend.
/// - `contract`: Apply one spin operator and return its scalar terms.
/// # Returns
/// - `()`: Updated columns and scalar metadata for this rank.
/// # Errors
/// - Propagates backend errors so a complete host update can replace a partial device update.
pub(super) fn update_fock_branches<T: NOCIScalar, U, E>(
    view: &mut WicksView<T>,
    cache: &mut HashMap<usize, Vec<U>>,
    parents: &[ParentDeterminant<T>],
    s: &Array2<f64>,
    tol: f64,
    mut build: impl FnMut(&SpinPair<T>, &SpinBranch<T>) -> Result<Vec<U>, E>,
    mut contract: impl FnMut(bool, &[U], &SameSpinOffset, &mut [T]) -> Result<[T; 2], E>,
) -> Result<(), E> {
    // A shared-memory peer may evaluate a different root. Never overwrite the
    // published slab or columns retained by a cloned view.
    let columns = Arc::make_mut(&mut view.fock);
    let len = 4 * parents[0].ca.ncols().pow(2);

    for (idx, branches) in view.branches.iter().enumerate() {
        for (alpha, count, other) in [
            (true, branches.na, branches.nb),
            (false, branches.nb, branches.na),
        ] {
            let mut pair = None;
            for i in 0..count {
                let index = |j| {
                    if alpha {
                        branches.index(idx, i, j)
                    } else {
                        branches.index(idx, j, i)
                    }
                };
                let offset = &view.off[index(0)];
                let off = if alpha { &offset.aa } else { &offset.bb };
                let at = off.ff[0][0];

                // A peer or a fallback backend builds its cache lazily. All corners
                // of this spin share a single pairing even on that first update.
                let u = match cache.entry(at) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let pair = pair.get_or_insert_with(|| {
                            let spin = if alpha { Spin::Alpha } else { Spin::Beta };
                            SpinPair::new(
                                s,
                                &parents[idx % view.nref],
                                &parents[idx / view.nref],
                                spin,
                                tol,
                            )
                        });
                        e.insert(build(pair, &pair.branch(i))?)
                    }
                };

                let target = columns.entry(at).or_insert_with(|| vec![T::zero(); len]);
                let f0 = contract(alpha, u, off, target)?;

                // Different opposite-spin corners share the same Fock contraction.
                for j in 0..other {
                    let meta = &mut view.meta[index(j)];
                    let spin = if alpha { &mut meta.aa } else { &mut meta.bb };
                    spin.f0f = f0;
                }
            }
        }
    }
    Ok(())
}
