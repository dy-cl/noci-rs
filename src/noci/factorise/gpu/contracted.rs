// noci/factorise/gpu/contracted.rs
//! Device counterparts of `ContractedPair`, `ContractionPoint` and `StringAmplitudes`.
//! A source supplies three amplitude classes once per plane. Different target rows
//! share each launch and strided matrix product. Each row still receives its sources
//! in the order of `ContractedPair::apply_pair` on the host.
//!
//! Fixed spin matrices and reference values use offsets in one slab as in `DeviceWicks`.
//! The occupied contractions reuse the virtual workspace within each target batch.

// Standard library imports.
use std::ops::Range;
use std::sync::Arc;

// External crate imports.
use cudarc::driver::sys::CUresult;
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, DeviceRepr, DriverError, LaunchConfig,
    PushKernelArg,
};
use ndarray::s;

// Crate-root imports.
use crate::NOCIScalar;
use crate::gpu::{Blas, Device, Fatbins, WARP, fatbins, threads};
use crate::hash::FastMap;

// Parent/sibling imports.
use super::super::{ParentSpinSpace, SpinFactorisation, StringSlot};
use super::{ContractedPair, ContractionPoint, OCCBLOCK};

/// Kernels compiled for each chemistry and Krylov scalar pairing.
const KERNELS: Fatbins = fatbins!("noci/factorise/gpu/contracted");

/// Limit concurrent pairs independently of the number of retained determinants.
const BATCH: usize = 256;

/// Maximum batch workspace in bytes. A wider single pair is budgeted in full.
const WORKSPACE: usize = 512 * 1024 * 1024;

/// Maximum host staging space for one transfer of a large device array.
pub(in crate::noci::factorise) const STAGING: usize = 8 * 1024 * 1024;

/// One index into a parent-local string layout, matching `contracted.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DeviceStringSlot {
    /// Excitation rank measured from the parent.
    rank: u64,
    /// Occupied labels removed by the substitutions.
    holes: [u64; 2],
    /// Virtual labels inserted by the substitutions.
    particles: [u64; 2],
    /// Fermionic sign of the ordered substitutions.
    phase: f64,
    /// Row of a single excitation in the packed singles list.
    row: u64,
}

/// Offsets of one parent in the shared determinant and spin-string arrays.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DeviceContractionLayout {
    /// First determinant record in the shared entry array.
    entries: u64,
    /// Number of determinants in this parent frame.
    size: u64,
    /// First string descriptor for each spin.
    slots: [u64; 2],
    /// Number of distinct strings of each spin.
    strings: [u64; 2],
    /// First single-excitation string index of each spin.
    singles: [u64; 2],
    /// Number of single-excitation rows of each spin.
    rows: [u64; 2],
    /// Beta singles participating in mixed-spin doubles.
    columns: u64,
}

/// Device counterpart of one `ContractedPair`, with offsets into the operator slab.
#[repr(C)]
#[derive(Clone, Copy)]
struct DeviceContractedPair {
    /// String and determinant offsets of the target frame.
    target: DeviceContractionLayout,
    /// First orbital interpolation point of each spin in the scalar slab.
    points: [u64; 2],
    /// Offset of the reference overlap and Fock factors of both spins.
    reference: u64,
}

/// Spin dimensions of an application. Singles are stored as `[i, n, a]`.
/// An applied vector holds singles, references, then the requested target doubles.
#[repr(C)]
#[derive(Clone, Copy)]
struct DeviceContractionSpin {
    /// Number of occupied orbitals.
    o: u64,
    /// Number of virtual orbitals.
    v: u64,
    /// Amplitude vectors contracted together at this point.
    nb: u64,
    /// Requested target string slots in the applied vector.
    ns: u64,
    /// Spin index, zero for alpha and one for beta.
    spin: u64,
}

// Plain eight-byte fields in the same order on the host and the device.
unsafe impl DeviceRepr for DeviceStringSlot {}
unsafe impl DeviceRepr for DeviceContractionLayout {}
unsafe impl DeviceRepr for DeviceContractedPair {}
unsafe impl DeviceRepr for DeviceContractionSpin {}

/// A single source and non-overlapping targets with the same interpolation orders.
struct DeviceContractionBatch {
    /// Determinants shared by every product in the batch.
    source: DeviceContractionLayout,
    /// Range of target records in the shared pair array.
    pairs: Range<usize>,
    /// Orbital and amplitude dimensions for alpha and beta.
    spins: [DeviceContractionSpin; 2],
    /// Interpolation node count of each spin.
    points: [usize; 2],
    /// Largest target single-excitation count of each spin.
    rows: [usize; 2],
    /// Number of disjoint target frames in the batch.
    targets: usize,
}

/// Device storage shared by the batches of one operator.
pub(in crate::noci::factorise) struct DeviceContractedPairs<T: NOCIScalar> {
    /// Triples of determinant index and alpha and beta string indices.
    entries: CudaSlice<[u64; 3]>,
    /// Canonical excitation descriptors for the parent frames.
    slots: CudaSlice<DeviceStringSlot>,
    /// Indices of the single-excitation strings in row order.
    singles: CudaSlice<u64>,
    /// Target records in batch order.
    pairs: CudaSlice<DeviceContractedPair>,
    /// Packed interpolation points and reference factors.
    slab: CudaSlice<T::Device>,
    /// Groups of target frames sharing one source and interpolation order.
    batches: Vec<DeviceContractionBatch>,
    /// Maximum workspace dimensions across all batches.
    size: ContractionSize,
    /// Maximum number of simultaneous targets allowed by the memory plan.
    capacity: usize,
}

/// Host staging buffer for a bounded sequence of transfers.
struct DeviceSlab<'a, S: DeviceRepr> {
    /// Stream shared with the consuming kernels.
    stream: &'a Arc<CudaStream>,
    /// Contiguous device storage, including a sentinel for an empty slab.
    buffer: CudaSlice<S>,
    /// Expected number of entries, excluding any sentinel.
    len: usize,
    /// Number of entries already copied to the device.
    next: usize,
    /// Host entries awaiting the next transfer.
    staging: Vec<S>,
}

/// Maximum dimensions of a contraction batch. The planner uses the same lengths
/// as the allocator, including the zero sentinels for absent excitation classes.
#[derive(Default, Clone, Copy)]
pub(in crate::noci::factorise) struct ContractionSize {
    /// Scalars in the largest packed spin interpolation point.
    point: usize,
    /// Largest packed occupied-pair count times the squared virtual dimension.
    doubles: usize,
    /// Largest singles dimension `n_o n_v`.
    ov: usize,
    /// Largest number of distinct strings of one spin.
    strings: usize,
    /// Largest number of single-excitation rows of one spin.
    rows: usize,
}

/// All intermediates of one spin point. Only the current interpolation node
/// needs storage even for a singular occupied overlap.
struct DeviceContractionPoint<S> {
    /// Packed orbital transformation, Fock blocks and scalar factors.
    data: CudaSlice<S>,
    /// Occupied-transformed doubles in packed hole-pair order.
    c2_prime: CudaSlice<S>,
    /// Occupied Fock contribution to the transformed doubles.
    m2: CudaSlice<S>,
    /// Intermediate of a two-sided occupied or virtual transformation.
    half: CudaSlice<S>,
    /// Doubles after both orbital transformations.
    bar_c2: CudaSlice<S>,
    /// Occupied Fock term transformed on its virtual indices.
    qm: CudaSlice<S>,
    /// Virtual Fock contribution to the doubles.
    vv2: CudaSlice<S>,
    /// Partial contractions lowering the double excitations to singles.
    zy: CudaSlice<S>,
    /// Singles after the first orbital transformation.
    c1_prime: CudaSlice<S>,
    /// Singles in the transformed frame.
    bar_c1: CudaSlice<S>,
    /// Reference amplitude in the transformed frame.
    bar_c0: CudaSlice<S>,
    /// Reference component of the transformed one-body action.
    bar_sigma0: CudaSlice<S>,
    /// Singles component of the transformed one-body action.
    bar_sigma1: CudaSlice<S>,
    /// Virtual-virtual matrix workspace.
    vv: CudaSlice<S>,
    /// Occupied-occupied matrix workspace.
    oo: CudaSlice<S>,
}

/// Work buffers of `ContractedPair::apply_pair` in the chemistry scalar.
pub(in crate::noci::factorise) struct DeviceContractedScratch<T: NOCIScalar> {
    /// Workspace reused at each interpolation node.
    point: DeviceContractionPoint<T::Device>,
    /// Source amplitudes gathered once per Krylov scalar plane.
    source: DeviceStringAmplitudes<T::Device>,
    /// One-spin actions on the reference row and column.
    primary: [CudaSlice<T::Device>; 2],
    /// Actions on the two spin factors of the mixed doubles.
    columns: [CudaSlice<T::Device>; 2],
    /// Overlap and Fock weights for each ordering of the spin factors.
    weights: [CudaSlice<T::Device>; 4],
    /// Products after applying the opposite-spin weights.
    weighted: [CudaSlice<T::Device>; 4],
    /// Single-excitation rows of the transformed factors.
    rows: [CudaSlice<T::Device>; 4],
    /// Contributions to mixed-spin target doubles.
    mixed: [CudaSlice<T::Device>; 2],
}

/// The three source classes. Both spins of the mixed class share a column index.
struct DeviceStringAmplitudes<S> {
    /// Reference and alpha-only source amplitudes.
    column: CudaSlice<S>,
    /// Beta-only source amplitudes.
    row: CudaSlice<S>,
    /// Alpha singles of mixed doubles indexed by beta single.
    ca: CudaSlice<S>,
    /// Signed beta singles of the same mixed columns.
    cb: CudaSlice<S>,
}

/// Kernels and strided matrix products of one scalar pairing.
pub(in crate::noci::factorise) struct DeviceContractedKernels {
    /// cuBLAS handle for products on the application stream.
    blas: Blas,
    /// Gather the three classes of source amplitudes.
    gather: CudaFunction,
    /// Pack the current interpolation point of each target.
    prepare: CudaFunction,
    /// Expand occupied doubles using antisymmetry.
    expand: CudaFunction,
    /// Pack the transformed doubles and occupied Fock terms.
    pack: CudaFunction,
    /// Contract transformed doubles into single-excitation contributions.
    traced: CudaFunction,
    /// Lower the reference and take the singles trace.
    lowered: CudaFunction,
    /// Apply the one-body operator to the transformed amplitudes.
    raise: CudaFunction,
    /// Begin the two-sided virtual transformation.
    virtuals: CudaFunction,
    /// Form requested double-excitation components.
    doubles: CudaFunction,
    /// Apply the interpolation and opposite-spin weights.
    weighted: CudaFunction,
    /// Gather the requested single-excitation rows.
    singles: CudaFunction,
    /// Accumulate the contributions in determinant order.
    targets: CudaFunction,
}

impl DeviceContractedKernels {
    /// Bind the kernels and cuBLAS to the stream of the one-body operator.
    /// # Arguments:
    /// - `device`: This rank's CUDA device.
    /// # Returns:
    /// - Kernels for chemistry scalar `T` and vector scalar `R`.
    /// # Errors:
    /// - A required CUDA module or kernel cannot be loaded.
    pub(in crate::noci::factorise) fn new<T: NOCIScalar, R: NOCIScalar>(
        device: &Device
    ) -> Result<Self, DriverError> {
        let module = device.load(KERNELS.select::<T, R>())?;
        Ok(Self {
            blas: Blas::new(&device.stream),
            gather: module.load_function("gather_string_amplitudes")?,
            prepare: module.load_function("prepare_contraction_point")?,
            expand: module.load_function("expand_occupied_doubles")?,
            pack: module.load_function("pack_occupied_doubles")?,
            traced: module.load_function("traced")?,
            lowered: module.load_function("contracted")?,
            raise: module.load_function("raise_amplitudes")?,
            virtuals: module.load_function("contraction_virtual")?,
            doubles: module.load_function("raise_doubles")?,
            weighted: module.load_function("weighted")?,
            singles: module.load_function("read_single_rows")?,
            targets: module.load_function("apply_contracted_targets")?,
        })
    }
}

impl ContractionSize {
    /// Include one spin in the workspace bound.
    /// # Arguments:
    /// - `o`, `v`: Occupied and virtual counts.
    /// - `slots`: Target or source strings of this spin.
    /// # Returns:
    /// - `()`: Updates the maximum workspace dimensions for this batch.
    pub(in crate::noci::factorise) fn include(
        &mut self,
        o: usize,
        v: usize,
        slots: &[StringSlot],
    ) {
        let holes = o * o.saturating_sub(1) / 2;
        self.point = self.point.max(2 * (o + v).pow(2) + o * v + 2);
        self.ov = self.ov.max(o * v);
        self.doubles = self.doubles.max(holes * v * v);
        self.strings = self.strings.max(slots.len());
        self.rows = self.rows.max(slots.iter().filter(|s| s.rank == 1).count());
    }

    /// Number of simultaneous target rows and a conservative byte bound for the
    /// scratch arrays. Use the same bound for subsets when trimming partial coverage.
    /// # Arguments:
    /// - `targets`: Maximum number of distinct targets for one source.
    /// # Returns:
    /// - Batch size and reserved bytes. An empty plan needs neither.
    pub(in crate::noci::factorise) fn capacity<T: NOCIScalar>(
        &self,
        targets: usize,
    ) -> (usize, u128) {
        if self.point == 0 || targets == 0 {
            return (0, 0);
        }
        let rows = self.rows.max(1);
        let ov = self.ov;
        let column = (1 + ov) * rows;
        let double = self.doubles.max(1);
        let source = 2 * (1 + ov + double + column);
        let spin = self.point + 6 * double + 2 * ov + 5 * ov * rows + 2 * rows;
        let apply = 12 * (1 + ov + self.strings) + 4 * column + 4 * (1 + ov) + 6 * rows * rows;
        let bytes = (spin + apply) * size_of::<T>();
        let max = BATCH.min(targets);
        let batch = (WORKSPACE / bytes).clamp(1, max);
        let reserve = (bytes * max).min(WORKSPACE.max(bytes));
        (batch, (reserve + source * size_of::<T>()) as u128)
    }

    /// Allocate the source, current interpolation node and accumulated products once.
    /// # Arguments:
    /// - `stream`: Stream of the one-body operator.
    /// - `batch`: Maximum number of independent targets.
    /// # Returns:
    /// - Reusable scratch in the chemistry scalar.
    /// # Errors:
    /// - Workspace for the contraction cannot be allocated.
    fn scratch_device<T: NOCIScalar>(
        &self,
        stream: &Arc<CudaStream>,
        batch: usize,
    ) -> Result<DeviceContractedScratch<T>, DriverError> {
        let rows = self.rows.max(1);
        let ov = self.ov;
        let double = self.doubles.max(1);
        let alloc = |n: usize| stream.alloc_zeros::<T::Device>(n);
        let work = |n: usize| alloc(batch * n);
        let two = |n| -> Result<_, DriverError> { Ok([work(n)?, work(n)?]) };
        let four = |n| -> Result<_, DriverError> { Ok([work(n)?, work(n)?, work(n)?, work(n)?]) };
        let applied = 2 * (1 + ov + self.strings);
        Ok(DeviceContractedScratch {
            source: DeviceStringAmplitudes {
                column: alloc(1 + ov + double)?,
                row: alloc(1 + ov + double)?,
                ca: alloc((1 + ov) * rows)?,
                cb: alloc((1 + ov) * rows)?,
            },
            primary: two(applied)?,
            columns: two(2 * (ov + 1) * rows)?,
            weights: four(ov + 1)?,
            weighted: four(applied)?,
            rows: four(rows * rows)?,
            mixed: two(rows * rows)?,
            point: DeviceContractionPoint {
                data: work(self.point)?,
                c2_prime: work(double)?,
                m2: work(double)?,
                half: work(double)?,
                bar_c2: work(double)?,
                qm: work(double)?,
                vv2: work(double)?,
                zy: work(2 * ov)?,
                c1_prime: work(ov * rows)?,
                bar_c1: work(ov * rows)?,
                bar_c0: work(rows)?,
                bar_sigma0: work(rows)?,
                bar_sigma1: work(ov * rows)?,
                vv: work(ov * rows)?,
                oo: work(ov * rows)?,
            },
        })
    }
}

impl<'a, S: DeviceRepr> DeviceSlab<'a, S> {
    /// Allocate once, staging at most `STAGING` bytes of host storage.
    /// # Arguments:
    /// - `stream`: Stream for all transfers into this slab.
    /// - `n`: Total number of entries.
    /// # Returns:
    /// - `Self`: An empty staging buffer and its device allocation.
    /// # Errors:
    /// Returns the driver error if the allocation fails.
    fn new(
        stream: &'a Arc<CudaStream>,
        n: usize,
    ) -> Result<Self, DriverError> {
        // SAFETY: Only entries copied by `flush` are read. Empty slabs have no readers.
        let buffer = unsafe { stream.alloc(n.max(1)) }?;
        Ok(Self {
            stream,
            buffer,
            len: n,
            next: 0,
            staging: Vec::with_capacity(n.clamp(1, STAGING / size_of::<S>())),
        })
    }

    /// Copy the current contiguous band to its final device offset.
    /// # Arguments:
    /// - `self`: Slab holding the pending entries.
    /// # Returns:
    /// - `()`: The staging buffer is ready for reuse.
    /// # Errors:
    /// Returns a driver error if the band exceeds the allocation or the copy fails.
    fn flush(&mut self) -> Result<(), DriverError> {
        if !self.staging.is_empty() {
            let end = self.next + self.staging.len();
            if end > self.len {
                return Err(DriverError(CUresult::CUDA_ERROR_INVALID_VALUE));
            }

            self.stream
                .memcpy_htod(&self.staging, &mut self.buffer.slice_mut(self.next..end))?;
            self.next = end;
            self.staging.clear();
        }
        Ok(())
    }

    /// Append host records, returning their first index in the device slab.
    /// # Arguments:
    /// - `self`: Destination slab.
    /// - `items`: Entries in device order.
    /// # Returns:
    /// - `u64`: Offset of the first appended entry.
    /// # Errors:
    /// Propagates any error when flushing a full staging buffer.
    fn push(
        &mut self,
        items: impl IntoIterator<Item = S>,
    ) -> Result<u64, DriverError> {
        let start = (self.next + self.staging.len()) as u64;
        for value in items {
            if self.staging.len() == self.staging.capacity() {
                self.flush()?;
            }
            self.staging.push(value);
        }
        Ok(start)
    }

    /// Complete the last transfer before making the buffer available.
    /// # Arguments:
    /// - `self`: Slab containing all entries.
    /// # Returns:
    /// - `CudaSlice<S>`: Completed device allocation.
    /// # Errors:
    /// Returns a driver error if the last transfer fails or the slab is incomplete.
    fn finish(mut self) -> Result<CudaSlice<S>, DriverError> {
        self.flush()?;
        if self.next != self.len {
            return Err(DriverError(CUresult::CUDA_ERROR_INVALID_VALUE));
        }
        Ok(self.buffer)
    }
}

impl DeviceContractionLayout {
    /// Append one layout for use by every pair in either direction. The active
    /// beta singles precede the inactive ones, in the same order as the host's
    /// mixed columns. The inverse row map also serves the target contraction.
    /// # Arguments:
    /// - `parent`: Spin strings and original determinant indices.
    /// - `entries`, `slots`, `singles`: Shared arrays on this rank.
    /// # Returns:
    /// - Offsets of the parent within those arrays.
    fn new(
        parent: &ParentSpinSpace,
        entries: &mut DeviceSlab<[u64; 3]>,
        slots: &mut DeviceSlab<DeviceStringSlot>,
        singles: &mut DeviceSlab<u64>,
    ) -> Result<Self, DriverError> {
        let mut active = vec![false; parent.bslots.len()];
        for e in &parent.entries {
            if parent.aslots[e.a].rank == 1 && parent.bslots[e.b].rank == 1 {
                active[e.b] = true;
            }
        }
        let mut layout = Self {
            entries: entries.push(
                parent
                    .entries
                    .iter()
                    .map(|e| [e.det as u64, e.a as u64, e.b as u64]),
            )?,
            size: parent.entries.len() as u64,
            columns: active.iter().filter(|&&v| v).count() as u64,
            ..Self::default()
        };
        for (k, strings) in [&parent.aslots, &parent.bslots].into_iter().enumerate() {
            let mut ids = (0..strings.len())
                .filter(|&i| strings[i].rank == 1)
                .collect::<Vec<_>>();
            if k == 1 {
                ids.sort_by_key(|&i| !active[i]);
            }
            let mut rows = vec![0; strings.len()];
            for (row, &i) in ids.iter().enumerate() {
                rows[i] = row as u64;
            }
            layout.strings[k] = strings.len() as u64;
            layout.rows[k] = ids.len() as u64;
            layout.singles[k] = singles.push(ids.into_iter().map(|i| i as u64))?;
            layout.slots[k] =
                slots.push(strings.iter().zip(rows).map(|(s, row)| DeviceStringSlot {
                    rank: s.rank as u64,
                    holes: s.holes.map(|i| i as u64),
                    particles: s.particles.map(|i| i as u64),
                    phase: s.phase,
                    row,
                }))?;
        }
        Ok(layout)
    }
}

impl<T: NOCIScalar> ContractionPoint<T> {
    /// Length of `G, \alpha, \beta, Q, \bar f, \bar f_{ov}Q` and two scalars.
    /// # Arguments:
    /// - `self`: One orbital interpolation point.
    /// # Returns:
    /// - `usize`: Number of device scalars in the packed point.
    fn len_device(&self) -> usize {
        let (o, v) = self.alpha.dim();
        2 * (o + v).pow(2) + o * v + 2
    }

    /// Pack one interpolation point in the order of `DeviceContractionPoint`.
    /// # Arguments:
    /// - `slab`: Operator storage, shared across all uses of this point.
    /// # Returns:
    /// - The result of staging the point on the GPU.
    /// # Errors:
    /// - The device slab cannot accept all entries of this point.
    fn upload_device(
        &self,
        slab: &mut DeviceSlab<T::Device>,
    ) -> Result<(), DriverError> {
        let o = self.g.nrows();
        let f = self.bar_f.as_ref().expect("one-body contraction point");
        let oo = f.slice(s![..o, ..o]);
        let ov = f.slice(s![..o, o..]);
        let ovq = ov.dot(&self.q);
        for block in [
            self.g.view(),
            self.alpha.view(),
            self.beta.view(),
            self.q.view(),
            oo,
            ov,
            f.slice(s![o.., ..o]),
            f.slice(s![o.., o..]),
            ovq.view(),
        ] {
            slab.push(block.iter().map(|&x| x.to_device()))?;
        }
        slab.push([self.scale.to_device(), oo.diag().sum().to_device()])?;
        Ok(())
    }
}

impl<T: NOCIScalar> DeviceContractedPairs<T> {
    /// Pack an ordered list of sources. A source's independent targets are
    /// batched by interpolation counts. The original ungrouped parent pairs
    /// pass one pair per source list so they preserve their block positions.
    /// # Arguments:
    /// - `stream`: Stream for transfers and subsequent applications.
    /// - `spin`: Ordered determinant and string layouts.
    /// - `groups`: Nonempty lists of pairs sharing their ket.
    /// # Returns:
    /// - All pairs in device storage with bounded host staging.
    /// # Errors:
    /// - The source groups are inconsistent or the pair upload fails.
    pub(in crate::noci::factorise) fn new(
        stream: &Arc<CudaStream>,
        spin: &SpinFactorisation,
        groups: Vec<Vec<&ContractedPair<T>>>,
    ) -> Result<Self, DriverError> {
        let mut size = ContractionSize::default();
        let mut used = vec![false; spin.nparents()];
        let mut offsets = FastMap::default();
        let mut points = Vec::new();
        let mut length = 0;
        let mut references = 0;
        let count = groups.iter().map(Vec::len).sum::<usize>();
        for pair in groups.iter().flatten() {
            let (t, s) = (pair.target_parent, pair.source_parent);
            for id in [t, s] {
                if used[id] {
                    continue;
                }
                used[id] = true;
                let parent = &spin.parents[id];
                for (p, slots) in [(&pair.alpha, &parent.aslots), (&pair.beta, &parent.bslots)] {
                    let (o, v) = p[0].alpha.dim();
                    size.include(o, v, slots);
                }
            }
            // The host Arc already encodes ordered spin occupations and the Fock operator.
            for p in [&pair.alpha, &pair.beta] {
                offsets.entry(p.as_ptr()).or_insert_with(|| {
                    let offset = length;
                    length += p.len() * p[0].len_device();
                    points.push(p.as_ref());
                    offset as u64
                });
            }
            references += 2 * (pair.reference_alpha.0.len() + pair.reference_beta.0.len());
        }
        let max_targets = groups.iter().map(Vec::len).max().unwrap_or_default();
        let (capacity, _) = size.capacity::<T>(max_targets);
        let mut slab = DeviceSlab::new(stream, length + references)?;
        for p in points.into_iter().flatten() {
            p.upload_device(&mut slab)?;
        }
        let mut layouts = vec![DeviceContractionLayout::default(); spin.nparents()];
        let mut ne = 0;
        let mut ns = 0;
        let mut nr = 0;
        for (_, p) in spin.parents.iter().enumerate().filter(|(i, _)| used[*i]) {
            ne += p.entries.len();
            ns += p.aslots.len() + p.bslots.len();
            nr += p
                .aslots
                .iter()
                .chain(&p.bslots)
                .filter(|s| s.rank == 1)
                .count();
        }
        let mut entries = DeviceSlab::new(stream, ne)?;
        let mut slots = DeviceSlab::new(stream, ns)?;
        let mut singles = DeviceSlab::new(stream, nr)?;
        for (id, p) in spin.parents.iter().enumerate().filter(|(i, _)| used[*i]) {
            layouts[id] = DeviceContractionLayout::new(p, &mut entries, &mut slots, &mut singles)?;
        }

        let mut records = DeviceSlab::new(stream, count)?;
        let mut batches = Vec::new();
        let mut start = 0;
        for mut source in groups {
            // All targets in a batch use the same source layout.
            let Some(first) = source.first() else {
                continue;
            };
            let id = first.source_parent;
            if source.iter().any(|pair| pair.source_parent != id) {
                return Err(DriverError(CUresult::CUDA_ERROR_INVALID_VALUE));
            }

            let layout = layouts[id];
            source.sort_unstable_by_key(|p| {
                let [a, b] = layouts[p.target_parent].rows;
                (p.point_counts(), a * b)
            });
            for same in source.chunk_by(|a, b| a.point_counts() == b.point_counts()) {
                for chunk in same.chunks(capacity) {
                    let mut targets = 0;
                    let mut strings = [0; 2];
                    let mut rows = [0; 2];
                    for pair in chunk {
                        let target = layouts[pair.target_parent];
                        let reference = slab.push(
                            [&pair.reference_alpha, &pair.reference_beta]
                                .into_iter()
                                .flat_map(|(f, s)| {
                                    f.iter()
                                        .zip(s)
                                        .flat_map(|(&f, &s)| [f.to_device(), s.to_device()])
                                }),
                        )?;
                        records.push([DeviceContractedPair {
                            target,
                            reference,
                            points: [offsets[&pair.alpha.as_ptr()], offsets[&pair.beta.as_ptr()]],
                        }])?;
                        targets = targets.max(target.size as usize);
                        for k in 0..2 {
                            strings[k] = strings[k].max(target.strings[k]);
                            rows[k] = rows[k].max(target.rows[k] as usize);
                        }
                    }
                    let pair = chunk[0];
                    let points = [pair.alpha.len(), pair.beta.len()];
                    let spins = [0, 1].map(|k| {
                        let (o, v) = if k == 0 {
                            pair.alpha[0].alpha.dim()
                        } else {
                            pair.beta[0].alpha.dim()
                        };
                        DeviceContractionSpin {
                            o: o as u64,
                            v: v as u64,
                            nb: 1,
                            ns: strings[k],
                            spin: k as u64,
                        }
                    });
                    batches.push(DeviceContractionBatch {
                        source: layout,
                        pairs: start..start + chunk.len(),
                        spins,
                        points,
                        rows,
                        targets,
                    });
                    start += chunk.len();
                }
            }
        }
        Ok(Self {
            entries: entries.finish()?,
            slots: slots.finish()?,
            singles: singles.finish()?,
            pairs: records.finish()?,
            slab: slab.finish()?,
            batches,
            size,
            capacity,
        })
    }

    /// Allocate scratch for the largest batch in this operator.
    /// # Arguments:
    /// - `self`: Pair contractions on this rank.
    /// - `stream`: Stream that will use the intermediates.
    /// # Returns:
    /// - `DeviceContractedScratch<T>`: Workspace shared by successive batches.
    /// # Errors:
    /// - Workspace for the contraction cannot be allocated.
    pub(in crate::noci::factorise) fn scratch_device(
        &self,
        stream: &Arc<CudaStream>,
    ) -> Result<DeviceContractedScratch<T>, DriverError> {
        self.size.scratch_device(stream, self.capacity)
    }

    /// Apply the same three classes as `ContractedPair::apply_pair`. Different
    /// targets of a source are independent. Keep the host order between sources.
    /// # Arguments:
    /// - `kernels`, `stream`: Operations for this chemistry and Krylov scalar pairing.
    /// - `vectors`, `lambda`: Accumulate `(F + lambda S) x` into the output.
    /// - `scratch`: Reusable workspace for this operator.
    /// - `block`: One ordinary parent block or all the generator pairs on this rank.
    /// # Returns:
    /// - The result of enqueueing the application on the operator stream.
    /// # Errors:
    /// - A device operation fails during the contraction.
    pub(in crate::noci::factorise) fn apply_device<R: NOCIScalar>(
        &self,
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        vectors: (&CudaSlice<R::Device>, &mut CudaSlice<R::Device>),
        lambda: R,
        scratch: &mut DeviceContractedScratch<T>,
        block: Option<usize>,
    ) -> Result<(), DriverError> {
        let (x, y) = vectors;
        let batches = match block {
            Some(i) => std::slice::from_ref(&self.batches[i]),
            None => &self.batches[..],
        };
        for group in batches
            .chunk_by(|a, b| a.source.entries == b.source.entries && a.source.size == b.source.size)
        {
            let source = group[0].source;
            if source.size == 0 {
                continue;
            }
            let [a, b] = group[0].spins;
            for part in 0..R::LANES / T::LANES {
                let phase = if part == 0 {
                    R::from_real(1.)
                } else {
                    R::from_imag(1.)
                };
                let src = &mut scratch.source;
                for buf in [&mut src.column, &mut src.row, &mut src.ca, &mut src.cb] {
                    stream.memset_zeros(buf)?;
                }
                // Every entry writes a distinct slot and the active columns
                // are a subset of the entries. Clear absent excitations once.
                unsafe {
                    stream
                        .launch_builder(&kernels.gather)
                        .arg(&source)
                        .arg(&self.entries)
                        .arg(&self.slots)
                        .arg(&self.singles)
                        .arg(x)
                        .arg(&(part as i32))
                        .arg(&a.o)
                        .arg(&a.v)
                        .arg(&b.o)
                        .arg(&b.v)
                        .arg(&mut src.column)
                        .arg(&mut src.row)
                        .arg(&mut src.ca)
                        .arg(&mut src.cb)
                        .launch(threads(source.size as usize))?;
                }
                for batch in group {
                    if batch.targets != 0 {
                        self.apply_pair_device::<R>(
                            kernels,
                            stream,
                            batch,
                            y,
                            (lambda, phase),
                            scratch,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Apply one batch of ordered pairs. Classes 1 and 2 have a reference
    /// spectator. Class 3 contracts both sets of singles against the same
    /// active beta columns, then combines the weighted and mixed targets.
    /// # Arguments:
    /// - `kernels`, `stream`: Kernels and matrix products on this rank.
    /// - `batch`: A single ket and a disjoint set of bras.
    /// - `y`, `scalars`: Output vector, shift and phase for this plane.
    /// - `scratch`: Gathered amplitudes and reusable intermediates.
    /// # Returns:
    /// - The result of enqueueing the contributions to `y`.
    /// # Errors:
    /// - A device operation fails during the contraction.
    fn apply_pair_device<R: NOCIScalar>(
        &self,
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        batch: &DeviceContractionBatch,
        y: &mut CudaSlice<R::Device>,
        scalars: (R, R),
        scratch: &mut DeviceContractedScratch<T>,
    ) -> Result<(), DriverError> {
        let pairs = self.pairs.slice(batch.pairs.clone());
        let count = batch.pairs.len();
        let [a, b] = batch.spins;
        let nc = batch.source.columns;
        let [na, nb] = batch.rows;
        let src = &scratch.source;
        let mut apply = |s: DeviceContractionSpin,
                         input: &CudaSlice<T::Device>,
                         out: &mut CudaSlice<T::Device>,
                         fock,
                         doubles,
                         shared| {
            self.apply_spin_device(
                kernels,
                stream,
                &pairs,
                s,
                batch.points[s.spin as usize],
                (input, out),
                (fock, doubles, shared),
                &mut scratch.point,
            )
        };
        apply(a, &src.column, &mut scratch.primary[0], true, true, true)?;
        apply(b, &src.row, &mut scratch.primary[1], true, true, true)?;
        if nc != 0 {
            let spins = [a, b].map(|s| DeviceContractionSpin { nb: nc, ns: 0, ..s });
            apply(
                spins[0],
                &src.ca,
                &mut scratch.columns[0],
                true,
                false,
                true,
            )?;
            apply(
                spins[1],
                &src.cb,
                &mut scratch.columns[1],
                true,
                false,
                true,
            )?;
            for (buf, s) in scratch.weights.iter_mut().zip([a, a, b, b]) {
                stream.memset_zeros(&mut buf.slice_mut(..count * (1 + s.o * s.v) as usize))?;
            }
            let [ws, wf, uf, us] = &mut scratch.weights;
            unsafe {
                stream
                    .launch_builder(&kernels.weighted)
                    .arg(&batch.source)
                    .arg(&self.slots)
                    .arg(&self.singles)
                    .arg(&a.o)
                    .arg(&a.v)
                    .arg(&b.o)
                    .arg(&b.v)
                    .arg(&src.ca)
                    .arg(&scratch.columns[0])
                    .arg(&scratch.columns[1])
                    .arg(ws)
                    .arg(wf)
                    .arg(uf)
                    .arg(us)
                    .launch(grid((a.o * a.v).max(nc) as usize, count))?;
            }
            for (k, s) in [a, a, b, b].into_iter().enumerate() {
                apply(
                    s,
                    &scratch.weights[k],
                    &mut scratch.weighted[k],
                    k == 0 || k == 3,
                    false,
                    false,
                )?;
            }
            if na != 0 && nb != 0 {
                for (i, rows) in scratch.rows.chunks_exact_mut(2).enumerate() {
                    let [f, s] = rows else { unreachable!() };
                    let width = batch.rows[i];
                    unsafe {
                        stream
                            .launch_builder(&kernels.singles)
                            .arg(&pairs)
                            .arg(&self.slots)
                            .arg(&self.singles)
                            .arg(&spins[i])
                            .arg(&(width as u64))
                            .arg(&scratch.columns[i])
                            .arg(f)
                            .arg(s)
                            .launch(grid(width * nc as usize, count))?;
                    }
                }
                let [xf, xs, bf, bs] = &scratch.rows;
                let n = nc as usize;
                let one = T::from_real(1.);
                let zero = T::from_real(0.);
                for (left, right, beta, out) in
                    [(xf, bs, zero, 0), (xs, bf, one, 0), (xs, bs, zero, 1)]
                {
                    kernels.blas.gemm(
                        (true, false),
                        ((na, nb, n), (na, nb, nb)),
                        (left, right),
                        (one, beta),
                        (count, [n * na, n * nb, na * nb]),
                        &mut scratch.mixed[out],
                    );
                }
            }
        }
        let [ws, wf, uf, us] = &scratch.weighted;
        let (lambda, phase) = scalars;
        unsafe {
            stream
                .launch_builder(&kernels.targets)
                .arg(&pairs)
                .arg(&self.slab)
                .arg(&self.entries)
                .arg(&self.slots)
                .arg(&a)
                .arg(&b)
                .arg(&scratch.primary[0])
                .arg(&scratch.primary[1])
                .arg(ws)
                .arg(wf)
                .arg(uf)
                .arg(us)
                .arg(&scratch.mixed[0])
                .arg(&scratch.mixed[1])
                .arg(&(na as u64))
                .arg(&(nb as u64))
                .arg(&nc)
                .arg(&lambda.to_device())
                .arg(&phase.to_device())
                .arg(y)
                .launch(grid(batch.targets, count))?;
        }
        Ok(())
    }

    /// Device counterpart of `StringAmplitudes::occupied_doubles`. Transform the two
    /// occupied indices of `C_{ij}^{ab}` successively for blocks of pairs `a < b`.
    /// # Arguments:
    /// - `kernels`, `stream`: Device operations and execution stream.
    /// - `s`, `count`: Spin dimensions and number of targets sharing the ket doubles.
    /// - `c2`: Ket doubles in packed occupied order `[p, a, b]`.
    /// - `w`: Spin points, reusable workspace and outputs `(C')_{ij}^{ab}` and
    ///   the occupied contribution to `\bar\sigma_{ij}^{ab}`.
    /// # Returns:
    /// - `()`: Writes the transformed doubles and requested one-body contribution.
    /// # Errors
    /// - Returns the driver error if a kernel launch fails.
    fn occupied_doubles_device(
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        s: DeviceContractionSpin,
        count: usize,
        c2: &CudaView<'_, T::Device>,
        w: &mut DeviceContractionPoint<T::Device>,
    ) -> Result<(), DriverError> {
        let (o, v) = (s.o as usize, s.v as usize);
        let pairs = o * (o - 1) / 2;
        let virtuals = v * (v - 1) / 2;
        let square = (o + v).pow(2);
        let point = 2 * square + o * v + 2;
        let bar_f_oo = w.data.slice(square..);
        let scalars = (T::from_real(1.), T::from_real(0.));

        // The later virtual products overwrite both arrays. Bound each expanded
        // block by the space for one packed doubles tensor per target.
        let (c, work) = (&mut w.half, &mut w.bar_c2);
        let block = (OCCBLOCK.min(pairs * v * v) / (o * o)).max(1).min(virtuals);
        for first in (0..virtuals).step_by(block) {
            let n = block.min(virtuals - first);
            let cols = n * o;
            let width = o * cols;
            unsafe {
                stream
                    .launch_builder(&kernels.expand)
                    .arg(c2)
                    .arg(&s.o)
                    .arg(&s.v)
                    .arg(&(first as u64))
                    .arg(&(n as u64))
                    .arg(&mut *c)
                    .launch(threads(width))?;
            }

            // `(C')^{ab} = G^T C^{ab} G`. Broadcast `[i,u,j]` to the targets in the
            // first product. All transposes are ordinary, including for complex `G`.
            kernels.blas.gemm(
                (true, false),
                ((o, cols, o), (o, cols, cols)),
                (&w.data, &*c),
                scalars,
                (count, [point, 0, width]),
                &mut *work,
            );
            kernels.blas.gemm(
                (false, false),
                ((cols, o, o), (o, o, o)),
                (&*work, &w.data),
                scalars,
                (count, [width, point, width]),
                &mut *c,
            );

            // `W^{ab} = \bar f_{oo}^T (C')^{ab}` gives both occupied terms
            // `-W_{ij}^{ab} + W_{ji}^{ab}` by antisymmetry.
            kernels.blas.gemm(
                (true, false),
                ((o, cols, o), (o, cols, cols)),
                (&bar_f_oo, &*c),
                scalars,
                (count, [point, width, width]),
                &mut *work,
            );
            unsafe {
                stream
                    .launch_builder(&kernels.pack)
                    .arg(&*c)
                    .arg(&*work)
                    .arg(&w.data)
                    .arg(&s)
                    .arg(&(first as u64))
                    .arg(&(n as u64))
                    .arg(&mut w.c2_prime)
                    .arg(&mut w.m2)
                    .launch(grid(pairs * n, count))?;
            }
        }
        Ok(())
    }

    /// Interpolate one spin product as in `ContractionPoint::apply`. Stride
    /// zero broadcasts the source to every target. Weighted rows instead have
    /// one independent vector per pair. No conjugation enters these products.
    /// # Arguments:
    /// - `kernels`, `stream`: Device operations and execution stream.
    /// - `pairs`, `s`, `steps`: Ordered target pairs, spin dimensions and node count.
    /// - `vectors`: Source and applied Fock and overlap amplitudes.
    /// - `flags`: Include Fock, include source doubles, broadcast source.
    /// - `w`: Reusable intermediates at a single interpolation node.
    /// # Returns:
    /// - The result of enqueueing all nodes for this spin.
    /// # Errors:
    /// - A device operation fails during the contraction.
    #[allow(clippy::too_many_arguments)]
    fn apply_spin_device(
        &self,
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        pairs: &CudaView<'_, DeviceContractedPair>,
        s: DeviceContractionSpin,
        steps: usize,
        vectors: (&CudaSlice<T::Device>, &mut CudaSlice<T::Device>),
        flags: (bool, bool, bool),
        w: &mut DeviceContractionPoint<T::Device>,
    ) -> Result<(), DriverError> {
        let (input, out) = vectors;
        let (fock, doubles, shared) = flags;
        let (o, v, nb, ns) = (s.o as usize, s.v as usize, s.nb as usize, s.ns as usize);
        let count = pairs.len();
        let p = o * (o - 1) / 2;
        let doubles = doubles && p != 0 && v > 1;
        let ov = o * v;
        let len = ov * nb;
        let stride = if shared { 0 } else { ov + 1 };
        let square = (o + v).pow(2);
        let point = 2 * square + ov + 2;
        let tile = p * v * v;
        let blas = &kernels.blas;
        let scalars = (T::from_real(1.), T::from_real(0.));
        stream.memset_zeros(&mut out.slice_mut(..2 * count * (len + nb + ns)))?;
        for node in 0..steps as u64 {
            unsafe {
                stream
                    .launch_builder(&kernels.prepare)
                    .arg(pairs)
                    .arg(&self.slab)
                    .arg(&s)
                    .arg(&node)
                    .arg(&mut w.data)
                    .launch(grid(point, count))?;
            }
            blas.gemm(
                (true, false),
                ((o, nb * v, o), (o, nb * v, nb * v)),
                (&w.data, input),
                scalars,
                (count, [point, stride, len]),
                &mut w.c1_prime,
            );
            if doubles {
                let c2 = input.slice(ov + 1..);
                Self::occupied_doubles_device(kernels, stream, s, count, &c2, w)?;
                unsafe {
                    stream
                        .launch_builder(&kernels.lowered)
                        .arg(&s)
                        .arg(&w.data)
                        .arg(&w.c2_prime)
                        .arg(&mut w.zy)
                        .launch(grid(ov, count))?;
                }
            }
            let q = w.data.slice(square - v * v..);
            let f_oo = w.data.slice(square..);
            let f_vv = w.data.slice(2 * square - v * v..);
            let reference = input.slice(len..);
            unsafe {
                stream
                    .launch_builder(&kernels.traced)
                    .arg(&s)
                    .arg(&w.data)
                    .arg(&reference)
                    .arg(&(stride as u64))
                    .arg(&0i32)
                    .arg(&(doubles as i32))
                    .arg(&w.zy)
                    .arg(&mut w.c1_prime)
                    .arg(&mut w.bar_c0)
                    .launch(grid(WARP as usize * nb, count))?;
            }
            // Virtual contraction and the barred one-body action on singles.
            blas.gemm(
                (false, true),
                ((o * nb, v, v), (v, v, v)),
                (&w.c1_prime, &q),
                scalars,
                (count, [len, point, len]),
                &mut w.bar_c1,
            );
            if fock {
                unsafe {
                    stream
                        .launch_builder(&kernels.traced)
                        .arg(&s)
                        .arg(&w.data)
                        .arg(&w.bar_c0)
                        .arg(&s.nb)
                        .arg(&1i32)
                        .arg(&0i32)
                        .arg(&w.zy)
                        .arg(&mut w.bar_c1)
                        .arg(&mut w.bar_sigma0)
                        .launch(grid(WARP as usize * nb, count))?;
                }
                blas.gemm(
                    (false, true),
                    ((o * nb, v, v), (v, v, v)),
                    (&w.bar_c1, &f_vv),
                    scalars,
                    (count, [len, point, len]),
                    &mut w.vv,
                );
                blas.gemm(
                    (true, false),
                    ((o, nb * v, o), (o, nb * v, nb * v)),
                    (&f_oo, &w.bar_c1),
                    scalars,
                    (count, [point, len, len]),
                    &mut w.oo,
                );
            }
            unsafe {
                stream
                    .launch_builder(&kernels.raise)
                    .arg(&s)
                    .arg(&w.data)
                    .arg(&(fock as i32))
                    .arg(&(doubles as i32))
                    .arg(&w.bar_c0)
                    .arg(&w.bar_c1)
                    .arg(&w.bar_sigma0)
                    .arg(&w.vv)
                    .arg(&w.oo)
                    .arg(&w.zy)
                    .arg(&mut w.bar_sigma1)
                    .arg(&mut *out)
                    .launch(grid(len, count))?;
            }
            if ns == 0 || p == 0 {
                continue;
            }
            if doubles {
                for (x, dest) in [(&w.c2_prime, &mut w.bar_c2), (&w.m2, &mut w.qm)] {
                    unsafe {
                        stream
                            .launch_builder(&kernels.virtuals)
                            .arg(&s)
                            .arg(&w.data)
                            .arg(x)
                            .arg(&mut w.half)
                            .launch(grid(tile, count))?;
                    }
                    blas.gemm(
                        (false, true),
                        ((p * v, v, v), (v, v, v)),
                        (&w.half, &q),
                        scalars,
                        (count, [tile, point, tile]),
                        dest,
                    );
                }
                blas.gemm(
                    (false, true),
                    ((p * v, v, v), (v, v, v)),
                    (&w.bar_c2, &f_vv),
                    scalars,
                    (count, [tile, point, tile]),
                    &mut w.vv2,
                );
            }
            unsafe {
                stream
                    .launch_builder(&kernels.doubles)
                    .arg(pairs)
                    .arg(&self.slots)
                    .arg(&s)
                    .arg(&w.data)
                    .arg(&(fock as i32))
                    .arg(&(doubles as i32))
                    .arg(&w.bar_c0)
                    .arg(&w.bar_c1)
                    .arg(&w.bar_sigma0)
                    .arg(&w.bar_sigma1)
                    .arg(&w.bar_c2)
                    .arg(&w.qm)
                    .arg(&w.vv2)
                    .arg(&mut *out)
                    .launch(grid(ns, count))?;
            }
        }
        Ok(())
    }
}

/// Use one independent row of the launch grid per ordered pair.
/// # Arguments:
/// - `items`: Threads required per pair.
/// - `count`: Number of ordered pairs in the launch.
/// # Returns:
/// - `LaunchConfig`: One grid row per pair.
fn grid(
    items: usize,
    count: usize,
) -> LaunchConfig {
    let mut cfg = threads(items);
    cfg.grid_dim.1 = count as u32;
    cfg
}
