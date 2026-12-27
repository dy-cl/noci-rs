// elements/nonorthogonalwicks/gpu/view.rs
//! `DeviceWicks`, the GPU counterpart of `WicksView` in `cpu/view.rs` and the device copy that
//! `WicksShared` keeps: the intermediates of every ordered reference pair, for the GPU Wick kernels
//! in `gpu/types.cuh`. Each pair holds one combination of intermediates per near-zero branch
//! combination `(i_\alpha, i_\beta)`, each with its own number `m_\sigma` of zero-overlap orbital
//! pairs, exactly as `WicksView::combination` returns them. The device uses the same offsets as the
//! host. Two-column tensors remain at the offsets written by the transformations, even when
//! several combinations share a spin branch. `update_wicks_fock` rewrites the generalised-Fock
//! intermediates in place, as its host counterpart of the same name does. The intermediates keep
//! the chemistry scalar `T` of the view, and the scalar fields of the records its GPU layout `S`,
//! so the records match the CUDA structs of `gpu/types.cuh` compiled for that scalar.

// Standard library imports.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

// External crate imports.
use cudarc::driver::sys::CUresult;
use cudarc::driver::{
    CudaFunction, CudaSlice, DeviceRepr, DriverError, LaunchConfig, PushKernelArg,
};

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::ParentDeterminant;
use crate::gpu::{Device, Fatbins, fatbins, upload};

// Parent/sibling imports.
use super::super::WicksView;
use super::super::pairing::contraction_orbitals;
use super::super::types::PairOffset;

/// Extension of the resident contractions for the density kernels.
const KERNELS: Fatbins = fatbins!("elements/nonorthogonalwicks/gpu/view");

/// Maximum host staging space per transfer of chemistry scalars.
const TRANSFERBYTES: usize = 16 * 1024 * 1024;

/// Same-spin intermediates of one combination: offsets into the device slab, stored blocks only,
/// and scalars in their GPU layout `S`, matching the CUDA struct of the same name.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceWicksSpin<S> {
    /// Number `m` of zero-overlap orbital pairs.
    m: u64,
    /// Number of molecular orbitals.
    nmo: u64,
    /// Number of occupied orbitals.
    nocc: u64,
    /// Reduced reference overlap with its orbital-pairing phase, `{}^{xw}\tilde S`.
    pref: S,
    /// `X^{(m_i)}`, row-major `nmo x nmo`.
    x: [u64; 2],
    /// `Y^{(m_i)}`, row-major `nmo x nmo`.
    y: [u64; 2],
    /// Generalised-Fock columns `\mathcal F^{(m_i,m_j)}`, stored transposed.
    ff: [[u64; 2]; 2],
    /// One-electron columns `\mathcal F^{h(m_i,m_j)}`, stored transposed.
    fh: [[u64; 2]; 2],
    /// Same-spin one-column `\mathcal V^{(m_i,m_j,m_k)}`, stored transposed.
    v: [[[u64; 2]; 2]; 2],
    /// Same-spin two-column `\mathcal J` slots, `nmo^4` entries each.
    j: [u64; 10],
    /// Combined one-column `\mathcal H`, stored transposed, only when both spins have `m = 0`.
    hcol0: u64,
    /// Generalised-Fock reference elements `F_0^{(m_1)}`.
    f0f: [S; 2],
    /// One-electron reference elements `F_0^{h,(m_1)}`.
    f0h: [S; 2],
    /// Same-spin two-electron reference elements `V_0^{(m_1+m_2)}`.
    v0: [S; 3],
}

/// Mixed-spin intermediates of one combination, as offsets into the device slab and scalars in
/// their GPU layout `S`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceWicksMixed<S> {
    /// Orbital dimension of the mixed-spin intermediates.
    nab: u64,
    /// Alpha one-column `\mathcal V^{\alpha(m_{\alpha 0},m_{\beta 0},m_{\alpha z})}`, transposed.
    vab: [[[u64; 2]; 2]; 2],
    /// Beta one-column `\mathcal V^{\beta(m_{\beta 0},m_{\alpha 0},m_{\beta y})}`, transposed.
    vba: [[[u64; 2]; 2]; 2],
    /// Two-column `\mathcal{II}^{(m_{\alpha 0},m_{\alpha z},m_{\beta 0},m_{\beta y})}`, `nab^4`
    /// entries each, stored blocks only.
    ii: [[[[u64; 2]; 2]; 2]; 2],
    /// Reference elements `V_{\alpha\beta,0}^{(m_{\alpha 0},m_{\beta 0})}`.
    vab0: [[S; 2]; 2],
    /// Reference elements `V_{\beta\alpha,0}^{(m_{\beta 0},m_{\alpha 0})}`.
    vba0: [[S; 2]; 2],
}

/// Intermediates of one near-zero branch combination of a reference pair. `S` is
/// `T::Device`, the GPU representation of the chemistry scalar `T`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceWicksCombination<S> {
    /// Alpha and beta same-spin intermediates.
    spin: [DeviceWicksSpin<S>; 2],
    /// Mixed-spin intermediates.
    mixed: DeviceWicksMixed<S>,
}

/// Location of one ordered reference pair's combinations.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceWicksPair {
    /// Position of combination `(0, 0)`; combination `(i_\alpha, i_\beta)` is at
    /// `start + i_\alpha n_\beta + i_\beta`.
    start: u64,
    /// Number of alpha branches.
    na: u64,
    /// Number of beta branches.
    nb: u64,
}

/// Extended contractions of one combination and spin in the external RDM basis, as offsets into
/// the slab of `DeviceRdmFundamentals`, matching the CUDA struct of the same name.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceRdmFundamental {
    /// Extended `X^{(m_i)}`, row-major `n x n`.
    x: [u64; 2],
    /// Extended `Y^{(m_i)}`, row-major `n x n`.
    y: [u64; 2],
    /// Dimension `n_{\text{mo}} + n_{\text{RDM}}`.
    n: u64,
}

/// Wick intermediates of every ordered reference pair on a GPU.
pub(crate) struct DeviceWicks<T: NOCIScalar> {
    /// GPU and the stream every transfer is issued on.
    device: Device,
    /// Number of references.
    pub(crate) nref: usize,
    /// Host copy of every combination record, which `update_wicks_fock` rewrites.
    records: Vec<DeviceWicksCombination<T::Device>>,
    /// Location of each ordered reference pair's combinations.
    pub(crate) pairs: CudaSlice<DeviceWicksPair>,
    /// Intermediates of every combination.
    pub(crate) combinations: CudaSlice<DeviceWicksCombination<T::Device>>,
    /// Lazy host copies, only for blocks built on the GPU without a shared or disk mirror.
    host: BTreeMap<usize, OnceLock<Vec<T>>>,
    /// Every block, located by the same offsets as in `WicksView`.
    pub(crate) slab: CudaSlice<T::Device>,
}

/// The extended contractions of every combination on a GPU, the counterpart of the
/// `RdmFundamental` that `xw_rdmk_same_prepared_batched` forms for each determinant pair: the
/// contractions `extend_rdm_d` gives in the AO basis, formed here once per combination and spin.
/// Records stand in the order of the combinations of `DeviceWicks`, alpha then beta.
pub(crate) struct DeviceRdmFundamentals<T: NOCIScalar> {
    /// Record of each combination and spin.
    pub(crate) records: CudaSlice<DeviceRdmFundamental>,
    /// Every extended contraction, located by the records.
    pub(crate) slab: CudaSlice<T::Device>,
}

// Plain data with a C layout, so the driver may copy them byte for byte.
unsafe impl DeviceRepr for DeviceRdmFundamental {}
unsafe impl<S: DeviceRepr> DeviceRepr for DeviceWicksSpin<S> {}
unsafe impl<S: DeviceRepr> DeviceRepr for DeviceWicksMixed<S> {}
unsafe impl<S: DeviceRepr> DeviceRepr for DeviceWicksCombination<S> {}
unsafe impl DeviceRepr for DeviceWicksPair {}

impl<T: NOCIScalar> DeviceWicks<T> {
    /// Determine whether recovery needs exclusive access to the host slab.
    /// # Arguments:
    /// - `self`: Resident Wick evaluator.
    /// # Returns
    /// - `bool`: True only for device-only tensors on a single local rank.
    pub(in crate::elements::nonorthogonalwicks) fn has_unmirrored_tensors(&self) -> bool {
        !self.host.is_empty()
    }

    /// Locate the distinct `\mathcal J` and `\mathcal{II}` tensors, in slab order.
    /// # Arguments:
    /// - `off`: Offsets including all near-zero branch combinations.
    /// # Returns
    /// - `BTreeSet<usize>`: Start of each allocated two-column tensor.
    fn tensor_offsets(off: &[PairOffset]) -> BTreeSet<usize> {
        let mut offsets = BTreeSet::new();
        for pair in off {
            offsets.extend(pair.aa.j);
            offsets.extend(pair.bb.j);
            offsets.extend(pair.ab.iiab.iter().flatten().flatten().flatten().copied());
        }
        offsets.remove(&usize::MAX);
        offsets
    }

    /// Download a slab range, bounding the temporary storage even for large bases.
    /// # Arguments:
    /// - `slab`: Intermediates in evaluator order.
    /// - `offset`: Tensor offset in scalars.
    /// - `target`: Host destination of the tensor.
    /// # Returns
    /// - `()`: Fills the host block in place.
    fn read_device(
        slab: &CudaSlice<T::Device>,
        mut offset: usize,
        target: &mut [T],
    ) {
        for chunk in target.chunks_mut(TRANSFERBYTES / size_of::<T::Device>()) {
            let src = slab.slice(offset..offset + chunk.len());
            let values = slab
                .stream()
                .clone_dtoh(&src)
                .expect("Could not read the GPU Wick tensor");
            for (out, value) in chunk.iter_mut().zip(values) {
                *out = T::from_device(value);
            }
            offset += chunk.len();
        }
    }

    /// Mirror the small matrices needed by CPU consumers, skipping the much
    /// larger `\mathcal J` and `\mathcal{II}` tensors.
    /// # Arguments:
    /// - `slab`: Completed device build.
    /// - `off`: Common layout.
    /// - `nmo`: Tensor dimension.
    /// - `host`: Writable host backing.
    /// # Returns
    /// - `()`: Populates the gaps between the four-index tensors.
    pub(crate) fn copy_columns_device(
        slab: &CudaSlice<T::Device>,
        off: &[PairOffset],
        nmo: usize,
        host: &mut [T],
    ) {
        let mut start = 0;
        for end in Self::tensor_offsets(off)
            .into_iter()
            .chain(std::iter::once(host.len()))
        {
            Self::read_device(slab, start, &mut host[start..end]);
            start = end + nmo.pow(4);
        }
    }

    /// Publish device-built tensors to a disk cache, other local MPI ranks or a CPU fallback.
    /// # Arguments:
    /// - `slab`: Device slab containing the two-column tensors.
    /// - `off`: Common layout of the two slabs.
    /// - `nmo`: Tensor dimension.
    /// - `host`: Host backing store with its lower-rank intermediates already in place.
    /// # Returns
    /// - `()`: Copies each distinct tensor once.
    pub(crate) fn copy_tensors_device(
        slab: &CudaSlice<T::Device>,
        off: &[PairOffset],
        nmo: usize,
        host: &mut [T],
    ) {
        for at in Self::tensor_offsets(off) {
            Self::read_device(slab, at, &mut host[at..at + nmo.pow(4)]);
        }
    }

    /// Make an individual GPU-only tensor available to a CPU evaluator on first use.
    /// # Arguments:
    /// - `self`: Resident intermediates.
    /// - `off`: Tensor offset in scalars.
    /// - `n`: Tensor dimension.
    /// # Returns
    /// - `Option<&[T]>`: Cached host slice, or `None` for an already mirrored tensor.
    pub(in crate::elements::nonorthogonalwicks) fn slice4_device(
        &self,
        off: usize,
        n: usize,
    ) -> Option<&[T]> {
        let cell = self.host.get(&off)?;
        Some(cell.get_or_init(|| {
            let mut block = vec![T::zero(); n.pow(4)];
            Self::read_device(&self.slab, off, &mut block);
            block
        }))
    }

    /// Complete the host backing store before discarding the device.
    /// # Arguments:
    /// - `self`: Resident intermediates.
    /// - `nmo`: Tensor dimension.
    /// - `host`: Host backing store.
    /// # Returns
    /// - `()`: Restores all device-only tensors at their common offsets.
    pub(crate) fn restore_host(
        &self,
        nmo: usize,
        host: &mut [T],
    ) {
        for (&at, cell) in &self.host {
            // A CPU evaluation may already have materialised this exact block.
            // Restore it at the same offset used by a host build.
            let target = &mut host[at..at + nmo.pow(4)];

            if let Some(block) = cell.get() {
                target.copy_from_slice(block);
            } else {
                Self::read_device(&self.slab, at, target);
            }
        }
    }

    /// Finish the device slab and create the records read by the evaluator.
    /// # Arguments:
    /// - `view`: Wick intermediates in the common layout.
    /// - `resident`: Slab built by `DeviceWicksBuild`, taken only on success.
    /// - `mirrored`: Whether the host already holds all two-column tensors.
    /// # Returns
    /// - `Self`: All intermediates on this rank's GPU.
    /// # Errors
    /// - If the device cannot be opened, allocated or written.
    pub(crate) fn new(
        view: &WicksView<T>,
        resident: &mut Option<CudaSlice<T::Device>>,
        mirrored: bool,
    ) -> Result<Self, DriverError> {
        let device = Device::new()?;
        let nref = view.nref;
        let mut pairs = Vec::with_capacity(nref * nref);
        let mut combinations = Vec::new();

        for x in 0..nref {
            for w in 0..nref {
                // Pair `(x, w)` holds its `n_\alpha n_\beta` combinations from here on.
                let idx = x * nref + w;
                let branches = &view.branches[idx];
                pairs.push(DeviceWicksPair {
                    start: combinations.len() as u64,
                    na: branches.na as u64,
                    nb: branches.nb as u64,
                });

                for ia in 0..branches.na {
                    for ib in 0..branches.nb {
                        let pair = view.combination(idx, ia, ib, false);
                        let mut combination = DeviceWicksCombination::default();

                        for (record, spin) in combination.spin.iter_mut().zip([&pair.aa, &pair.bb])
                        {
                            // Dimensions and the phased reduced overlap `{}^{xw}\tilde S`.
                            record.m = spin.m as u64;
                            record.nmo = spin.nmo as u64;
                            record.nocc = spin.nocc as u64;
                            record.pref =
                                (spin.phase * T::from_real(spin.tilde_s_prod)).to_device();

                            // `assign_offsets` already accounts for the allowed zero-overlap
                            // assignments and sharing of same-spin blocks between branches.
                            record.x = spin.off.x.map(|x| x as u64);
                            record.y = spin.off.y.map(|x| x as u64);
                            record.f0f = spin.f0f.map(|x| x.to_device());
                            record.f0h = spin.f0h.map(|x| x.to_device());
                            record.ff = spin.off.ff.map(|row| row.map(|x| x as u64));
                            record.fh = spin.off.fh.map(|row| row.map(|x| x as u64));
                            record.v = spin.off.v.map(|a| a.map(|b| b.map(|x| x as u64)));
                            record.j = spin.off.j.map(|x| x as u64);
                            record.hcol0 = spin.off.hcol0 as u64;

                            for (v0, value) in record.v0.iter_mut().zip(&spin.v0) {
                                *v0 = value.to_device();
                            }
                        }

                        // Mixed-spin reference elements and one-column `\mathcal V` blocks.
                        let (ab, mixed) = (&pair.ab, &mut combination.mixed);
                        mixed.nab = ab.n() as u64;

                        mixed.vab0 = ab.vab0.map(|row| row.map(|x| x.to_device()));
                        mixed.vba0 = ab.vba0.map(|row| row.map(|x| x.to_device()));
                        mixed.vab = ab.off.vab.map(|a| a.map(|b| b.map(|x| x as u64)));
                        mixed.vba = ab.off.vba.map(|a| a.map(|b| b.map(|x| x as u64)));
                        mixed.ii = ab
                            .off
                            .iiab
                            .map(|a| a.map(|b| b.map(|c| c.map(|x| x as u64))));

                        combinations.push(combination);
                    }
                }
            }
        }

        // Allocate the metadata first. Keep the original slab available for recovery
        // if a transfer fails before the final ownership change.
        let stream = &device.stream;
        let pairs = stream.clone_htod(&pairs)?;
        let records = combinations;
        let combinations = stream.clone_htod(&records)?;
        let host = if mirrored {
            BTreeMap::new()
        } else {
            Self::tensor_offsets(&view.off)
                .into_iter()
                .map(|off| (off, OnceLock::new()))
                .collect()
        };
        let slab = if let Some(slab) = resident.take() {
            slab
        } else {
            // SAFETY: a host build or a shared-memory peer supplies a complete slab.
            let mut slab = unsafe { stream.alloc(view.slab_len)? };
            let src = unsafe { std::slice::from_raw_parts(view.slab_ptr(), view.slab_len) };
            let mut start = 0;
            let mut staging = Vec::new();
            for chunk in src.chunks(TRANSFERBYTES / size_of::<T::Device>()) {
                let end = start + chunk.len();
                staging.clear();
                staging.extend(chunk.iter().map(|v| v.to_device()));
                stream.memcpy_htod(&staging, &mut slab.slice_mut(start..end))?;
                start = end;
            }
            // Fock columns belong to the rank and root. Reattach them when a
            // previously cloned view keeps its own device slab.
            for (&at, columns) in view.fock.iter() {
                let values: Vec<_> = columns.iter().map(|v| v.to_device()).collect();
                stream.memcpy_htod(&values, &mut slab.slice_mut(at..at + values.len()))?;
            }
            slab
        };

        Ok(Self {
            nref,
            pairs,
            combinations,
            records,
            host,
            device,
            slab,
        })
    }

    /// Rewrite the generalised-Fock intermediates after the host's `update_wicks_fock`, the device
    /// counterpart of that function: the columns `\mathcal F^{(m_i,m_j)}` and the reference
    /// elements `F_0^{(m_1)}` of every combination, at the places `new` gave them.
    /// # Arguments:
    /// - `self`: Intermediates on the GPU.
    /// - `view`: Host intermediates with the new generalised Fock.
    /// - `upload_columns`: Whether the columns were constructed on the host.
    /// # Returns:
    /// - `Result<(), DriverError>`: Rewrites the device copy in place.
    /// # Errors
    /// - If a copy to the GPU fails.
    pub(crate) fn update_wicks_fock(
        &mut self,
        view: &WicksView<T>,
        upload_columns: bool,
    ) -> Result<(), DriverError> {
        let stream = &self.device.stream;
        let nref = self.nref;

        // The combinations in the order `new` laid them out.
        let mut k = 0;

        for idx in 0..nref * nref {
            let branches = &view.branches[idx];

            for ia in 0..branches.na {
                for ib in 0..branches.nb {
                    let pair = view.combination(idx, ia, ib, false);
                    let record = &mut self.records[k];

                    for (s, spin) in [&pair.aa, &pair.bb].into_iter().enumerate() {
                        for mi in 0..2 {
                            // `F_0^{(m_i)}` in the host record, `\mathcal F^{(m_i,m_j)}` over its
                            // block of the slab.
                            record.spin[s].f0f[mi] = spin.f0f[mi].to_device();
                            // Combinations share same-spin columns, so transfer each only once.
                            if !upload_columns || (s == 0 && ib != 0) || (s == 1 && ia != 0) {
                                continue;
                            }
                            for mj in 0..2 {
                                let block = spin.ff_t_slice(mi, mj);
                                let values =
                                    block.iter().map(|v| v.to_device()).collect::<Vec<_>>();
                                let at = record.spin[s].ff[mi][mj] as usize;
                                let mut target = self.slab.slice_mut(at..at + values.len());
                                stream.memcpy_htod(&values, &mut target)?;
                            }
                        }
                    }

                    k += 1;
                }
            }
        }

        // Copy the updated reference elements back with every record.
        stream.memcpy_htod(&self.records, &mut self.combinations)
    }
}

impl<T: NOCIScalar> DeviceRdmFundamentals<T> {
    /// Extend one `X` or `Y` contraction into the external basis used by the density.
    /// # Arguments:
    /// - `kernel`: Device counterpart of `extend_rdm_d`.
    /// - `wicks`: Stored compact and AO contractions.
    /// - `offsets`: Offsets of the two matrices in the common slab.
    /// - `orbitals`: Row and column coefficients of the contraction determinant.
    /// - `shape`: Compact and AO dimensions.
    /// - `slab`: Extended contraction storage.
    /// - `next`: Next available position.
    /// # Returns
    /// - `u64`: Offset of the extended matrix.
    /// # Errors
    /// - If the kernel cannot be launched.
    fn extend_rdm_d_device(
        kernel: &CudaFunction,
        wicks: &DeviceWicks<T>,
        offsets: (usize, usize),
        orbitals: (&CudaSlice<T::Device>, &CudaSlice<T::Device>),
        shape: (usize, usize),
        slab: &mut CudaSlice<T::Device>,
        next: &mut usize,
    ) -> Result<u64, DriverError> {
        let (nmo, nao) = shape;

        // Reserve the extended square matrix before taking the input views.
        let len = (nmo + nao).pow(2);
        let start = *next;
        *next += len;
        let mut out = slab.slice_mut(start..*next);

        // Compact and AO blocks share the original slab. The kernel fills the
        // cross blocks from the row and column orbitals, as in `extend_rdm_d`.
        let d = wicks.slab.slice(offsets.0..offsets.0 + nmo * nmo);
        let ao = wicks.slab.slice(offsets.1..offsets.1 + nao * nao);

        let (nmo, nao) = (nmo as u32, nao as u32);
        let mut launch = wicks.device.stream.launch_builder(kernel);
        launch
            .arg(&d)
            .arg(&ao)
            .arg(orbitals.0)
            .arg(orbitals.1)
            .arg(&nmo)
            .arg(&nao)
            .arg(&mut out);

        // SAFETY: the kernel bounds-checks each entry of the extended square matrix.
        unsafe {
            launch.launch(LaunchConfig::for_num_elems(len as u32))?;
        }
        Ok(start as u64)
    }

    /// Extend all spin contractions of the ordered pairs on the device.
    /// # Arguments:
    /// - `wicks`: Resident Wick intermediates.
    /// - `view`: Branch metadata and common offsets.
    /// - `parents`: Reference orbital frames.
    /// # Returns
    /// - `Self`: Contractions in the order read by the density kernels.
    /// # Errors
    /// - If allocation, copying coefficients or extending a contraction fails.
    pub(crate) fn new(
        wicks: &DeviceWicks<T>,
        view: &WicksView<T>,
        parents: &[ParentDeterminant<T>],
    ) -> Result<Self, DriverError> {
        let stream = &wicks.device.stream;
        let kernel = wicks
            .device
            .load(KERNELS.select::<T, T>())?
            .load_function("extend_rdm_d_device")?;
        let nao = parents[0].ca.nrows();
        let len = view
            .meta
            .iter()
            .flat_map(|pair| [&pair.aa, &pair.bb])
            .map(|spin| 2 * (1 + usize::from(spin.m > 0)) * (spin.nmo + nao).pow(2))
            .sum();
        // SAFETY: the loops below write both matrices of every allocated endpoint.
        let mut slab = unsafe { stream.alloc(len)? };
        let mut next = 0;
        let mut records = Vec::with_capacity(2 * view.meta.len());
        for (x, bra) in parents.iter().enumerate() {
            for (w, ket) in parents.iter().enumerate() {
                let idx = x * view.nref + w;
                let branches = &view.branches[idx];
                for ia in 0..branches.na {
                    for ib in 0..branches.nb {
                        let pair = view.combination(idx, ia, ib, false);
                        for (spin, left, right) in
                            [(&pair.aa, &bra.ca, &ket.ca), (&pair.bb, &bra.cb, &ket.cb)]
                        {
                            let (row, col) = contraction_orbitals(left, right, spin.nocc);
                            let row =
                                upload(stream, row.as_slice().expect("Contiguous row orbitals"))?;
                            let col = upload(
                                stream,
                                col.as_slice().expect("Contiguous column orbitals"),
                            )?;
                            let mut record = DeviceRdmFundamental {
                                n: (spin.nmo + nao) as u64,
                                ..Default::default()
                            };
                            let mut extend = |d, ao| {
                                Self::extend_rdm_d_device(
                                    &kernel,
                                    wicks,
                                    (d, ao),
                                    (&row, &col),
                                    (spin.nmo, nao),
                                    &mut slab,
                                    &mut next,
                                )
                            };
                            for mi in 0..1 + usize::from(spin.m > 0) {
                                record.x[mi] = extend(spin.off.x[mi], spin.off.xrdm[mi])?;
                                record.y[mi] = extend(spin.off.y[mi], spin.off.yrdm[mi])?;
                            }
                            records.push(record);
                        }
                    }
                }
            }
        }

        if next != len {
            return Err(DriverError(CUresult::CUDA_ERROR_INVALID_VALUE));
        }
        Ok(Self {
            records: stream.clone_htod(&records)?,
            slab,
        })
    }
}
