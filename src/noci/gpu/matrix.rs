// noci/gpu/matrix.rs
//! `DeviceNOCIRows`, the GPU counterpart of `contract_noci_rows` in `matrix.rs` for the generalised
//! Fock and the fused Hamiltonian and overlap, and of `build_noci_hs` for the Hamiltonian and
//! overlap blocks, with its kernels in `matrix.cu`. It contracts `y_l = \sum_r O_{lr} c_r`, or
//! forms `H_{lr}` and `S_{lr}`, over the determinant pairs of the reference pairs `DeviceWicks`
//! holds and the same-parent pairs of every orthonormal parent. Hamiltonian rows borrow
//! the geometry's device integrals. Fock rows only upload the current root's Fock matrices.

// External crate imports.
use cudarc::driver::sys::CUresult;
use cudarc::driver::{CudaFunction, CudaSlice, DriverError, LaunchConfig, PushKernelArg};
use ndarray::{Array1, Array2};

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{Bits, DeviceDeterminant, DeviceNOCISpace, DeviceSpinString, NOCIIndex};
use crate::elements::nonorthogonalwicks::DeviceWicks;
use crate::elements::{DeviceOrthogonal, FockData, NOCIData, Overlap, PairOperator};
use crate::gpu::{BLOCKS, Device, Fatbins, THREADS, WARP, download, fatbins, threads, upload};
use crate::hash::FastMap;

// Parent/sibling imports.
use super::packed_upper_row;

/// Kernels of `matrix.cu`, compiled by `build/build.rs`.
const KERNELS: Fatbins = fatbins!("noci/gpu/matrix");

/// Target transfer size for a band of the packed candidate matrix.
const PACKEDFOCKBANDBYTES: usize = 16 * 1024 * 1024;

/// The row workspace and coefficients change between contractions. Both determinant
/// lists are borrowed from the current iteration.
struct DeviceRowBatch<'a, T: NOCIScalar> {
    /// Bra determinants in kernel order.
    left: &'a DeviceNOCISpace,
    /// Ket determinants in kernel order.
    right: &'a DeviceNOCISpace,
    /// Coefficients of the sorted ket determinants, for a contraction.
    coefficients: Option<CudaSlice<T::Device>>,
    /// Scratch of every thread of the grid.
    scratch: CudaSlice<T::Device>,
    /// Largest contraction order of either spin.
    lmax: u64,
    /// Number of bra determinants.
    nleft: u64,
    /// Number of ket determinants.
    nright: u64,
    /// Grid of a few blocks per multiprocessor.
    config: LaunchConfig,
}

/// The distinct ket spin strings of one call with each ket's alpha and beta positions among them,
/// the counterpart of the ket side of `SpinPairRows`, and a factor row per block for the bra in
/// hand. The ket spin strings do not depend on the bra, so they are collected once per call.
struct DeviceSpinRows<T: NOCIScalar> {
    /// Distinct ket spin strings, the alpha ones first.
    strings: CudaSlice<DeviceSpinString>,
    /// Number of distinct alpha spin strings.
    nalpha: u64,
    /// Number of distinct spin strings.
    nstring: u64,
    /// Alpha and beta spin-string positions of each sorted ket.
    slots: CudaSlice<u64>,
    /// Overlap and Fock factor of every spin string, one row per block.
    factors: CudaSlice<T::Device>,
}

/// Row contractions of every determinant pair on a GPU, the counterpart of `contract_noci_rows`.
/// Pairs of distinct references, and of one parent whose orbitals are not orthonormal, go through
/// the Wick intermediates that `WicksShared` keeps on the GPU and `NOCIData` carries; pairs of one
/// orthonormal parent go through the Slater-Condon integrals of `DeviceOrthogonal`.
pub(crate) struct DeviceNOCIRows<T: NOCIScalar> {
    /// GPU and the stream every transfer and launch is issued on.
    device: Device,
    /// Only Fock rows depend on the root. Hamiltonian rows borrow the geometry cache.
    fock_mocache: Option<DeviceOrthogonal<T>>,
    /// Kernel `contract_fock_rows`.
    contract_fock: CudaFunction,
    /// Kernel `build_packed_fock_rows`.
    build_packed_fock: CudaFunction,
    /// Kernel `contract_hamiltonian_overlap_rows`.
    contract_hamiltonian: CudaFunction,
    /// Kernel `build_hamiltonian_overlap_block`.
    build_hamiltonian: CudaFunction,
}

/// Candidate records and per-block workspaces reused across explicit overlap applications.
pub(crate) struct DeviceOverlapRows<'a, T: NOCIScalar, R: NOCIScalar> {
    /// GPU and stream of this rank.
    device: Device,
    /// Resident Wick contractions shared by all overlap applications.
    wicks: &'a DeviceWicks<T>,
    /// Kernel applying the rank-owned upper triangle.
    contract: CudaFunction,
    /// Kernel reducing private contributions in a fixed order.
    sum: CudaFunction,
    /// Candidates in Krylov vector order.
    determinants: CudaSlice<DeviceDeterminant>,
    /// Whether each parent permits orthogonal Slater-Condon evaluation.
    orthogonal: CudaSlice<u8>,
    /// Distinct spin strings, ket slots and per-block overlap factors.
    rows: DeviceSpinRows<T>,
    /// Interleaved Wick workspace for runtime excitation ranks.
    scratch: CudaSlice<T::Device>,
    /// One private candidate vector per block for the Hermitian updates.
    partial: CudaSlice<R::Device>,
    /// Rank-local product before the MPI reduction.
    result: CudaSlice<R::Device>,
    /// Grid used for the partial vectors and their scratch allocation.
    config: LaunchConfig,
    /// Largest contraction order over the candidate pairs.
    lmax: u64,
    /// First candidate row owned by this MPI rank.
    first: u64,
    /// Spacing between rows owned by this rank.
    stride: u64,
}

impl<'a, T: NOCIScalar, R: NOCIScalar> DeviceOverlapRows<'a, T, R> {
    /// Prepare the workspace for one rank's candidate overlap rows.
    /// # Arguments:
    /// - `data`: Candidate space and parent orthonormality flags.
    /// - `candidates`: Row and column determinants in solver order.
    /// - `wicks`: Device intermediates for the lifetime of this solve.
    /// - `first`: First owned row, strictly below the candidate count.
    /// - `stride`: Positive stride between owned rows.
    /// # Returns:
    /// - `Self`: Reusable device buffers and overlap kernels.
    /// # Errors
    /// - Returns the driver error if setup or allocation fails.
    pub(crate) fn new(
        data: &NOCIData<'_, T>,
        candidates: &[NOCIIndex],
        wicks: &'a DeviceWicks<T>,
        first: usize,
        stride: usize,
    ) -> Result<Self, DriverError> {
        let device = Device::new()?;
        let stream = &device.stream;
        let module = device.load(KERNELS.select::<T, R>())?;
        let n = candidates.len();
        let config = row_config(&device, (n - first).div_ceil(stride));
        let blocks = config.grid_dim.0 as usize;
        let lmax = (2 * max_spin_rank(data, candidates)).max(1);
        let determinants: Vec<_> = candidates
            .iter()
            .map(|&i| DeviceDeterminant::new(data.space, i))
            .collect();
        let orthogonal: Vec<_> = (0..wicks.nref)
            .map(|p| u8::from(Overlap.orthonormal(data, p)))
            .collect();

        Ok(Self {
            contract: module.load_function("contract_symmetric_overlap_rows")?,
            sum: module.load_function("sum_partial_vectors")?,
            determinants: stream.clone_htod(&determinants)?,
            orthogonal: stream.clone_htod(&orthogonal)?,
            rows: DeviceSpinRows::new(&device, data, candidates, 0..n, blocks, 1)?,
            scratch: stream.alloc_zeros(row_scratch_len(lmax, blocks))?,
            partial: stream.alloc_zeros(n * blocks)?,
            result: stream.alloc_zeros(n)?,
            config,
            lmax: lmax as u64,
            first: first as u64,
            stride: stride as u64,
            device,
            wicks,
        })
    }

    /// Apply both Hermitian partners on this MPI rank, then sum its block vectors.
    /// # Arguments:
    /// - `x`: Contiguous Krylov vector in candidate order.
    /// # Returns:
    /// - `Vec<R>`: This rank's contribution to the candidate-space product.
    /// # Errors
    /// - Returns the driver error if a transfer or kernel fails.
    pub(crate) fn apply(
        &mut self,
        x: &Array1<R>,
    ) -> Result<Vec<R>, DriverError> {
        let stream = &self.device.stream;
        let x = upload(stream, x.as_slice().expect("contiguous Krylov vector"))?;
        let n = self.determinants.len() as u64;
        let nref = self.wicks.nref as u64;
        let rows = &mut self.rows;
        let mut launch = stream.launch_builder(&self.contract);
        launch.arg(&self.wicks.pairs).arg(&self.wicks.combinations);
        launch
            .arg(&nref)
            .arg(&self.wicks.slab)
            .arg(&self.orthogonal);
        launch
            .arg(&mut self.scratch)
            .arg(&self.lmax)
            .arg(&self.determinants);
        launch.arg(&n).arg(&self.first).arg(&self.stride);

        launch
            .arg(&rows.strings)
            .arg(&rows.nalpha)
            .arg(&rows.nstring);
        launch
            .arg(&rows.slots)
            .arg(&mut rows.factors)
            .arg(&x)
            .arg(&mut self.partial);
        unsafe { launch.launch(self.config) }?;

        let mut launch = stream.launch_builder(&self.sum);
        launch
            .arg(&self.partial)
            .arg(&n)
            .arg(&self.config.grid_dim.0)
            .arg(&mut self.result);
        unsafe { launch.launch(threads(n as usize)) }?;
        download(stream, &self.result)
    }
}

impl<T: NOCIScalar> DeviceNOCIRows<T> {
    /// Load the kernels and the root-specific Fock matrices, if required.
    /// # Arguments:
    /// - `data`: Shared NOCI data with the GPU copy of the Wick intermediates.
    /// - `fock`: Current generalised-Fock data, for the Fock rows.
    /// # Returns:
    /// - `Option<Result<DeviceNOCIRows, DriverError>>`: The GPU rows, a driver error, or `None`
    ///   when the contraction stays on the host.
    pub(crate) fn new(
        data: &NOCIData<'_, T>,
        fock: Option<&FockData<'_, T>>,
    ) -> Option<Result<Self, DriverError>> {
        // The Wick route needs the GPU copy of the intermediates.
        data.device?;
        data.device_mocache?;
        Some(Self::upload(fock))
    }

    /// Open this rank's GPU and load the kernels.
    /// # Arguments:
    /// - `fock`: Current generalised-Fock data, for the Fock rows.
    /// # Returns:
    /// - `Result<DeviceNOCIRows, DriverError>`: The GPU rows.
    /// # Errors:
    /// - The device cannot allocate or copy the operator data.
    fn upload(fock: Option<&FockData<'_, T>>) -> Result<Self, DriverError> {
        let device = Device::new()?;
        let fock_mocache = fock
            .map(|f| DeviceOrthogonal::build_fock_mo_cache_device(&device.stream, f.fock_mocache))
            .transpose()?;

        // Rows keep the chemistry scalar, so the kernels are those of `(T, T)`.
        let module = device.load(KERNELS.select::<T, T>())?;

        Ok(Self {
            contract_fock: module.load_function("contract_fock_rows")?,
            build_packed_fock: module.load_function("build_packed_fock_rows")?,
            contract_hamiltonian: module.load_function("contract_hamiltonian_overlap_rows")?,
            build_hamiltonian: module.load_function("build_hamiltonian_overlap_block")?,
            device,
            fock_mocache,
        })
    }

    /// Contract generalised-Fock rows, `y_l = \sum_r (F_{lr} - shift S_{lr}) c_r`, over the
    /// GPU-evaluated reference pairs, the counterpart of `contract_noci_rows` with `Fock`.
    /// # Arguments:
    /// - `self`: GPU rows.
    /// - `data`: Shared NOCI data holding the determinant space.
    /// - `left`: Row determinants.
    /// - `right`: Column indices in vector order and their sorted device records.
    /// - `c`: Coefficients of the column determinants.
    /// - `shift`: Overlap shift of the Fock operator.
    /// # Returns:
    /// - `Result<Vec<T>, DriverError>`: Contracted rows in the order of `left`.
    /// # Errors:
    /// - A Fock product or a transfer of the resulting rows fails.
    pub(crate) fn contract_noci_rows_fock(
        &self,
        data: &NOCIData<'_, T>,
        left: &DeviceNOCISpace,
        right: (&[NOCIIndex], &DeviceNOCISpace),
        c: &Array1<T>,
        shift: f64,
    ) -> Result<Vec<T>, DriverError> {
        let (indices, right) = right;
        if left.local.is_empty() {
            return Ok(Vec::new());
        }

        let stream = &self.device.stream;

        // The sorted determinants and coefficients, the distinct ket spin strings and the rows.
        let mut batch = DeviceRowBatch::new(&self.device, left, right, Some(c), left.local.len())?;
        let mut rows = DeviceSpinRows::new(
            &self.device,
            data,
            indices,
            batch.right.order.iter().copied(),
            batch.config.grid_dim.0 as usize,
            2,
        )?;
        let mut y = stream.alloc_zeros::<T::Device>(left.local.len())?;

        let wicks = data
            .device
            .expect("GPU rows need the GPU copy of the Wick intermediates");
        let nref = wicks.nref as u64;

        // `y_l = \sum_r (F_{lr} - shift S_{lr}) c_r` over the sorted bras, the spin-string
        // factors of each bra held one row per block.
        let mut launch = stream.launch_builder(&self.contract_fock);
        launch.arg(&wicks.pairs).arg(&wicks.combinations);
        launch.arg(&nref).arg(&wicks.slab);

        let cache = self
            .fock_mocache
            .as_ref()
            .expect("Fock rows require Fock matrices");
        launch.arg(&cache.parents).arg(&cache.integrals);
        launch.arg(&mut batch.scratch).arg(&batch.lmax);
        launch.arg(&batch.left.determinants).arg(&batch.nleft);

        let coefficients = batch
            .coefficients
            .as_ref()
            .expect("a contraction has coefficients");
        launch
            .arg(&batch.right.determinants)
            .arg(coefficients)
            .arg(&batch.nright);

        launch
            .arg(&rows.strings)
            .arg(&rows.nalpha)
            .arg(&rows.nstring);
        launch.arg(&rows.slots).arg(&mut rows.factors);
        launch.arg(&shift).arg(&mut y);

        unsafe { launch.launch(batch.config) }?;

        // Return the rows to the caller's order.
        Ok(left.unsort(download(stream, &y)?, left.local.start))
    }

    /// Fill the row-major packed upper triangle of `F - shift S` in candidate order.
    /// Copy complete row bands into the caller's RAM or memory map. A single-rank solve can
    /// retain the full allocation on the device after copying the final band.
    /// # Arguments:
    /// - `data`: Shared NOCI data with Wick intermediates and the determinant space.
    /// - `candidates`: Candidate determinants in the order of the packed matrix.
    /// - `shift`: Energy multiplying the overlap matrix.
    /// - `output`: Packed upper triangle in host storage.
    /// - `retain`: Keep the matrix resident for subsequent products if it fits.
    /// # Returns:
    /// - The retained matrix when available, or a driver error if the banded build failed.
    /// # Errors:
    /// - The packed length is inconsistent or a device operation fails.
    pub(crate) fn fill_packed_fock(
        &self,
        data: &NOCIData<'_, T>,
        candidates: &[NOCIIndex],
        shift: f64,
        output: &mut [T],
        retain: bool,
    ) -> Result<Option<CudaSlice<T::Device>>, DriverError> {
        let n = candidates.len();
        if output.len() != packed_upper_row(n, n) {
            return Err(DriverError(CUresult::CUDA_ERROR_INVALID_VALUE));
        }
        if n == 0 {
            return Ok(None);
        }

        let stream = &self.device.stream;
        let wicks = data
            .device
            .expect("GPU Fock rows need the GPU copy of the Wick intermediates");
        let nref = wicks.nref as u64;
        let determinants = candidates
            .iter()
            .map(|&i| DeviceDeterminant::new(data.space, i))
            .collect::<Vec<_>>();
        let determinants = stream.clone_htod(&determinants)?;

        let lmax = (2 * max_spin_rank(data, candidates)).max(1);
        let config = row_config(&self.device, n);
        let blocks = config.grid_dim.0 as usize;
        let mut scratch = stream.alloc_zeros::<T::Device>(row_scratch_len(lmax, blocks))?;
        let mut rows = DeviceSpinRows::new(&self.device, data, candidates, 0..n, blocks, 2)?;

        // Allow at least one full row. Only its written prefix is copied for each band.
        let capacity = (PACKEDFOCKBANDBYTES / size_of::<T::Device>())
            .max(n)
            .min(output.len());
        // SAFETY: each kernel writes every entry in its band before the copy or any product.
        let full = if retain {
            unsafe { stream.alloc::<T::Device>(output.len()) }.ok()
        } else {
            None
        };
        let mut packed = match full {
            Some(matrix) => matrix,
            None => unsafe { stream.alloc::<T::Device>(capacity) }?,
        };
        let resident = retain && packed.len() == output.len();
        let mut staging = vec![T::zero().to_device(); capacity];
        let ndevice = n as u64;
        let lmax = lmax as u64;
        let mut first = 0;
        while first < n {
            let start = packed_upper_row(n, first);
            let mut end = first + 1;
            while end < n && packed_upper_row(n, end + 1) - start <= capacity {
                end += 1;
            }
            let stop = packed_upper_row(n, end);
            let (first_row, end_row) = (first as u64, end as u64);

            let offset = if resident { start } else { 0 };
            let mut band = packed.slice_mut(offset..offset + (stop - start));
            let mut launch = stream.launch_builder(&self.build_packed_fock);
            launch.arg(&wicks.pairs).arg(&wicks.combinations);
            launch.arg(&nref).arg(&wicks.slab);

            let cache = self
                .fock_mocache
                .as_ref()
                .expect("Fock rows require Fock matrices");
            launch.arg(&cache.parents).arg(&cache.integrals);
            launch.arg(&mut scratch).arg(&lmax);
            launch.arg(&determinants).arg(&ndevice);
            launch.arg(&first_row).arg(&end_row);
            launch
                .arg(&rows.strings)
                .arg(&rows.nalpha)
                .arg(&rows.nstring);
            launch.arg(&rows.slots).arg(&mut rows.factors);
            launch.arg(&shift).arg(&mut band);
            unsafe { launch.launch(config) }?;

            let values = &mut staging[..stop - start];
            stream.memcpy_dtoh(&band, values)?;
            stream.synchronize()?;
            for (dst, &value) in output[start..stop].iter_mut().zip(values.iter()) {
                *dst = T::from_device(value);
            }
            first = end;
        }

        Ok(resident.then_some(packed))
    }

    /// Contract Hamiltonian and overlap rows, `v_l = \sum_r H_{lr} c_r` and
    /// `s_l = \sum_r S_{lr} c_r`, over the GPU-evaluated reference pairs, the counterpart of
    /// `contract_noci_rows` with `HamiltonianOverlap`.
    /// # Arguments:
    /// - `self`: GPU rows.
    /// - `data`: Shared NOCI data holding the determinant space and the nuclear repulsion.
    /// - `left`: Row determinants.
    /// - `right`: Column determinants, the order of `c`.
    /// - `c`: Coefficients of the column determinants.
    /// # Returns:
    /// - `Result<(Vec<T>, Vec<T>), DriverError>`: Contracted Hamiltonian and overlap rows in the
    ///   order of `left`.
    /// # Errors:
    /// - The joint product or a transfer of either result fails.
    pub(crate) fn contract_noci_rows_hamiltonian_overlap(
        &self,
        data: &NOCIData<'_, T>,
        left: &DeviceNOCISpace,
        right: &DeviceNOCISpace,
        c: &Array1<T>,
    ) -> Result<(Vec<T>, Vec<T>), DriverError> {
        if left.local.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        let stream = &self.device.stream;

        // The sorted determinants and coefficients, and both rows.
        let mut batch = DeviceRowBatch::new(
            &self.device,
            left,
            right,
            Some(c),
            left.local.len().div_ceil((THREADS / WARP) as usize),
        )?;
        let mut v = stream.alloc_zeros::<T::Device>(left.local.len())?;
        let mut s = stream.alloc_zeros::<T::Device>(left.local.len())?;

        let wicks = data
            .device
            .expect("GPU rows need the GPU copy of the Wick intermediates");
        let nref = wicks.nref as u64;
        let enuc = data.ao.enuc;

        // `v_l = \sum_r H_{lr} c_r` and `s_l = \sum_r S_{lr} c_r` over the sorted bras, with the
        // nuclear repulsion in `H_{lr}`.
        let mut launch = stream.launch_builder(&self.contract_hamiltonian);
        launch.arg(&wicks.pairs).arg(&wicks.combinations);
        launch.arg(&nref).arg(&wicks.slab);
        let cache = data
            .device_mocache
            .expect("Hamiltonian rows require MO integrals");
        launch.arg(&cache.parents).arg(&cache.integrals);
        launch.arg(&mut batch.scratch).arg(&batch.lmax);
        launch.arg(&batch.left.determinants).arg(&batch.nleft);

        let coefficients = batch
            .coefficients
            .as_ref()
            .expect("a contraction has coefficients");
        launch
            .arg(&batch.right.determinants)
            .arg(coefficients)
            .arg(&batch.nright);
        launch.arg(&enuc).arg(&mut v).arg(&mut s);

        unsafe { launch.launch(batch.config) }?;

        // Return both rows to the caller's order.
        Ok((
            left.unsort(download(stream, &v)?, left.local.start),
            left.unsort(download(stream, &s)?, left.local.start),
        ))
    }

    /// Hamiltonian and overlap elements of a block of determinant pairs, the counterpart of
    /// `build_noci_hs` before its scatter: `H_{lr}` and `S_{lr}` of every bra row and ket column,
    /// or for a symmetric block only those on and above the diagonal, the rest zero.
    /// # Arguments:
    /// - `self`: GPU rows.
    /// - `data`: Shared NOCI data holding the determinant space and the nuclear repulsion.
    /// - `left`: Row determinants.
    /// - `right`: Column determinants.
    /// - `symmetric`: Whether only the pairs on and above the diagonal are evaluated.
    /// # Returns:
    /// - `Result<(Array2<T>, Array2<T>), DriverError>`: Hamiltonian and overlap blocks in the order
    ///   of `left` and `right`.
    /// # Errors:
    /// - Construction or transfer of the Hamiltonian or overlap block fails.
    pub(crate) fn build_noci_hs(
        &self,
        data: &NOCIData<'_, T>,
        left: &[NOCIIndex],
        right: &[NOCIIndex],
        symmetric: bool,
    ) -> Result<(Array2<T>, Array2<T>), DriverError> {
        // An empty block has nothing to evaluate.
        let (nl, nr) = (left.len(), right.len());
        if nl == 0 || nr == 0 {
            let zero = T::from_real(0.0);
            return Ok((
                Array2::from_elem((nl, nr), zero),
                Array2::from_elem((nl, nr), zero),
            ));
        }

        let stream = &self.device.stream;
        // Sort each distinct subset once. A square block can share the determinant records.
        let bras = DeviceNOCISpace::new(stream, data.space, left)?;
        let kets = if std::ptr::eq(left, right) {
            None
        } else {
            Some(DeviceNOCISpace::new(stream, data.space, right)?)
        };

        // One thread per determinant pair. Size the scratch once for this grid.
        let blocks = (nl * nr).div_ceil(THREADS as usize);
        let mut batch = DeviceRowBatch::<T>::new(
            &self.device,
            &bras,
            kets.as_ref().unwrap_or(&bras),
            None,
            blocks,
        )?;

        // The kernel adds the nuclear repulsion times the overlap and can skip the lower triangle.

        let wicks = data
            .device
            .expect("GPU blocks need the GPU copy of the Wick intermediates");
        let nref = wicks.nref as u64;
        let enuc = data.ao.enuc;
        let symmetric = i32::from(symmetric);

        // The caller's position of each sorted bra and ket, where the kernel writes its elements.
        let position = |order: &[usize]| order.iter().map(|&k| k as u64).collect::<Vec<u64>>();
        let rows = stream.clone_htod(&position(&batch.left.order))?;
        let columns = stream.clone_htod(&position(&batch.right.order))?;

        // Row-major blocks `H_{lr}` and `S_{lr}` in the caller's order.
        let mut h = stream.alloc_zeros::<T::Device>(nl * nr)?;
        let mut s = stream.alloc_zeros::<T::Device>(nl * nr)?;

        // `H_{lr}` and `S_{lr}` of every pair, or of those on and above the diagonal for a
        // symmetric block, written at the caller's positions.
        let mut launch = stream.launch_builder(&self.build_hamiltonian);
        launch.arg(&wicks.pairs).arg(&wicks.combinations);
        launch.arg(&nref).arg(&wicks.slab);
        let cache = data
            .device_mocache
            .expect("Hamiltonian blocks require MO integrals");
        launch.arg(&cache.parents).arg(&cache.integrals);
        launch.arg(&mut batch.scratch).arg(&batch.lmax);
        launch
            .arg(&batch.left.determinants)
            .arg(&rows)
            .arg(&batch.nleft);
        launch
            .arg(&batch.right.determinants)
            .arg(&columns)
            .arg(&batch.nright);
        launch.arg(&symmetric).arg(&enuc).arg(&mut h).arg(&mut s);

        unsafe { launch.launch(batch.config) }?;

        // Download both blocks.
        let h = Array2::from_shape_vec((nl, nr), download(stream, &h)?)
            .expect("block has one element per pair");
        let s = Array2::from_shape_vec((nl, nr), download(stream, &s)?)
            .expect("block has one element per pair");

        Ok((h, s))
    }
}

impl<'a, T: NOCIScalar> DeviceRowBatch<'a, T> {
    /// Gather ket coefficients and size the grid from the two precomputed ranks.
    /// # Arguments:
    /// - `device`: GPU of the call.
    /// - `left`: Sorted bra determinants.
    /// - `right`: Sorted ket determinants.
    /// - `c`: Ket coefficients in vector order, for a contraction.
    /// - `blocks`: Blocks needed to cover all rows or pairs in one pass.
    /// # Returns
    /// - `Self`: The row buffers for this call.
    /// # Errors
    /// - If allocation or upload fails.
    fn new(
        device: &Device,
        left: &'a DeviceNOCISpace,
        right: &'a DeviceNOCISpace,
        c: Option<&Array1<T>>,
        blocks: usize,
    ) -> Result<Self, DriverError> {
        let stream = &device.stream;
        let lmax = (left.rank + right.rank).max(1);
        let coefficients = c.map(|c| right.order.iter().map(|&k| c[k]).collect::<Vec<T>>());

        // `11 L^2 + 2 L` entries for every thread of the grid, as `wick_scratch` in
        // `elements/nonorthogonalwicks/gpu/scratch.cuh` lays them out.
        let config = row_config(device, blocks);
        let size = row_scratch_len(lmax, config.grid_dim.0 as usize);

        Ok(Self {
            left,
            right,
            coefficients: coefficients
                .map(|coefficients| upload(stream, &coefficients))
                .transpose()?,
            scratch: stream.alloc_zeros(size)?,
            lmax: lmax as u64,
            nleft: left.local.len() as u64,
            nright: right.order.len() as u64,
            config,
        })
    }
}

impl<T: NOCIScalar> DeviceSpinRows<T> {
    /// Collect the distinct ket spin strings of one call, the alpha ones first, and each ket's
    /// positions among them, with a zeroed overlap and Fock factor row per block.
    /// # Arguments:
    /// - `device`: GPU of the call.
    /// - `data`: Shared NOCI data holding the determinant space.
    /// - `right`: Column determinants in the caller's order.
    /// - `order`: Positions in `right` in the order the kernel reads the kets.
    /// - `blocks`: Number of blocks taking bra rows.
    /// - `components`: One for overlap, two for overlap and Fock factors.
    /// # Returns:
    /// - `Result<DeviceSpinRows<T>, DriverError>`: The spin strings and factor rows on the GPU.
    /// # Errors:
    /// - Allocation or transfer of the device data fails.
    fn new(
        device: &Device,
        data: &NOCIData<'_, T>,
        right: &[NOCIIndex],
        order: impl IntoIterator<Item = usize>,
        blocks: usize,
        components: usize,
    ) -> Result<Self, DriverError> {
        let stream = &device.stream;

        // Within one parent a spin string is identified by its occupation; index each distinct one
        // the first time a ket shows it.
        let mut strings = [Vec::new(), Vec::new()];
        let mut seen: [FastMap<(usize, Bits), u64>; 2] = Default::default();
        let mut slots = Vec::with_capacity(2 * right.len());

        for k in order {
            let index = right[k];
            let parent = data.space.parent(index);
            for (s, string) in [data.space.alpha(index), data.space.beta(index)]
                .into_iter()
                .enumerate()
            {
                let slot = *seen[s]
                    .entry((parent, string.occupation))
                    .or_insert_with(|| {
                        strings[s].push(DeviceSpinString::new(
                            string.occupation,
                            &string.data,
                            parent,
                        ));
                        strings[s].len() as u64 - 1
                    });
                slots.push(slot);
            }
        }

        // Beta positions follow the alpha strings.
        let nalpha = strings[0].len() as u64;
        for slot in slots.iter_mut().skip(1).step_by(2) {
            *slot += nalpha;
        }

        // Alpha strings then beta strings in one array.
        let [alpha, beta] = strings;
        let strings = [alpha, beta].concat();
        let nstring = strings.len() as u64;

        // One factor row of `S` and `F` per string for every block of the grid.
        Ok(Self {
            strings: stream.clone_htod(&strings)?,
            nalpha,
            nstring,
            slots: stream.clone_htod(&slots)?,
            factors: stream.alloc_zeros(components * strings.len().max(1) * blocks)?,
        })
    }
}

/// Largest excitation rank of any spin string in the determinant list.
/// # Arguments:
/// - `data`: Shared NOCI data holding the determinant space.
/// - `indices`: Determinants whose spin ranks bound the contraction order.
/// # Returns:
/// - `usize`: Maximum alpha or beta rank, or zero for an empty list.
fn max_spin_rank<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    indices: &[NOCIIndex],
) -> usize {
    indices
        .iter()
        .map(|&i| {
            let (alpha, beta) = (&data.space.alpha(i).data, &data.space.beta(i).data);
            usize::from(alpha.cache.rank.max(beta.cache.rank))
        })
        .max()
        .unwrap_or(0)
}

/// Configure a fixed-stride row grid with a few blocks per multiprocessor.
/// # Arguments:
/// - `device`: GPU of the call.
/// - `rows`: Number of bra rows.
/// # Returns:
/// - `LaunchConfig`: Grid and block geometry.
fn row_config(
    device: &Device,
    rows: usize,
) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (rows.min(BLOCKS * device.sms).max(1) as u32, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Length of the interleaved Wick scratch for a row grid.
/// # Arguments:
/// - `lmax`: Largest contraction order of either spin.
/// - `blocks`: Number of blocks in the grid.
/// # Returns:
/// - `usize`: Scratch length in chemistry scalars.
fn row_scratch_len(
    lmax: usize,
    blocks: usize,
) -> usize {
    (11 * lmax * lmax + 2 * lmax) * blocks * THREADS as usize
}
