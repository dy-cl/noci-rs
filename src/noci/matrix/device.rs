// noci/matrix/device.rs
//! `DeviceNOCIRows`, the GPU counterpart of `contract_noci_rows` in `matrix.rs` for the generalised
//! Fock and the fused Hamiltonian and overlap, and of `build_noci_hs` for the Hamiltonian and
//! overlap blocks, with its kernels in `device.cu`. It contracts `y_l = \sum_r O_{lr} c_r`, or
//! forms `H_{lr}` and `S_{lr}`, over the determinant pairs of the reference pairs `DeviceWicks`
//! holds and the same-parent pairs of every orthonormal parent `DeviceOrthogonal` holds. `fock` and
//! `hamiltonian` tell `contract_noci_rows` which reference pairs to leave out for each operator, so
//! the host and GPU rows add up to the whole contraction. Coefficients, intermediates and rows keep
//! the chemistry scalar `T`.

// External crate imports.
use cudarc::driver::{CudaFunction, CudaSlice, DriverError, LaunchConfig, PushKernelArg};
use ndarray::{Array1, Array2};

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{Bits, DeviceDeterminant, DeviceSpinString, NOCIIndex};
use crate::elements::nonorthogonalwicks::DeviceWicks;
use crate::elements::{DeviceOrthogonal, FockData, NOCIData, Overlap, PairOperator};
use crate::gpu::{Device, Fatbins, download, fatbins, threads, upload};
use crate::hash::FastMap;

// Parent/sibling imports.
use super::packed_upper_row;

/// Kernels of `device.cu`, compiled by `build/build.rs`.
const KERNELS: Fatbins = fatbins!("noci/matrix/device");

/// Threads per block, matching `THREADS` in `device.cu`.
const THREADS: u32 = 128;

/// Resident blocks per streaming multiprocessor the row grid aims for.
const BLOCKS: usize = 4;

/// Target transfer size for a band of the packed candidate matrix.
const PACKED_FOCK_BAND_BYTES: usize = 16 * 1024 * 1024;

/// One call's determinants, coefficients, scratch and launch configuration on the GPU. Bras and
/// kets are sorted by parent and then by their alpha and beta excitation ranks, so neighbouring
/// threads evaluate pairs of the same kind and size, and the blocks taking rows in a stride share
/// the expensive rows evenly.
struct DeviceRowBatch<T: NOCIScalar> {
    /// Position in the caller's rows of each sorted bra.
    rows: Vec<usize>,
    /// Position in the caller's columns of each sorted ket.
    columns: Vec<usize>,
    /// Bra determinants, sorted.
    bras: CudaSlice<DeviceDeterminant>,
    /// Ket determinants, sorted.
    kets: CudaSlice<DeviceDeterminant>,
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
    /// Slater-Condon integrals of the orthonormal parents.
    orthogonal: DeviceOrthogonal<T>,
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
    device: Device,
    wicks: &'a DeviceWicks<T>,
    contract: CudaFunction,
    sum: CudaFunction,
    determinants: CudaSlice<DeviceDeterminant>,
    orthogonal: CudaSlice<u8>,
    rows: DeviceSpinRows<T>,
    scratch: CudaSlice<T::Device>,
    partial: CudaSlice<R::Device>,
    result: CudaSlice<R::Device>,
    config: LaunchConfig,
    lmax: u64,
    first: u64,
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
            sum: module.load_function("sum_overlap_rows")?,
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
    /// Copy the orthogonal integrals, of the current generalised Fock when given, to this rank's
    /// GPU and load the kernels. Returns `None` when the Wick intermediates have no GPU copy.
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

        Some(Self::upload(data, fock))
    }

    /// Open this rank's GPU, copy the orthogonal integrals and load the kernels.
    /// # Arguments:
    /// - `data`: Shared NOCI data with the GPU copy of the Wick intermediates.
    /// - `fock`: Current generalised-Fock data, for the Fock rows.
    /// # Returns:
    /// - `Result<DeviceNOCIRows, DriverError>`: The GPU rows.
    fn upload(
        data: &NOCIData<'_, T>,
        fock: Option<&FockData<'_, T>>,
    ) -> Result<Self, DriverError> {
        let device = Device::new()?;
        let orthogonal = DeviceOrthogonal::new(&device.stream, data, fock)?;

        // Rows keep the chemistry scalar, so the kernels are those of `(T, T)`.
        let module = device.load(KERNELS.select::<T, T>())?;

        Ok(Self {
            contract_fock: module.load_function("contract_fock_rows")?,
            build_packed_fock: module.load_function("build_packed_fock_rows")?,
            contract_hamiltonian: module.load_function("contract_hamiltonian_overlap_rows")?,
            build_hamiltonian: module.load_function("build_hamiltonian_overlap_block")?,
            device,
            orthogonal,
        })
    }

    /// Contract generalised-Fock rows, `y_l = \sum_r (F_{lr} - shift S_{lr}) c_r`, over the
    /// GPU-evaluated reference pairs, the counterpart of `contract_noci_rows` with `Fock`.
    /// # Arguments:
    /// - `self`: GPU rows.
    /// - `data`: Shared NOCI data holding the determinant space.
    /// - `left`: Row determinants.
    /// - `right`: Column determinants, the order of `c`.
    /// - `c`: Coefficients of the column determinants.
    /// - `shift`: Overlap shift of the Fock operator.
    /// # Returns:
    /// - `Result<Vec<T>, DriverError>`: Contracted rows in the order of `left`.
    pub(crate) fn contract_noci_rows_fock(
        &self,
        data: &NOCIData<'_, T>,
        left: &[NOCIIndex],
        right: &[NOCIIndex],
        c: &Array1<T>,
        shift: f64,
    ) -> Result<Vec<T>, DriverError> {
        if left.is_empty() {
            return Ok(Vec::new());
        }

        let stream = &self.device.stream;

        // The sorted determinants and coefficients, the distinct ket spin strings and the rows.
        let mut batch = DeviceRowBatch::new(&self.device, data, (left, right), Some(c))?;
        let mut rows = DeviceSpinRows::new(
            &self.device,
            data,
            right,
            batch.columns.iter().copied(),
            batch.config.grid_dim.0 as usize,
            2,
        )?;
        let mut y = stream.alloc_zeros::<T::Device>(left.len())?;

        let wicks = data
            .device
            .expect("GPU rows need the GPU copy of the Wick intermediates");
        let nref = wicks.nref as u64;

        // `y_l = \sum_r (F_{lr} - shift S_{lr}) c_r` over the sorted bras, the spin-string
        // factors of each bra held one row per block.
        let mut launch = stream.launch_builder(&self.contract_fock);
        launch.arg(&wicks.pairs).arg(&wicks.combinations);
        launch.arg(&nref).arg(&wicks.slab);
        launch
            .arg(&self.orthogonal.parents)
            .arg(&self.orthogonal.integrals);
        launch.arg(&mut batch.scratch).arg(&batch.lmax);
        launch.arg(&batch.bras).arg(&batch.nleft);
        let coefficients = batch
            .coefficients
            .as_ref()
            .expect("a contraction has coefficients");
        launch.arg(&batch.kets).arg(coefficients).arg(&batch.nright);
        launch
            .arg(&rows.strings)
            .arg(&rows.nalpha)
            .arg(&rows.nstring);
        launch.arg(&rows.slots).arg(&mut rows.factors);
        launch.arg(&shift).arg(&mut y);
        unsafe { launch.launch(batch.config) }?;

        // Return the rows to the caller's order.
        Ok(batch.unsort(download(stream, &y)?))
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
    pub(crate) fn fill_packed_fock(
        &self,
        data: &NOCIData<'_, T>,
        candidates: &[NOCIIndex],
        shift: f64,
        output: &mut [T],
        retain: bool,
    ) -> Result<Option<CudaSlice<T::Device>>, DriverError> {
        let n = candidates.len();
        assert_eq!(output.len(), packed_upper_row(n, n));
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
        let capacity = (PACKED_FOCK_BAND_BYTES / size_of::<T::Device>())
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
            launch
                .arg(&self.orthogonal.parents)
                .arg(&self.orthogonal.integrals);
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
    pub(crate) fn contract_noci_rows_hamiltonian_overlap(
        &self,
        data: &NOCIData<'_, T>,
        left: &[NOCIIndex],
        right: &[NOCIIndex],
        c: &Array1<T>,
    ) -> Result<(Vec<T>, Vec<T>), DriverError> {
        if left.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        let stream = &self.device.stream;

        // The sorted determinants and coefficients, and both rows.
        let mut batch = DeviceRowBatch::new(&self.device, data, (left, right), Some(c))?;
        let mut v = stream.alloc_zeros::<T::Device>(left.len())?;
        let mut s = stream.alloc_zeros::<T::Device>(left.len())?;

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
        launch
            .arg(&self.orthogonal.parents)
            .arg(&self.orthogonal.integrals);
        launch.arg(&mut batch.scratch).arg(&batch.lmax);
        launch.arg(&batch.bras).arg(&batch.nleft);
        let coefficients = batch
            .coefficients
            .as_ref()
            .expect("a contraction has coefficients");
        launch.arg(&batch.kets).arg(coefficients).arg(&batch.nright);
        launch.arg(&enuc).arg(&mut v).arg(&mut s);
        unsafe { launch.launch(batch.config) }?;

        // Return both rows to the caller's order.
        Ok((
            batch.unsort(download(stream, &v)?),
            batch.unsort(download(stream, &s)?),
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
        let mut batch = DeviceRowBatch::new(&self.device, data, (left, right), None)?;

        let wicks = data
            .device
            .expect("GPU blocks need the GPU copy of the Wick intermediates");
        let nref = wicks.nref as u64;
        let enuc = data.ao.enuc;
        let symmetric = i32::from(symmetric);

        // The caller's position of each sorted bra and ket, where the kernel writes its elements.
        let position = |order: &[usize]| order.iter().map(|&k| k as u64).collect::<Vec<u64>>();
        let rows = stream.clone_htod(&position(&batch.rows))?;
        let columns = stream.clone_htod(&position(&batch.columns))?;

        // Row-major blocks `H_{lr}` and `S_{lr}` in the caller's order.
        let mut h = stream.alloc_zeros::<T::Device>(nl * nr)?;
        let mut s = stream.alloc_zeros::<T::Device>(nl * nr)?;

        // Pairs rather than rows share the grid, so it fills the GPU whatever the number of rows.
        let config = LaunchConfig {
            grid_dim: ((BLOCKS * self.device.sms) as u32, 1, 1),
            ..batch.config
        };

        // Grow the scratch to `11 L^2 + 2 L` entries for every thread of the larger grid.
        let size = row_scratch_len(batch.lmax as usize, config.grid_dim.0 as usize);
        if size > batch.scratch.len() {
            batch.scratch = stream.alloc_zeros(size)?;
        }

        // `H_{lr}` and `S_{lr}` of every pair, or of those on and above the diagonal for a
        // symmetric block, written at the caller's positions.
        let mut launch = stream.launch_builder(&self.build_hamiltonian);
        launch.arg(&wicks.pairs).arg(&wicks.combinations);
        launch.arg(&nref).arg(&wicks.slab);
        launch
            .arg(&self.orthogonal.parents)
            .arg(&self.orthogonal.integrals);
        launch.arg(&mut batch.scratch).arg(&batch.lmax);
        launch.arg(&batch.bras).arg(&rows).arg(&batch.nleft);
        launch.arg(&batch.kets).arg(&columns).arg(&batch.nright);
        launch.arg(&symmetric).arg(&enuc).arg(&mut h).arg(&mut s);
        unsafe { launch.launch(config) }?;

        // Download both blocks.
        let h = Array2::from_shape_vec((nl, nr), download(stream, &h)?)
            .expect("block has one element per pair");
        let s = Array2::from_shape_vec((nl, nr), download(stream, &s)?)
            .expect("block has one element per pair");

        Ok((h, s))
    }
}

impl<T: NOCIScalar> DeviceRowBatch<T> {
    /// Copy one call's determinants and coefficients to the GPU and size its grid and scratch.
    /// The grid holds a few blocks per multiprocessor, each taking rows in a fixed stride, so the
    /// scratch scales with the resident threads rather than with the rows.
    /// # Arguments:
    /// - `device`: GPU of the call.
    /// - `data`: Shared NOCI data holding the determinant space.
    /// - `determinants`: Row and column determinants.
    /// - `c`: Coefficients of the column determinants, for a contraction.
    /// # Returns:
    /// - `Result<DeviceRowBatch<T>, DriverError>`: The call's data on the GPU.
    fn new(
        device: &Device,
        data: &NOCIData<'_, T>,
        determinants: (&[NOCIIndex], &[NOCIIndex]),
        c: Option<&Array1<T>>,
    ) -> Result<Self, DriverError> {
        let (left, right) = determinants;
        let stream = &device.stream;

        // Each determinant's parent and alpha and beta excitation ranks, the sort key of its kind
        // and size, and its order under that key.
        let key = |i: NOCIIndex| {
            let (alpha, beta) = (&data.space.alpha(i).data, &data.space.beta(i).data);
            (
                data.space.parent(i),
                usize::from(alpha.cache.rank),
                usize::from(beta.cache.rank),
            )
        };

        let sorted = |indices: &[NOCIIndex]| {
            let mut order = (0..indices.len()).collect::<Vec<usize>>();
            order.sort_by_key(|&k| key(indices[k]));
            order
        };
        let (rows, columns) = (sorted(left), sorted(right));

        // Each side's largest spin rank bounds the combined contraction order.
        let lmax = (max_spin_rank(data, left) + max_spin_rank(data, right)).max(1);

        // Bras, kets and ket coefficients in sorted order.
        let bras = rows
            .iter()
            .map(|&k| DeviceDeterminant::new(data.space, left[k]))
            .collect::<Vec<_>>();
        let kets = columns
            .iter()
            .map(|&k| DeviceDeterminant::new(data.space, right[k]))
            .collect::<Vec<_>>();
        let coefficients = c.map(|c| columns.iter().map(|&k| c[k]).collect::<Vec<T>>());

        // `11 L^2 + 2 L` entries for every thread of the grid, as `wick_scratch` in
        // `elements/nonorthogonalwicks/eval/device.cuh` lays them out.
        let config = row_config(device, left.len());
        let size = row_scratch_len(lmax, config.grid_dim.0 as usize);

        Ok(Self {
            rows,
            columns,
            bras: stream.clone_htod(&bras)?,
            kets: stream.clone_htod(&kets)?,
            coefficients: coefficients
                .map(|coefficients| upload(stream, &coefficients))
                .transpose()?,
            scratch: stream.alloc_zeros(size)?,
            lmax: lmax as u64,
            nleft: left.len() as u64,
            nright: right.len() as u64,
            config,
        })
    }

    /// Return rows contracted in sorted order to the caller's order.
    /// # Arguments:
    /// - `self`: The call's data.
    /// - `sorted`: One value per sorted bra.
    /// # Returns:
    /// - `Vec<T>`: The values in the order of the caller's rows.
    fn unsort(
        &self,
        sorted: Vec<T>,
    ) -> Vec<T> {
        // Scatter each sorted value to its bra's caller position.
        let mut values = vec![T::from_real(0.0); sorted.len()];
        for (&row, value) in self.rows.iter().zip(sorted) {
            values[row] = value;
        }

        values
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
