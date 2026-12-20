// noci/matrix/device.rs
//! `DeviceNOCIRows`, the GPU counterpart of `contract_noci_rows` in `matrix.rs` for the generalised
//! Fock and the fused Hamiltonian and overlap, and of `build_noci_hs` for the Hamiltonian and
//! overlap blocks, with its kernels in `device.cu`. It contracts `y_l = \sum_r O_{lr} c_r`, or
//! forms `H_{lr}` and `S_{lr}`, over the determinant pairs of the reference pairs `DeviceWicks`
//! holds and the same-parent pairs of every orthonormal parent. Hamiltonian rows borrow
//! the geometry's device integrals. Fock rows only upload the current root's Fock matrices.

// External crate imports.
use cudarc::driver::{CudaFunction, CudaSlice, DriverError, LaunchConfig, PushKernelArg};
use ndarray::{Array1, Array2};

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{Bits, DeviceNOCISpace, DeviceSpinString, NOCIIndex};
use crate::elements::{DeviceOrthogonal, FockData, NOCIData};
use crate::gpu::{Device, Fatbins, download, fatbins, upload};
use crate::hash::FastMap;

/// Kernels of `device.cu`, compiled by `build/build.rs`.
const KERNELS: Fatbins = fatbins!("noci/matrix/device");

/// Threads per block, matching `THREADS` in `device.cu`.
const THREADS: u32 = 128;

/// Resident blocks per streaming multiprocessor the row grid aims for.
const BLOCKS: usize = 4;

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
    /// Kernel `contract_hamiltonian_overlap_rows`.
    contract_hamiltonian: CudaFunction,
    /// Kernel `build_hamiltonian_overlap_block`.
    build_hamiltonian: CudaFunction,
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
        if left.order.is_empty() {
            return Ok(Vec::new());
        }

        let stream = &self.device.stream;

        // The sorted determinants and coefficients, the distinct ket spin strings and the rows.
        let mut batch = DeviceRowBatch::new(&self.device, left, right, Some(c))?;
        let mut rows = DeviceSpinRows::new(&self.device, data, indices, &batch)?;
        let mut y = stream.alloc_zeros::<T::Device>(left.order.len())?;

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
        Ok(batch.left.unsort(download(stream, &y)?))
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
        if left.order.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        let stream = &self.device.stream;

        // The sorted determinants and coefficients, and both rows.
        let mut batch = DeviceRowBatch::new(&self.device, left, right, Some(c))?;
        let mut v = stream.alloc_zeros::<T::Device>(left.order.len())?;
        let mut s = stream.alloc_zeros::<T::Device>(left.order.len())?;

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
            batch.left.unsort(download(stream, &v)?),
            batch.left.unsort(download(stream, &s)?),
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
        let bras = DeviceNOCISpace::new(stream, data.space, left)?;
        let kets = if std::ptr::eq(left, right) {
            None
        } else {
            Some(DeviceNOCISpace::new(stream, data.space, right)?)
        };
        let mut batch =
            DeviceRowBatch::<T>::new(&self.device, &bras, kets.as_ref().unwrap_or(&bras), None)?;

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

        // Pairs rather than rows share the grid, so it fills the GPU whatever the number of rows.
        let config = LaunchConfig {
            grid_dim: ((BLOCKS * self.device.sms) as u32, 1, 1),
            ..batch.config
        };

        // Grow the scratch to `11 L^2 + 2 L` entries for every thread of the larger grid.
        let size = (11 * batch.lmax * batch.lmax + 2 * batch.lmax) as usize
            * config.grid_dim.0 as usize
            * THREADS as usize;
        if size > batch.scratch.len() {
            batch.scratch = stream.alloc_zeros(size)?;
        }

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
        unsafe { launch.launch(config) }?;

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
    /// # Returns
    /// - `Self`: The row buffers for this call.
    /// # Errors
    /// - If allocation or upload fails.
    fn new(
        device: &Device,
        left: &'a DeviceNOCISpace,
        right: &'a DeviceNOCISpace,
        c: Option<&Array1<T>>,
    ) -> Result<Self, DriverError> {
        let stream = &device.stream;
        let lmax = (left.rank + right.rank).max(1);
        let coefficients = c.map(|c| right.order.iter().map(|&k| c[k]).collect::<Vec<T>>());

        // `11 L^2 + 2 L` entries for every thread of the grid, as `wick_scratch` in
        // `elements/nonorthogonalwicks/eval/device.cuh` lays them out.
        let blocks = left.order.len().min(BLOCKS * device.sms).max(1);
        let size = (11 * lmax * lmax + 2 * lmax) * blocks * THREADS as usize;

        Ok(Self {
            left,
            right,
            coefficients: coefficients
                .map(|coefficients| upload(stream, &coefficients))
                .transpose()?,
            scratch: stream.alloc_zeros(size)?,
            lmax: lmax as u64,
            nleft: left.order.len() as u64,
            nright: right.order.len() as u64,
            config: LaunchConfig {
                grid_dim: (blocks as u32, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
        })
    }
}

impl<T: NOCIScalar> DeviceSpinRows<T> {
    /// Collect the distinct ket spin strings of one call, the alpha ones first, and each sorted
    /// ket's positions among them, with a zeroed overlap and Fock factor row per block.
    /// # Arguments:
    /// - `device`: GPU of the call.
    /// - `data`: Shared NOCI data holding the determinant space.
    /// - `right`: Column determinants in the caller's order.
    /// - `batch`: The call's sorted determinants and grid.
    /// # Returns:
    /// - `Result<DeviceSpinRows<T>, DriverError>`: The spin strings and factor rows on the GPU.
    /// # Errors:
    /// - Allocation or transfer of the device data fails.
    fn new(
        device: &Device,
        data: &NOCIData<'_, T>,
        right: &[NOCIIndex],
        batch: &DeviceRowBatch<'_, T>,
    ) -> Result<Self, DriverError> {
        let stream = &device.stream;

        // Within one parent a spin string is identified by its occupation; index each distinct one
        // the first time a sorted ket shows it.
        let mut strings = [Vec::new(), Vec::new()];
        let mut seen: [FastMap<(usize, Bits), u64>; 2] = Default::default();
        let mut slots = Vec::with_capacity(2 * right.len());

        for &k in &batch.right.order {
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
        let blocks = batch.config.grid_dim.0 as usize;

        Ok(Self {
            strings: stream.clone_htod(&strings)?,
            nalpha,
            nstring,
            slots: stream.clone_htod(&slots)?,
            factors: stream.alloc_zeros(2 * strings.len().max(1) * blocks)?,
        })
    }
}
