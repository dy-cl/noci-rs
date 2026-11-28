// noci/matrix/device.rs
//! `DeviceNOCIRows`, the GPU counterpart of `contract_noci_rows` in `matrix.rs` for the generalised
//! Fock and the fused Hamiltonian and overlap, with its kernels in `device.cu`. It contracts
//! `y_l = \sum_r O_{lr} c_r` over the determinant pairs of the reference pairs `DeviceWicks` holds
//! and the same-parent pairs of every orthonormal parent `DeviceOrthogonal` holds. `fock` and
//! `hamiltonian` tell `contract_noci_rows` which reference pairs to leave out for each operator, so
//! the host and GPU rows add up to the whole contraction. Real scalars only.

// External crate imports.
use cudarc::driver::{CudaFunction, CudaSlice, DriverError, LaunchConfig, PushKernelArg};
use ndarray::Array1;
use num_complex::Complex64;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{Bits, DeviceDeterminant, DeviceSpinString, NOCIIndex};
use crate::elements::nonorthogonalwicks::DeviceWicks;
use crate::elements::{DeviceOrthogonal, FockData, NOCIData};
use crate::gpu::Device;
use crate::hash::FastMap;

/// Kernels of `device.cu`, compiled by `build/build.rs`.
const KERNELS: &str = include_str!(concat!(env!("OUT_DIR"), "/noci/matrix/device.ptx"));

/// Threads per block, matching `THREADS` in `device.cu`.
const THREADS: u32 = 128;

/// Resident blocks per streaming multiprocessor the row grid aims for.
const BLOCKS: usize = 4;

/// One call's determinants, coefficients, workspace and launch configuration on the GPU. Bras and
/// kets are sorted by parent and then by their alpha and beta excitation ranks, so neighbouring
/// threads evaluate pairs of the same kind and size, and the blocks taking rows in a stride share
/// the expensive rows evenly.
struct DeviceRowBatch {
    /// Position in the caller's rows of each sorted bra.
    rows: Vec<usize>,
    /// Position in the caller's columns of each sorted ket.
    columns: Vec<usize>,
    /// Bra determinants, sorted.
    bras: CudaSlice<DeviceDeterminant>,
    /// Ket determinants, sorted.
    kets: CudaSlice<DeviceDeterminant>,
    /// Coefficients of the sorted ket determinants.
    coefficients: CudaSlice<f64>,
    /// Workspace of every thread of the grid.
    scratch: CudaSlice<f64>,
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
struct DeviceSpinRows {
    /// Distinct ket spin strings, the alpha ones first.
    strings: CudaSlice<DeviceSpinString>,
    /// Number of distinct alpha spin strings.
    nalpha: u64,
    /// Number of distinct spin strings.
    nstring: u64,
    /// Alpha and beta spin-string positions of each sorted ket.
    slots: CudaSlice<u64>,
    /// Overlap and Fock factor of every spin string, one row per block.
    factors: CudaSlice<f64>,
}

/// Row contractions of the GPU-evaluated determinant pairs.
pub(crate) struct DeviceNOCIRows {
    /// GPU and the stream every transfer and launch is issued on.
    device: Device,
    /// Wick intermediates of the GPU-evaluated pairs of distinct references.
    wicks: DeviceWicks,
    /// Slater-Condon integrals of the orthonormal parents.
    orthogonal: DeviceOrthogonal,
    /// Whether the GPU contracts the Fock elements of each ordered reference pair `x * nref + w`.
    pub(crate) fock: Vec<bool>,
    /// Whether the GPU contracts the Hamiltonian and overlap elements of each ordered reference
    /// pair `x * nref + w`.
    pub(crate) hamiltonian: Vec<bool>,
    /// Kernel `contract_fock_rows`.
    contract_fock: CudaFunction,
    /// Kernel `contract_hamiltonian_overlap_rows`.
    contract_hamiltonian: CudaFunction,
}

impl DeviceNOCIRows {
    /// Copy the Wick intermediates and orthogonal integrals of the current generalised Fock to the
    /// first GPU. Returns `None` without Wick intermediates or for complex scalars.
    /// # Arguments:
    /// - `data`: Shared NOCI data with Wick intermediates.
    /// - `fock`: Current generalised-Fock data.
    /// # Returns:
    /// - `Option<Result<DeviceNOCIRows, DriverError>>`: The GPU rows, a driver error, or `None`
    ///   when the contraction stays on the host.
    pub(crate) fn new<T: NOCIScalar>(
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
    ) -> Option<Result<Self, DriverError>> {
        // A real scalar keeps only the real part of `i`.
        let real = T::from_complex(Complex64::i()).im() == 0.0;
        if !(real && data.input.wicks.enabled && data.wicks.is_some()) {
            return None;
        }

        Some(Self::upload(data, fock))
    }

    /// Open the first GPU, copy the intermediates and integrals and load the kernels.
    /// # Arguments:
    /// - `data`: Shared NOCI data with Wick intermediates.
    /// - `fock`: Current generalised-Fock data.
    /// # Returns:
    /// - `Result<DeviceNOCIRows, DriverError>`: The GPU rows.
    fn upload<T: NOCIScalar>(
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
    ) -> Result<Self, DriverError> {
        let device = Device::new(0)?;
        let view = data.wicks.expect("GPU rows need Wick intermediates");
        let wicks = DeviceWicks::new(&device.stream, view)?;
        let orthogonal = DeviceOrthogonal::new(&device.stream, data, fock)?;
        let module = device.load(KERNELS)?;

        // Distinct references through Wick's theorem, one orthonormal parent by Slater-Condon rules.
        let nref = wicks.nref;
        let evaluated = |same: &[bool]| {
            (0..nref * nref)
                .map(|k| wicks.parents[k] || (k / nref == k % nref && same[k / nref]))
                .collect::<Vec<bool>>()
        };

        Ok(Self {
            fock: evaluated(&orthogonal.fock),
            hamiltonian: evaluated(&orthogonal.hamiltonian),
            contract_fock: module.load_function("contract_fock_rows")?,
            contract_hamiltonian: module.load_function("contract_hamiltonian_overlap_rows")?,
            device,
            wicks,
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
    /// - `Result<Vec<f64>, DriverError>`: Contracted rows in the order of `left`.
    pub(crate) fn contract_fock_rows<T: NOCIScalar>(
        &self,
        data: &NOCIData<'_, T>,
        left: &[NOCIIndex],
        right: &[NOCIIndex],
        c: &Array1<T>,
        shift: f64,
    ) -> Result<Vec<f64>, DriverError> {
        if left.is_empty() {
            return Ok(Vec::new());
        }

        let stream = &self.device.stream;
        let mut batch = DeviceRowBatch::new(&self.device, data, (left, right), c)?;
        let mut rows = DeviceSpinRows::new(&self.device, data, right, &batch)?;
        let mut y = stream.alloc_zeros::<f64>(left.len())?;
        let nref = self.wicks.nref as u64;

        let mut launch = stream.launch_builder(&self.contract_fock);
        launch.arg(&self.wicks.pairs).arg(&self.wicks.combinations);
        launch.arg(&nref).arg(&self.wicks.slab);
        launch
            .arg(&self.orthogonal.parents)
            .arg(&self.orthogonal.integrals);
        launch.arg(&mut batch.scratch).arg(&batch.lmax);
        launch.arg(&batch.bras).arg(&batch.nleft);
        launch
            .arg(&batch.kets)
            .arg(&batch.coefficients)
            .arg(&batch.nright);
        launch
            .arg(&rows.strings)
            .arg(&rows.nalpha)
            .arg(&rows.nstring);
        launch.arg(&rows.slots).arg(&mut rows.factors);
        launch.arg(&shift).arg(&mut y);
        unsafe { launch.launch(batch.config) }?;

        Ok(batch.unsort(stream.clone_dtoh(&y)?))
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
    /// - `Result<(Vec<f64>, Vec<f64>), DriverError>`: Contracted Hamiltonian and overlap rows in
    ///   the order of `left`.
    pub(crate) fn contract_hamiltonian_overlap_rows<T: NOCIScalar>(
        &self,
        data: &NOCIData<'_, T>,
        left: &[NOCIIndex],
        right: &[NOCIIndex],
        c: &Array1<T>,
    ) -> Result<(Vec<f64>, Vec<f64>), DriverError> {
        if left.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        let stream = &self.device.stream;
        let mut batch = DeviceRowBatch::new(&self.device, data, (left, right), c)?;
        let mut v = stream.alloc_zeros::<f64>(left.len())?;
        let mut s = stream.alloc_zeros::<f64>(left.len())?;
        let nref = self.wicks.nref as u64;
        let enuc = data.ao.enuc;

        let mut launch = stream.launch_builder(&self.contract_hamiltonian);
        launch.arg(&self.wicks.pairs).arg(&self.wicks.combinations);
        launch.arg(&nref).arg(&self.wicks.slab);
        launch
            .arg(&self.orthogonal.parents)
            .arg(&self.orthogonal.integrals);
        launch.arg(&mut batch.scratch).arg(&batch.lmax);
        launch.arg(&batch.bras).arg(&batch.nleft);
        launch
            .arg(&batch.kets)
            .arg(&batch.coefficients)
            .arg(&batch.nright);
        launch.arg(&enuc).arg(&mut v).arg(&mut s);
        unsafe { launch.launch(batch.config) }?;

        Ok((
            batch.unsort(stream.clone_dtoh(&v)?),
            batch.unsort(stream.clone_dtoh(&s)?),
        ))
    }
}

impl DeviceRowBatch {
    /// Copy one call's determinants and coefficients to the GPU and size its grid and workspace.
    /// The grid holds a few blocks per multiprocessor, each taking rows in a fixed stride, so the
    /// workspace scales with the resident threads rather than with the rows.
    /// # Arguments:
    /// - `device`: GPU of the call.
    /// - `data`: Shared NOCI data holding the determinant space.
    /// - `determinants`: Row and column determinants.
    /// - `c`: Coefficients of the column determinants.
    /// # Returns:
    /// - `Result<DeviceRowBatch, DriverError>`: The call's data on the GPU.
    fn new<T: NOCIScalar>(
        device: &Device,
        data: &NOCIData<'_, T>,
        determinants: (&[NOCIIndex], &[NOCIIndex]),
        c: &Array1<T>,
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

        // The largest excitation rank of either spin bounds each side's contraction labels.
        let rank = |indices: &[NOCIIndex]| {
            indices
                .iter()
                .map(|&i| {
                    let (_, ra, rb) = key(i);
                    ra.max(rb)
                })
                .max()
                .unwrap_or(0)
        };
        let lmax = (rank(left) + rank(right)).max(1);

        let bras = rows
            .iter()
            .map(|&k| DeviceDeterminant::new(data.space, left[k]))
            .collect::<Vec<_>>();
        let kets = columns
            .iter()
            .map(|&k| DeviceDeterminant::new(data.space, right[k]))
            .collect::<Vec<_>>();
        let coefficients = columns.iter().map(|&k| c[k].re()).collect::<Vec<f64>>();

        // `11 L^2 + 2 L` entries for every thread of the grid, as `wick_workspace_size` in
        // `elements/nonorthogonalwicks/eval/device.cuh` lays them out.
        let blocks = left.len().min(BLOCKS * device.sms).max(1);
        let size = (11 * lmax * lmax + 2 * lmax) * blocks * THREADS as usize;

        Ok(Self {
            rows,
            columns,
            bras: stream.clone_htod(&bras)?,
            kets: stream.clone_htod(&kets)?,
            coefficients: stream.clone_htod(&coefficients)?,
            scratch: stream.alloc_zeros(size)?,
            lmax: lmax as u64,
            nleft: left.len() as u64,
            nright: right.len() as u64,
            config: LaunchConfig {
                grid_dim: (blocks as u32, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
        })
    }

    /// Return rows contracted in sorted order to the caller's order.
    /// # Arguments:
    /// - `self`: The call's data.
    /// - `sorted`: One value per sorted bra.
    /// # Returns:
    /// - `Vec<f64>`: The values in the order of the caller's rows.
    fn unsort(
        &self,
        sorted: Vec<f64>,
    ) -> Vec<f64> {
        let mut values = vec![0.0; sorted.len()];
        for (&row, value) in self.rows.iter().zip(sorted) {
            values[row] = value;
        }
        values
    }
}

impl DeviceSpinRows {
    /// Collect the distinct ket spin strings of one call, the alpha ones first, and each sorted
    /// ket's positions among them.
    /// # Arguments:
    /// - `device`: GPU of the call.
    /// - `data`: Shared NOCI data holding the determinant space.
    /// - `right`: Column determinants in the caller's order.
    /// - `batch`: The call's sorted determinants and grid.
    /// # Returns:
    /// - `Result<DeviceSpinRows, DriverError>`: The spin strings and factor rows on the GPU.
    fn new<T: NOCIScalar>(
        device: &Device,
        data: &NOCIData<'_, T>,
        right: &[NOCIIndex],
        batch: &DeviceRowBatch,
    ) -> Result<Self, DriverError> {
        let stream = &device.stream;

        // Within one parent a spin string is identified by its occupation; index each distinct one
        // the first time a sorted ket shows it.
        let mut strings = [Vec::new(), Vec::new()];
        let mut seen: [FastMap<(usize, Bits), u64>; 2] = Default::default();
        let mut slots = Vec::with_capacity(2 * right.len());
        for &k in &batch.columns {
            let index = right[k];
            let parent = data.space.parent(index);
            for (s, string) in [data.space.alpha(index), data.space.beta(index)]
                .into_iter()
                .enumerate()
            {
                let slot = *seen[s]
                    .entry((parent, string.occupation))
                    .or_insert_with(|| {
                        strings[s].push(DeviceSpinString::new(string, parent));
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
        let [alpha, beta] = strings;
        let strings = [alpha, beta].concat();
        let nstring = strings.len() as u64;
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
