// elements/rdm/density/device.rs
//! GPU counterpart of `noci_density` in `density.rs`, of the same name, with its kernels in
//! `device.cu`. The spin overlaps of every pair come first, from which the pairs carrying each
//! spin's density are weighted on the GPU as `noci_density` weighs them; the weighted transition
//! densities are then summed on the GPU, one AO element per block. Determinants of one parent take
//! the Slater-Condon rules from their lowered orbitals `\tilde C = \mathbf S C`, and the others the
//! extended Wick theorem from the intermediates `DeviceWicks` holds and the extended contractions
//! of `DeviceRdmFundamentals`.

// External crate imports.
use cudarc::driver::{DeviceRepr, DriverError, LaunchConfig, PushKernelArg};
use ndarray::{Array1, Array2};

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{DeviceDeterminant, NOCIIndex};
use crate::elements::NOCIData;
use crate::elements::nonorthogonalwicks::DeviceRdmFundamentals;
use crate::gpu::{BLOCKS, Device, Fatbins, THREADS, download, fatbins, upload};

/// Kernels of `device.cu`, compiled by `build/build.rs`.
const KERNELS: Fatbins = fatbins!("elements/rdm/density/device");

/// Offsets of one parent's lowered orbitals in the device slab, laid out as the CUDA struct of
/// the same name; every field is eight bytes wide.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DeviceLoweredOrbitals {
    /// Number of molecular orbitals of each spin.
    nmo: [u64; 2],
    /// Offset of the alpha orbitals, row-major `nao x nmo`.
    alpha: u64,
    /// Offset of the beta orbitals, row-major `nao x nmo`.
    beta: u64,
}

// Plain data with a C layout, so the driver may copy it byte for byte.
unsafe impl DeviceRepr for DeviceLoweredOrbitals {}

/// Calculate both covariant NOCI densities on the GPU. The caller raises their AO indices
/// using the same inverse overlap matrix as the CPU calculation.
/// # Arguments:
/// - `data`: Shared NOCI matrix-element data with the GPU copy of the Wick intermediates.
/// - `states`: Determinant basis of the NOCI wavefunction.
/// - `c`: Coefficients of the NOCI wavefunction.
/// - `orbitals`: Lowered spin orbitals of every parent.
/// # Returns:
/// - `Result<(Array2<T>, Array2<T>), DriverError>`: Covariant alpha and beta AO densities.
/// # Errors:
/// - A density kernel, allocation or transfer fails.
pub(super) fn noci_density_device<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    states: &[NOCIIndex],
    c: &Array1<T>,
    orbitals: &[[Array2<T>; 2]],
) -> Result<(Array2<T>, Array2<T>), DriverError> {
    // The GPU intermediates and their host view, which `DeviceRdmFundamentals` reads.
    let wicks = data
        .device
        .expect("the GPU density needs the GPU copy of the Wick intermediates");
    let view = data
        .wicks
        .expect("the GPU copy of the Wick intermediates has a host view");

    // This rank's GPU and the kernels of the chemistry scalar.
    let device = Device::new()?;
    let stream = &device.stream;
    let module = device.load(KERNELS.select::<T, T>())?;

    let overlap_kernel = module.load_function("spin_transition_weights")?;
    let density_kernel = module.load_function("noci_density")?;

    let (nao, n) = (data.ao.h.nrows(), states.len());
    let parents = data.space.parents();

    // The states, with the largest excitation rank of either spin bounding the augmented order
    // `L + 1` of a pair.
    let dets = states
        .iter()
        .map(|&i| DeviceDeterminant::new(data.space, i))
        .collect::<Vec<_>>();
    let rank = states
        .iter()
        .map(|&i| {
            let alpha = usize::from(data.space.alpha(i).data.cache.rank);
            let beta = usize::from(data.space.beta(i).data.cache.rank);
            alpha.max(beta)
        })
        .max()
        .unwrap_or(0);

    // The augmented order bounds the contraction labels of a pair.
    let lmax = 2 * rank + 1;

    // `11 L^2 + 2 L` Wick scratch entries for every thread of the grid, as `wick_scratch` in
    // `elements/nonorthogonalwicks/scratch.cuh` lays them out.
    let grid = (BLOCKS * device.sms)
        .min((n * n).div_ceil(THREADS as usize).max(nao * nao))
        .max(1);
    let size = (11 * lmax * lmax + 2 * lmax) * grid * THREADS as usize;
    let config = LaunchConfig {
        grid_dim: (grid as u32, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    };

    // Upload the states and allocate the scratch shared by both kernels.
    let dets = stream.clone_htod(&dets)?;
    let mut scratch = stream.alloc_zeros::<T::Device>(size)?;
    let (nref, n64, lmax64) = (wicks.nref as u64, n as u64, lmax as u64);

    // Screen pairs and form both spin weights on the device, one thread per pair.
    let coefficients = upload(stream, &c.iter().copied().collect::<Vec<_>>())?;
    let mut weights = stream.alloc_zeros::<T::Device>((2 * n * n).max(1))?;

    let mut launch = stream.launch_builder(&overlap_kernel);
    launch.arg(&wicks.pairs).arg(&wicks.combinations);
    launch.arg(&nref).arg(&wicks.slab);
    launch.arg(&dets).arg(&n64);
    launch.arg(&coefficients).arg(&data.tol);
    launch.arg(&mut scratch).arg(&lmax64).arg(&mut weights);
    unsafe { launch.launch(config) }?;

    // The extended contractions of every combination and the lowered orbitals of every parent.
    let fundamentals = DeviceRdmFundamentals::new(stream, view, parents)?;

    // `\tilde C = \mathbf S C` for each spin of every parent, row-major `nao x nmo`.
    let mut lowered: Vec<T> = Vec::new();
    let mut records = Vec::with_capacity(parents.len());
    for [alpha, beta] in orbitals {
        let mut push = |c: &Array2<T>| {
            let offset = lowered.len() as u64;
            lowered.extend(c.iter());
            offset
        };

        records.push(DeviceLoweredOrbitals {
            nmo: [alpha.ncols() as u64, beta.ncols() as u64],
            alpha: push(alpha),
            beta: push(beta),
        });
    }

    let orbitals = stream.clone_htod(&records)?;
    let lowered = upload(stream, &lowered)?;

    // Each spin's covariant density sums the pairs whose other-spin overlap exceeds the
    // tolerance, weighted by `c_i^* c_j` and that overlap, as `noci_density` forms them.
    let mut covariant = |spin: i32| -> Result<Array2<T>, DriverError> {
        let mut density = stream.alloc_zeros::<T::Device>(nao * nao)?;

        // `\tilde D^\sigma_{\mu\nu} = \sum_{ij} w_{ij} \tilde\Gamma^\sigma_{ij, \mu\nu}`, one AO
        // element per block.
        let nao64 = nao as u64;
        let mut launch = stream.launch_builder(&density_kernel);
        launch.arg(&wicks.pairs).arg(&wicks.combinations).arg(&nref);
        launch.arg(&fundamentals.records).arg(&fundamentals.slab);
        launch.arg(&orbitals).arg(&lowered).arg(&dets);
        launch.arg(&weights).arg(&n64);
        launch.arg(&spin).arg(&nao64);
        launch.arg(&mut scratch).arg(&lmax64).arg(&data.tol);
        launch.arg(&mut density);
        unsafe { launch.launch(config) }?;

        // Download the covariant density.
        let density = download::<T>(stream, &density)?;
        Ok(Array2::from_shape_vec((nao, nao), density).expect("one element per AO pair"))
    };

    Ok((covariant(0)?, covariant(1)?))
}
