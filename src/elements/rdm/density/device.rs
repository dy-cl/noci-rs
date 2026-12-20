// elements/rdm/density/device.rs
//! GPU counterpart of `noci_density` in `density.rs`, of the same name, with its kernels in
//! `device.cu`. The spin overlaps of every pair come first, from which the pairs carrying each
//! spin's density are weighed on the host as `noci_density` weighs them; the weighted transition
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
use crate::gpu::{Device, Fatbins, download, fatbins, upload};

/// Kernels of `device.cu`, compiled by `build/build.rs`.
const KERNELS: Fatbins = fatbins!("elements/rdm/density/device");

/// Threads per block, matching `THREADS` in `device.cu`.
const THREADS: u32 = 128;

/// Resident blocks per streaming multiprocessor the grid aims for.
const BLOCKS: usize = 4;

/// Offsets of one parent's lowered orbitals in the device slab, laid out as the CUDA struct of
/// the same name; every field is eight bytes wide.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DeviceLoweredOrbitals {
    /// Number of molecular orbitals.
    nmo: u64,
    /// Offset of the alpha orbitals, row-major `nao x nmo`.
    alpha: u64,
    /// Offset of the beta orbitals, row-major `nao x nmo`.
    beta: u64,
}

// Plain data with a C layout, so the driver may copy it byte for byte.
unsafe impl DeviceRepr for DeviceLoweredOrbitals {}

/// Calculate the alpha and beta density matrices of a multireference NOCI state on the GPU, the
/// counterpart of `noci_density`: `D^\alpha = \mathbf S^{-1} \big(\sum_{ij} c_i^* c_j
/// \tilde\Gamma^\alpha_{ij} S^\beta_{ij}\big) \mathbf S^{-1}` and likewise `D^\beta`. Needs the
/// Wick intermediates on the GPU.
/// # Arguments:
/// - `data`: Shared NOCI matrix-element data with the GPU copy of the Wick intermediates.
/// - `states`: Determinant basis of the NOCI wavefunction.
/// - `c`: Coefficients of the NOCI wavefunction.
/// # Returns:
/// - `Result<(Array2<T>, Array2<T>), DriverError>`: Alpha and beta AO density matrices.
/// # Errors:
/// - A density kernel, allocation or transfer fails.
pub(super) fn noci_density_device<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    states: &[NOCIIndex],
    c: &Array1<T>,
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

    let overlap_kernel = module.load_function("spin_transition_overlaps")?;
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
    // `elements/nonorthogonalwicks/eval/device.cuh` lays them out.
    let grid = (BLOCKS * device.sms).max(1);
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

    // `S^\alpha_{ij}` and `S^\beta_{ij}` of every pair, interleaved by spin.
    let mut overlaps = stream.alloc_zeros::<T::Device>((2 * n * n).max(1))?;

    let mut launch = stream.launch_builder(&overlap_kernel);
    launch.arg(&wicks.pairs).arg(&wicks.combinations);
    launch.arg(&nref).arg(&wicks.slab);
    launch.arg(&dets).arg(&n64);
    launch.arg(&mut scratch).arg(&lmax64).arg(&mut overlaps);
    unsafe { launch.launch(config) }?;

    let overlaps = download::<T>(stream, &overlaps)?;

    // The extended contractions of every combination and the lowered orbitals of every parent.
    let fundamentals = DeviceRdmFundamentals::new(stream, view, parents)?;

    // `\tilde C = \mathbf S C` for each spin of every parent, row-major `nao x nmo`.
    let s = data.ao.s.mapv(<T as From<f64>>::from);
    let mut lowered: Vec<T> = Vec::new();
    let mut orbitals = Vec::with_capacity(parents.len());
    for parent in parents {
        let mut push = |c: &Array2<T>| {
            let offset = lowered.len() as u64;
            lowered.extend(s.dot(c).iter());
            offset
        };

        orbitals.push(DeviceLoweredOrbitals {
            nmo: parent.ca.ncols() as u64,
            alpha: push(&parent.ca),
            beta: push(&parent.cb),
        });
    }

    let orbitals = stream.clone_htod(&orbitals)?;
    let lowered = upload(stream, &lowered)?;

    // Each spin's covariant density sums the pairs whose other-spin overlap exceeds the
    // tolerance, weighted by `c_i^* c_j` and that overlap, as `noci_density` forms them.
    let mut covariant = Vec::with_capacity(2);

    for spin in 0..2 {
        // Pairs `(i, j)` with `|S^{\bar\sigma}_{ij}| > tol` and their weights
        // `c_i^* c_j S^{\bar\sigma}_{ij}`.
        let (mut transitions, mut weights) = (Vec::new(), Vec::new());
        for i in 0..n {
            for j in 0..n {
                let overlap = overlaps[2 * (i * n + j) + 1 - spin];
                if overlap.abs() > data.tol {
                    transitions.extend([i as u64, j as u64]);
                    weights.push(c[i].conj() * c[j] * overlap);
                }
            }
        }

        // No pair carries this spin's density.
        if weights.is_empty() {
            covariant.push(Array2::<T>::zeros((nao, nao)));
            continue;
        }

        // The weighted pairs on the GPU and the covariant density they sum into.
        let ntransition = weights.len() as u64;
        let transitions = stream.clone_htod(&transitions)?;
        let weights = upload(stream, &weights)?;
        let mut density = stream.alloc_zeros::<T::Device>(nao * nao)?;

        // `\tilde D^\sigma_{\mu\nu} = \sum_{ij} w_{ij} \tilde\Gamma^\sigma_{ij, \mu\nu}`, one AO
        // element per block.
        let (spin32, nao64) = (spin as i32, nao as u64);
        let mut launch = stream.launch_builder(&density_kernel);
        launch.arg(&wicks.pairs).arg(&wicks.combinations).arg(&nref);
        launch.arg(&fundamentals.records).arg(&fundamentals.slab);
        launch.arg(&orbitals).arg(&lowered).arg(&dets);
        launch.arg(&transitions).arg(&weights).arg(&ntransition);
        launch.arg(&spin32).arg(&nao64);
        launch.arg(&mut scratch).arg(&lmax64).arg(&data.tol);
        launch.arg(&mut density);
        unsafe { launch.launch(config) }?;

        // Download the covariant density.
        let density = download::<T>(stream, &density)?;
        covariant
            .push(Array2::from_shape_vec((nao, nao), density).expect("one element per AO pair"));
    }

    // `\mathbf S^{-1} = X X` from the symmetric orthogonaliser `X = \mathbf S^{-1/2}`.
    let sinv = data.ao.x.dot(&data.ao.x).mapv(<T as From<f64>>::from);
    let (da, db) = (&covariant[0], &covariant[1]);

    // `D^\sigma = \mathbf S^{-1} \tilde D^\sigma \mathbf S^{-1}`.
    Ok((sinv.dot(da).dot(&sinv), sinv.dot(db).dot(&sinv)))
}
