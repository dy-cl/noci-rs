// noci/selected/operators/device.rs
//! GPU counterparts of `apply_factorised_shifted_omega_m` and `apply_factorised_shifted_omega_m_mpi`
//! in `operators.rs`, on vectors resident on the GPU that holds the one-body operator. Real Krylov
//! scalar without an imaginary shift only.

// External crate imports.
use cudarc::driver::CudaSlice;
use mpi::topology::Communicator;
use ndarray::Array1;

// Crate-root imports.
use crate::elements::nonorthogonalwicks::DeviceWicks;
use crate::maths::gmres::{DeviceKrylov, KrylovSpace};
use crate::mpiutils::all_reduce_array1;
use crate::noci::{DeviceOneBody, DeviceOneBodyScratch};

// Parent/sibling imports.
use super::super::DevicePT2Projection;

/// Apply factorised projected `(F - E_0 S)x` on the GPU, the counterpart of
/// `apply_factorised_shifted_omega_m` with `\epsilon = 0`.
/// # Arguments:
/// - `space`: GPU vector space.
/// - `p`: Projection contractions on the GPU.
/// - `one_body`: Spin-factorised one-body operator on the GPU.
/// - `wicks`: Wick intermediates on the GPU, needed by transient pairs.
/// - `scratch`: Work buffers of the one-body operator.
/// - `x`: Krylov vector to apply the operator to.
/// # Returns:
/// - `CudaSlice<f64>`: Matrix-vector product `M^Omega x`.
pub(in crate::noci::selected) fn apply_device_factorised_shifted_omega_m(
    space: &DeviceKrylov,
    p: &DevicePT2Projection,
    one_body: &DeviceOneBody,
    wicks: Option<&DeviceWicks>,
    scratch: &mut DeviceOneBodyScratch,
    x: &CudaSlice<f64>,
) -> CudaSlice<f64> {
    // `M^Omega = F - E_0 S - F_{a0} S_{0b} - S_{a0} F_{0b} + 2 E_0 S_{a0} S_{0b}`.
    let sx = space.inner_product(&p.s_a0, x);
    let fx = space.inner_product(&p.f_a0, x);
    let mut y = one_body
        .apply_one_body(wicks, x, -p.e0, scratch, (0, 1))
        .expect("GPU one-body product failed");

    space.scaled_add(-sx, &p.f_a0, &mut y);
    space.scaled_add(2.0 * p.e0 * sx - fx, &p.s_a0, &mut y);
    y
}

/// Apply factorised projected `(F - E_0 S)x` across MPI ranks, each on its own GPU, the counterpart
/// of `apply_factorised_shifted_omega_m_mpi` with `\epsilon = 0`. Each rank applies its share of
/// the target rows, and the partial products are summed on the host into the replicated result.
/// # Arguments:
/// - `space`: GPU vector space.
/// - `p`: Projection contractions on the GPU.
/// - `one_body`: Spin-factorised one-body operator on the GPU.
/// - `wicks`: Wick intermediates on the GPU, needed by transient pairs.
/// - `scratch`: Work buffers of the one-body operator.
/// - `x`: Replicated Krylov vector to apply the operator to.
/// - `world`: MPI communicator.
/// # Returns:
/// - `CudaSlice<f64>`: Globally reduced matrix-vector product `M^Omega x`.
pub(in crate::noci::selected) fn apply_device_factorised_shifted_omega_m_mpi(
    space: &DeviceKrylov,
    p: &DevicePT2Projection,
    one_body: &DeviceOneBody,
    wicks: Option<&DeviceWicks>,
    scratch: &mut DeviceOneBodyScratch,
    x: &CudaSlice<f64>,
    world: &impl Communicator,
) -> CudaSlice<f64> {
    // `M^Omega = F - E_0 S - F_{a0} S_{0b} - S_{a0} F_{0b} + 2 E_0 S_{a0} S_{0b}`.
    let sx = space.inner_product(&p.s_a0, x);
    let fx = space.inner_product(&p.f_a0, x);
    let partition = (world.rank() as usize, world.size() as usize);
    let partial = one_body
        .apply_one_body(wicks, x, -p.e0, scratch, partition)
        .expect("GPU one-body product failed");
    let partial = Array1::from_vec(space.download(&partial));
    let y = all_reduce_array1(world, partial);
    let mut y = space.upload(y.as_slice().expect("reduced vector is contiguous"));

    space.scaled_add(-sx, &p.f_a0, &mut y);
    space.scaled_add(2.0 * p.e0 * sx - fx, &p.s_a0, &mut y);
    y
}
