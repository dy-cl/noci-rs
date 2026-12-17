// noci/selected/operators/device.rs
//! GPU counterparts of `apply_factorised_omega_s`, `apply_factorised_shifted_omega_m` and
//! `apply_factorised_shifted_omega_m_mpi` in `operators.rs`, on vectors of the Krylov scalar `R`
//! resident on the GPU that holds the one-body operator of chemistry scalar `T`.

// External crate imports.
use cudarc::driver::CudaSlice;
use mpi::topology::Communicator;
use ndarray::Array1;
use num_complex::Complex64;

// Crate-root imports.
use crate::NOCIScalar;
use crate::elements::nonorthogonalwicks::DeviceWicks;
use crate::maths::gmres::{DeviceKrylov, KrylovSpace};
use crate::mpiutils::all_reduce_array1;
use crate::noci::{DeviceOneBodyFactorisation, DeviceOneBodyScratch};

// Parent/sibling imports.
use super::super::DevicePT2Projection;

/// Add the projection terms of `M^\Omega(\epsilon)` to `(F - E_0 S + i \epsilon S) x`, the
/// counterpart of `apply_projection_correction`:
/// `y_a += -F_{a0} (S x) - S_{a0} (F x) + (2 E_0 - i \epsilon) S_{a0} (S x)`.
/// # Arguments:
/// - `space`: GPU vector space.
/// - `y`: Product to correct.
/// - `p`: Projection contractions on the GPU.
/// - `sx`: Contraction `S_{0b} x_b`.
/// - `fx`: Contraction `F_{0b} x_b`.
/// - `imag_shift`: Imaginary shift `i \epsilon`.
/// # Returns:
/// - `()`: Corrects `y` in place.
fn apply_projection_correction_device<R: NOCIScalar>(
    space: &DeviceKrylov<R>,
    y: &mut CudaSlice<R::Device>,
    p: &DevicePT2Projection<R>,
    sx: R,
    fx: R,
    imag_shift: R,
) {
    // `y_a += -(S x) F_{a0}`, then `y_a += ((2 E_0 - i \epsilon)(S x) - (F x)) S_{a0}`.
    let scalar = R::from_real(2.0 * p.e0) - imag_shift;
    space.scaled_add(-sx, &p.f_a0, y);
    space.scaled_add(scalar * sx - fx, &p.s_a0, y);
}

/// Apply factorised projected `(F - E_0 S + i \epsilon Q)x` on the GPU, the counterpart of
/// `apply_factorised_shifted_omega_m`.
/// # Arguments:
/// - `space`: GPU vector space.
/// - `p`: Projection contractions on the GPU.
/// - `one_body`: Spin-factorised one-body operator on the GPU.
/// - `wicks`: Wick intermediates on the GPU, needed by transient pairs.
/// - `scratch`: Work buffers of the one-body operator.
/// - `x`: Krylov vector to apply the operator to.
/// - `imag_shift`: Imaginary shift strength `\epsilon`.
/// # Returns:
/// - `CudaSlice<R::Device>`: Matrix-vector product `(M^\Omega + i \epsilon Q) x`.
/// # Panics
/// - If the GPU one-body product fails.
pub(in crate::noci::selected) fn apply_factorised_shifted_omega_m_device<T, R>(
    space: &DeviceKrylov<R>,
    p: &DevicePT2Projection<R>,
    one_body: &DeviceOneBodyFactorisation<T>,
    wicks: Option<&DeviceWicks<T>>,
    scratch: &mut DeviceOneBodyScratch<T, R>,
    x: &CudaSlice<R::Device>,
    imag_shift: f64,
) -> CudaSlice<R::Device>
where
    T: NOCIScalar,
    R: NOCIScalar + From<T>,
{
    // `M^\Omega(\epsilon) = F - E_0 S + i \epsilon S - F_{a0} S_{0b} - S_{a0} F_{0b}
    //                      + (2 E_0 - i \epsilon) S_{a0} S_{0b}`.
    let sx = space.dot(&p.s_0a, x);
    let fx = space.dot(&p.f_0a, x);

    // `(F + \lambda S) x` with `\lambda = -E_0 + i \epsilon`.
    let lambda = R::from_real(-p.e0) + R::from_imag(imag_shift);
    let mut y = one_body
        .apply_one_body_device(wicks, x, Some(lambda), scratch, (0, 1))
        .expect("GPU one-body product failed");

    // Projection terms with the contractions taken before the product.
    apply_projection_correction_device(space, &mut y, p, sx, fx, R::from_imag(imag_shift));

    y
}

/// Apply factorised projected `(F - E_0 S + i \epsilon Q)x` across MPI ranks, each on its own
/// GPU, the counterpart of `apply_factorised_shifted_omega_m_mpi`. Each rank applies its share of
/// the target rows, and the partial products are summed on the host into the replicated result.
/// # Arguments:
/// - `space`: GPU vector space.
/// - `p`: Projection contractions on the GPU.
/// - `one_body`: Spin-factorised one-body operator on the GPU.
/// - `wicks`: Wick intermediates on the GPU, needed by transient pairs.
/// - `scratch`: Work buffers of the one-body operator.
/// - `x`: Replicated Krylov vector to apply the operator to.
/// - `world`: MPI communicator.
/// - `imag_shift`: Imaginary shift strength `\epsilon`.
/// # Returns:
/// - `CudaSlice<R::Device>`: Globally reduced matrix-vector product
///   `(M^\Omega + i \epsilon Q) x`.
/// # Panics
/// - If the GPU one-body product fails.
#[allow(clippy::too_many_arguments)]
pub(in crate::noci::selected) fn apply_factorised_shifted_omega_m_mpi_device<T, R>(
    space: &DeviceKrylov<R>,
    p: &DevicePT2Projection<R>,
    one_body: &DeviceOneBodyFactorisation<T>,
    wicks: Option<&DeviceWicks<T>>,
    scratch: &mut DeviceOneBodyScratch<T, R>,
    x: &CudaSlice<R::Device>,
    world: &impl Communicator,
    imag_shift: f64,
) -> CudaSlice<R::Device>
where
    T: NOCIScalar,
    R: NOCIScalar + From<T> + Into<Complex64>,
{
    // Contractions `S_{0b} x_b` and `F_{0b} x_b` of the replicated vector.
    let sx = space.dot(&p.s_0a, x);
    let fx = space.dot(&p.f_0a, x);

    // This rank's share of `(F + \lambda S) x` with `\lambda = -E_0 + i \epsilon`, summed over the
    // ranks on the host.
    let lambda = R::from_real(-p.e0) + R::from_imag(imag_shift);
    let partition = (world.rank() as usize, world.size() as usize);
    let y = one_body
        .apply_one_body_device(wicks, x, Some(lambda), scratch, partition)
        .expect("GPU one-body product failed");

    let mut y = sum_product_device(space, y, world);

    // Projection terms with the contractions taken before the product.
    apply_projection_correction_device(space, &mut y, p, sx, fx, R::from_imag(imag_shift));

    y
}

/// Sum one partitioned product, keeping the replicated vector on the GPU when possible.
/// # Arguments:
/// - `space`: GPU Krylov storage.
/// - `y`: Local product.
/// - `world`: MPI communicator.
/// # Returns:
/// - `CudaSlice<R::Device>`: Sum over ranks.
fn sum_product_device<R: NOCIScalar + Into<Complex64>>(
    space: &DeviceKrylov<R>,
    mut y: CudaSlice<R::Device>,
    world: &impl Communicator,
) -> CudaSlice<R::Device> {
    // `y = \sum_{\text{ranks}} y_{\text{rank}}`.
    if world.size() > 1 && space.sum_product(&mut y).is_none() {
        // A mixed CPU/GPU solve uses the existing two-lane host reduction on every rank.
        let partial = Array1::from_vec(space.download(&y));
        let full = all_reduce_array1(world, partial);
        y = space.upload(full.as_slice().expect("reduced vector is contiguous"));
    }

    y
}

/// Apply `Q x = S x - S_{a0} (S_{0b} x_b)`, the counterpart of `apply_factorised_omega_s`.
/// # Arguments:
/// - `space`: GPU vector space.
/// - `p`: Projection contractions on the GPU.
/// - `one_body`: Spin-factorised operator on the GPU.
/// - `wicks`: Wick intermediates for transient pairs.
/// - `scratch`: Reusable one-body buffers.
/// - `x`: Replicated Krylov vector.
/// - `world`: MPI communicator.
/// # Returns:
/// - `CudaSlice<R::Device>`: Globally reduced projected overlap product.
/// # Panics
/// - If the GPU overlap product fails.
pub(in crate::noci::selected) fn apply_factorised_omega_s_device<T, R>(
    space: &DeviceKrylov<R>,
    p: &DevicePT2Projection<R>,
    one_body: &DeviceOneBodyFactorisation<T>,
    wicks: Option<&DeviceWicks<T>>,
    scratch: &mut DeviceOneBodyScratch<T, R>,
    x: &CudaSlice<R::Device>,
    world: &impl Communicator,
) -> CudaSlice<R::Device>
where
    T: NOCIScalar,
    R: NOCIScalar + From<T> + Into<Complex64>,
{
    let partition = (world.rank() as usize, world.size() as usize);
    let partial = one_body
        .apply_one_body_device(wicks, x, None, scratch, partition)
        .expect("GPU overlap product failed");
    let mut y = sum_product_device(space, partial, world);
    space.scaled_add(-space.dot(&p.s_0a, x), &p.s_a0, &mut y);
    y
}
