// maths/davidson/device.rs
//! GPU counterparts of the selected-space products in `davidson.rs`.

// External crate imports.
use cudarc::driver::CudaSlice;
use mpi::topology::Communicator;
use ndarray::{Array1, ArrayView2};

// Crate-root imports.
use crate::NOCIScalar;
use crate::gpu::{Device, DeviceSlab, available_memory_device};
use crate::maths::gmres::{DeviceKrylov, KrylovSpace};
use crate::mpiutils::{DistributedRows, unanimous};

// Parent/sibling imports.
use super::{DavidsonOperator, MAXSPACE, davidson};

/// Local rows resident for one eigensolve. The three Krylov bases are replicated.
pub(super) struct DeviceDavidsonOperator<'a, T: NOCIScalar> {
    /// Local rows of the Hamiltonian.
    h: CudaSlice<T::Device>,
    /// Local rows of the overlap.
    s: CudaSlice<T::Device>,
    /// Row distribution, absent for a single rank.
    rows: Option<&'a DistributedRows>,
    /// Vector operations on the stream holding both matrices.
    space: DeviceKrylov<T>,
}

impl<'a, T: NOCIScalar> DeviceDavidsonOperator<'a, T> {
    /// Upload this rank's rows once if every rank can hold its matrices and workspace.
    /// # Arguments:
    /// - `op`: Host rows and their distribution.
    /// - `world`: Ranks sharing the eigensolve.
    /// # Returns:
    /// - `None` on every rank if any rank needs the host products.
    pub(super) fn new(
        op: &DavidsonOperator<'a, T>,
        world: &impl Communicator,
    ) -> Option<Self> {
        let node = world.split_shared(world.rank());
        let free = available_memory_device(&node);
        let n = op.h.ncols() as u128;
        let entries = 2 * op.h.len() as u128 + (3 * MAXSPACE + 16) as u128 * n;
        let bytes = entries * size_of::<T::Device>() as u128;
        if !unanimous(world, free.is_some_and(|(b, _)| bytes <= b * 9 / 10)) {
            return None;
        }

        let local = Device::new().ok().and_then(|device| {
            // cuBLAS reads the conjugated row-major rows as `A^\dagger`. Applying
            // the adjoint returns `A v` for both real and complex determinants.
            let upload = |a: &ArrayView2<T>| {
                let mut slab = DeviceSlab::new(&device.stream, a.len()).ok()?;
                slab.push(a.iter().map(|x| x.conj().to_device())).ok()?;
                slab.finish().ok()
            };
            Some(Self {
                h: upload(&op.h)?,
                s: upload(&op.s)?,
                rows: op.rows,
                space: DeviceKrylov::new(&device, None),
            })
        });
        if unanimous(world, local.is_some()) {
            local
        } else {
            None
        }
    }
}

/// Solve on device vectors and return the metric-normalised state to SNOCI.
/// # Arguments:
/// - `op`: Resident matrix rows.
/// - `diagonal`: Diagonals of `H` and `S`.
/// - `guess`: Initial state in the selected space.
/// - `tol`: Overlap threshold.
/// - `world`: Ranks sharing the matrix products.
/// # Returns:
/// - A converged eigenpair, or `None` to use dense projection.
pub(super) fn general_evp_davidson_device<T: NOCIScalar>(
    op: &DeviceDavidsonOperator<T>,
    diagonal: &(Array1<T>, Array1<T>),
    guess: &Array1<T>,
    tol: f64,
    world: &impl Communicator,
) -> Option<(f64, Array1<T>)> {
    let space = &op.space;
    let (e, c) = davidson(
        space,
        diagonal,
        space.upload(guess.as_slice()?),
        tol,
        world,
        |v| apply_davidson_hs_device(op, v),
        |d, r| apply_davidson_preconditioner_device(space, d, r),
    )?;
    Some((e, Array1::from(space.download(&c))))
}

/// Apply the resident rows of `H` and `S` to the same direction.
/// # Arguments:
/// - `op`: Device matrices and their row distribution.
/// - `v`: Replicated direction.
/// # Returns:
/// - `(H v, S v)` on each GPU.
fn apply_davidson_hs_device<T: NOCIScalar>(
    op: &DeviceDavidsonOperator<T>,
    v: &mut CudaSlice<T::Device>,
) -> (CudaSlice<T::Device>, CudaSlice<T::Device>) {
    let space = &op.space;
    if let Some(rows) = op.rows {
        space.broadcast(rows, v);
    }
    let n = v.len();
    let local = op.rows.map_or(n, |rows| rows.local.len());
    let apply = |a: &CudaSlice<T::Device>| {
        let mut part = space.zeros(local);
        let scalars = (T::from_real(1.0), T::from_real(0.0));
        space
            .blas
            .gemv(true, (n, local), scalars, a, &*v, &mut part);
        match op.rows {
            Some(rows) => space.gather(rows, part.as_view()),
            None => part,
        }
    };
    (apply(&op.h), apply(&op.s))
}

/// Apply the same inverse diagonal as the host to the device residual.
/// # Arguments:
/// - `space`: Device vector arithmetic.
/// - `d`, `r`: Safeguarded inverse diagonal and Ritz residual.
/// # Returns:
/// - The correction `D r` before orthogonalisation.
fn apply_davidson_preconditioner_device<T: NOCIScalar>(
    space: &DeviceKrylov<T>,
    d: &[T],
    r: &CudaSlice<T::Device>,
) -> CudaSlice<T::Device> {
    space.multiply(&space.upload(d), r)
}
