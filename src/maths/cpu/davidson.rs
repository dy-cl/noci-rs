// maths/cpu/davidson.rs
//! Restarted Davidson for the lowest root of `H c = E S c`. The search directions
//! are Euclidean orthonormal. The small generalised eigenproblem retains the metric.

#[cfg(feature = "gpu")]
#[path = "../gpu/davidson.rs"]
mod device;

// External crate imports.
use mpi::topology::Communicator;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use ndarray_linalg::{CholeskyInto, UPLO};
use num_complex::Complex64;

// Crate-root imports.
use crate::NOCIScalar;
use crate::mpiutils::{DistributedRows, broadcast, broadcast_array1, unanimous};

// Parent/sibling imports.
use super::gmres::{HostKrylov, RestartSpace};
use super::{general_evp, parallel_matvec};

/// Maximum number of columns retained in each of `V`, `H V` and `S V`.
const MAXSPACE: usize = 32;
/// Bound the work before reverting to the dense solve.
const MAXITER: usize = 256;
/// Absolute tolerance on `\lVert H c - E S c \rVert_2` for `c^\dagger S c = 1`.
const RESTOL: f64 = 1e-10;

/// Rows of the two Hermitian matrices owned by one rank.
struct DavidsonOperator<'a, T> {
    /// Local rows of the Hamiltonian.
    h: ArrayView2<'a, T>,
    /// Local rows of the overlap.
    s: ArrayView2<'a, T>,
    /// Row distribution, absent for a single rank.
    rows: Option<&'a DistributedRows>,
}

/// Check whether the full overlap would retain every direction under Löwdin projection.
/// # Arguments:
/// - `s`: Overlap of the normalised determinants.
/// - `tol`: Full-space overlap cutoff.
/// # Returns:
/// - `bool`: Whether `S - \tau I` is positive definite with room for roundoff.
fn full_overlap_rank<T: NOCIScalar>(
    s: &Array2<T>,
    tol: f64,
) -> bool {
    // A positive projected metric alone cannot exclude small eigenvalues outside `V`.
    // First try the inexpensive lower bound for diagonally dominant overlaps.
    let shift = tol + 16.0 * f64::EPSILON * s.nrows() as f64;
    if s.rows().into_iter().enumerate().all(|(i, row)| {
        let radius = row.iter().map(|x| x.abs()).sum::<f64>() - row[i].abs();
        row[i].re() - radius > shift
    }) {
        return true;
    }

    // `S` and its transpose have the same eigenvalues. The transpose of the row-major
    // block supplies LAPACK with column-major storage without a second rearrangement.
    let mut shifted = s.t().to_owned();
    shifted.diag_mut().mapv_inplace(|x| x - T::from_real(shift));
    shifted.cholesky_into(UPLO::Lower).is_ok()
}

/// Solve for the lowest generalised eigenpair, using the same operator on every rank.
/// # Arguments:
/// - `h`, `s`: Selected-space Hamiltonian and overlap, with both triangles filled.
/// - `guess`: Previous state in the extended determinant order.
/// - `tol`: Löwdin overlap threshold.
/// - `world`: Ranks sharing the matrix rows.
/// # Returns:
/// - The lowest energy and metric-normalised vector, or `None` for dense projection.
pub(crate) fn general_evp_davidson<T: NOCIScalar + Into<Complex64>>(
    h: &Array2<T>,
    s: &Array2<T>,
    guess: Array1<T>,
    tol: f64,
    world: &impl Communicator,
) -> Option<(f64, Array1<T>)> {
    if !unanimous(world, world.rank() != 0 || full_overlap_rank(s, tol)) {
        return None;
    }

    let n = h.nrows();
    let rows = DistributedRows::new(world, n, T::LANES);
    let local = rows.as_ref().map_or(0..n, |r| r.local.clone());
    let op = DavidsonOperator {
        h: h.slice(s![local.clone(), ..]),
        s: s.slice(s![local, ..]),
        rows: rows.as_ref(),
    };
    let diagonal = (h.diag().to_owned(), s.diag().to_owned());

    #[cfg(feature = "gpu")]
    if let Some(gpu) = device::DeviceDavidsonOperator::new(&op, world) {
        return device::general_evp_davidson_device(&gpu, &diagonal, &guess, tol, world);
    }

    davidson(
        &HostKrylov::default(),
        &diagonal,
        guess,
        tol,
        world,
        |v| apply_davidson_hs(&op, v),
        apply_davidson_preconditioner,
    )
}

/// Apply `H` and `S` to the same direction, gathering the disjoint row products.
/// # Arguments:
/// - `op`: Local matrix rows.
/// - `v`: Replicated direction, synchronised before each distributed product.
/// # Returns:
/// - `(H v, S v)` in determinant order.
fn apply_davidson_hs<T: NOCIScalar + Into<Complex64>>(
    op: &DavidsonOperator<'_, T>,
    v: &mut Array1<T>,
) -> (Array1<T>, Array1<T>) {
    if let Some(rows) = op.rows {
        broadcast_array1(&rows.world, v);
    }
    let apply = |a: &ArrayView2<T>| {
        let part = parallel_matvec(a, v);
        match op.rows {
            Some(rows) => rows.gather_array1(&part),
            None => part,
        }
    };
    (apply(&op.h), apply(&op.s))
}

/// Form the diagonal Davidson correction `t = D r`.
/// # Arguments:
/// - `d`: Safeguarded inverse diagonal.
/// - `r`: Ritz residual.
/// # Returns:
/// - `Array1<T>`: Correction before orthogonalisation.
fn apply_davidson_preconditioner<T: NOCIScalar>(
    d: &[T],
    r: &Array1<T>,
) -> Array1<T> {
    &ArrayView1::from(d) * r
}

/// Append one column to `V^\dagger H V` and `V^\dagger S V` and solve on rank zero.
/// # Arguments:
/// - `space`: Vector arithmetic on the host or the device.
/// - `images`: Bases `H V` and `S V` paired with their projected matrices.
/// - `v`, `k`: New orthonormal direction and its column index.
/// - `tol`: Overlap threshold.
/// - `world`: Ranks sharing the same expansion coefficients.
/// # Returns:
/// - `(E, y)` for the lowest Ritz vector `c = V y`, or `None` on loss of rank.
fn project_davidson<T: NOCIScalar, S: RestartSpace<T>>(
    space: &S,
    images: [(&S::Basis, &mut Array2<T>); 2],
    v: &S::Vector,
    k: usize,
    tol: f64,
    world: &impl Communicator,
) -> Option<(f64, Vec<T>)> {
    let mut root = None;
    if world.rank() == 0 {
        // By Hermiticity, `(H V)^\dagger v_k` supplies column `k` directly.
        let [h, s] = images.map(|(basis, matrix)| {
            for (i, x) in space.project(basis, v, k).into_iter().enumerate() {
                matrix[(i, k)] = x;
                matrix[(k, i)] = x.conj();
            }
            matrix.slice(s![..=k, ..=k]).to_owned()
        });
        let (e, y) = general_evp(&h, &s, true, tol);
        if e.len() == k + 1 && e[0].is_finite() {
            root = Some((e[0], y.column(0).to_vec()));
        }
    }
    if world.size() > 1 {
        broadcast(world, &mut root);
    }
    root
}

/// Retain `V y / \lVert y \rVert_2` and rotate its two images by the same coefficients.
/// # Arguments:
/// - `space`: Vector arithmetic.
/// - `bases`: `V`, `H V` and `S V`.
/// - `projected`: Projected Hamiltonian and overlap.
/// - `e`, `y`: Metric-normalised lowest Ritz pair.
/// # Returns:
/// - `()`: Restarts all three bases with a single column.
fn restart_davidson<T: NOCIScalar, S: RestartSpace<T>>(
    space: &S,
    bases: [&mut S::Basis; 3],
    projected: (&mut Array2<T>, &mut Array2<T>),
    e: f64,
    y: &[T],
) {
    let norm = y.iter().map(|x| x.abs().powi(2)).sum::<f64>().sqrt();
    let change = Array1::from_iter(y.iter().map(|&x| x / T::from_real(norm))).insert_axis(Axis(1));
    for basis in bases {
        space.rotate(basis, &change);
    }

    // `y^\dagger S_V y = 1` and `y^\dagger H_V y = E` before Euclidean normalisation.
    projected.0[(0, 0)] = T::from_real(e / norm.powi(2));
    projected.1[(0, 0)] = T::from_real(1.0 / norm.powi(2));
}

/// Expand a common trial space by the preconditioned residual of its lowest Ritz pair.
/// # Arguments:
/// - `space`: Host or device Krylov arithmetic.
/// - `diagonal`: Full diagonals of `H` and `S`.
/// - `v`: Initial vector.
/// - `tol`: Overlap threshold.
/// - `world`: Ranks sharing the matrix products.
/// - `apply`: Simultaneous `H` and `S` application.
/// - `precondition`: Apply a diagonal to the residual.
/// # Returns:
/// - A converged eigenpair or `None` on breakdown or exhaustion of the iteration limit.
fn davidson<T: NOCIScalar, S: RestartSpace<T>>(
    space: &S,
    diagonal: &(Array1<T>, Array1<T>),
    mut v: S::Vector,
    tol: f64,
    world: &impl Communicator,
    apply: impl Fn(&mut S::Vector) -> (S::Vector, S::Vector),
    precondition: impl Fn(&[T], &S::Vector) -> S::Vector,
) -> Option<(f64, S::Vector)> {
    let n = space.length(&v);
    let norm = space.vector_norm(&v);
    if !unanimous(world, norm.is_finite() && norm > 0.0) {
        return None;
    }
    space.scale(T::from_real(1.0 / norm), &mut v);
    let (hv, sv) = apply(&mut v);
    let mut q = space.basis(&v, 1.0, MAXSPACE);
    let mut w = space.basis(&hv, 1.0, MAXSPACE);
    let mut u = space.basis(&sv, 1.0, MAXSPACE);
    let mut h = Array2::zeros((MAXSPACE, MAXSPACE));
    let mut s = Array2::zeros((MAXSPACE, MAXSPACE));
    let mut k = 0;

    for step in 0..MAXITER {
        let (e, y) = project_davidson(space, [(&w, &mut h), (&u, &mut s)], &v, k, tol, world)?;
        let mut r = space.combine(&w, &y, n);
        let sc = space.combine(&u, &y, n);
        space.scaled_add(T::from_real(-e), &sc, &mut r);

        if unanimous(world, space.vector_norm(&r) <= RESTOL) {
            // Check the actual vector passed to PT2 independently of the rotated images.
            let mut c = space.combine(&q, &y, n);
            let (mut hc, sc) = apply(&mut c);
            space.scaled_add(T::from_real(-e), &sc, &mut hc);

            // A state above any single determinant cannot be the ground state.
            let below_diagonal = diagonal
                .0
                .iter()
                .zip(&diagonal.1)
                .all(|(h, s)| e * s.re() <= h.re() + RESTOL);
            let normalised = (space.inner_product(&c, &sc).re() - 1.0).abs() <= RESTOL;
            let converged = below_diagonal && normalised && space.vector_norm(&hc) <= RESTOL;
            return unanimous(world, converged).then_some((e, c));
        }

        if step + 1 == MAXITER {
            break;
        }

        // `t_i = -r_i / (H_{ii} - E S_{ii})`. Bound the inverse at a diagonal pole.
        let d = Vec::from_iter(diagonal.0.iter().zip(&diagonal.1).map(|(&h, &s)| {
            let gap = e * s.re() - h.re();
            T::from_real(gap.signum() / gap.abs().max(RESTOL))
        }));
        v = precondition(&d, &r);
        space.orthogonalise(&q, &mut v, k);
        let norm = space.vector_norm(&v);
        if !unanimous(world, norm.is_finite() && norm > f64::EPSILON) {
            return None;
        }
        space.scale(T::from_real(1.0 / norm), &mut v);

        if k + 1 == MAXSPACE {
            restart_davidson(space, [&mut q, &mut w, &mut u], (&mut h, &mut s), e, &y);
            k = 0;
        }

        // One new pair of products per expansion, including after a restart.
        let (hv, sv) = apply(&mut v);
        space.extend(&mut q, space.copy(&v), 1.0);
        space.extend(&mut w, hv, 1.0);
        space.extend(&mut u, sv, 1.0);
        k += 1;
    }
    None
}
