// maths/cpu/gmres/deflate.rs
//! Harmonic Ritz deflation for right-preconditioned GMRES. All spectral work uses the small
//! least-squares problem on rank zero. Only the basis rotation acts on the candidate space.
//!
//! # References
//! - Morgan, *SIAM J. Sci. Comput.* **24**, 20 (2002),
//!   [doi:10.1137/S1064827599364659](https://doi.org/10.1137/S1064827599364659).

// Standard library imports.
use std::any::TypeId;

// External crate imports.
use mpi::topology::Communicator;
use ndarray::{Array1, Array2, s};
use ndarray_linalg::{Diag, Eig, QR, SolveTriangular, UPLO};
use num_complex::Complex64;

// Crate-root imports.
use crate::NOCIScalar;
use crate::maths::adjoint;
use crate::mpiutils::broadcast;

// Parent/sibling imports.
use super::{ArnoldiCycle, RestartSpace, SMALL};

/// Keep at most a quarter of the basis and bound the cost of the rotation for long cycles.
const MAXRETAINED: usize = 24;

/// Construct the unitary reduction `U \bar H = [R;0]` from the saved leading block and
/// the subsequent Givens rotations.
/// # Arguments:
/// - `cycle`: Completed Arnoldi cycle.
/// # Returns:
/// - `Array2<T>`: Reduction acting on the left of the Arnoldi matrix.
fn reduction<T: NOCIScalar, S: RestartSpace<T>>(cycle: &ArnoldiCycle<T, S>) -> Array2<T> {
    let m = cycle.kfinal;
    let mut u = Array2::eye(m + 1);
    let n = cycle.leading.nrows();
    u.slice_mut(s![..n, ..n]).assign(&cycle.leading);
    for i in cycle.retained()..m {
        let c = T::from_real(cycle.cs[i]);
        let s = cycle.sn[i];
        for j in 0..=i + 1 {
            let a = u[[i, j]];
            let b = u[[i + 1, j]];
            u[[i, j]] = c * a + s * b;
            u[[i + 1, j]] = -s.conj() * a + c * b;
        }
    }
    u
}

/// Find the harmonic Ritz vectors nearest zero and append the residual direction. In real
/// arithmetic retain both real directions of a complex conjugate pair or neither.
/// # Arguments:
/// - `inverse`: Matrix whose eigenvalues are reciprocal harmonic Ritz values.
/// - `u`: Least-squares reduction of the completed cycle.
/// - `keep`: Maximum number of retained directions.
/// # Returns:
/// - `Option<Array2<T>>`: Orthonormal change of basis, or `None` for an ordinary restart.
fn directions<T: NOCIScalar + Into<Complex64>>(
    inverse: &Array2<T>,
    u: &Array2<T>,
    keep: usize,
) -> Option<Array2<T>> {
    let m = inverse.nrows();
    let real = TypeId::of::<T>() == TypeId::of::<f64>();
    let (values, vectors) = if real {
        inverse.mapv(|v| v.into().re).eig().ok()?
    } else {
        inverse.mapv(Into::<Complex64>::into).eig().ok()?
    };
    let mut order = (0..m).collect::<Vec<_>>();
    order.sort_by(|&i, &j| values[j].norm().total_cmp(&values[i].norm()));

    let mut p = Array2::zeros((m + 1, keep + 1));
    let mut k = 0;
    for j in order {
        if k == keep {
            break;
        }
        let value = values[j];
        if !value.is_finite() || value.norm() <= SMALL {
            continue;
        }
        if real && value.im != 0.0 {
            if value.im < 0.0 || k + 2 > keep {
                continue;
            }
            for i in 0..m {
                p[[i, k]] = T::from_real(vectors[[i, j]].re);
                p[[i, k + 1]] = T::from_real(vectors[[i, j]].im);
            }
            k += 2;
        } else {
            for i in 0..m {
                p[[i, k]] = T::from_complex(vectors[[i, j]]);
            }
            k += 1;
        }
    }
    if k == 0 {
        return None;
    }
    // The least-squares residual is parallel to `U^\dagger e_{m+1}`.
    p.column_mut(k).assign(&u.row(m).mapv(|x| x.conj()));
    let (change, r) = p.slice(s![.., ..=k]).to_owned().qr().ok()?;
    if r.diag()
        .iter()
        .any(|z| !z.abs().is_finite() || z.abs() <= SMALL)
    {
        return None;
    }
    Some(change)
}

/// Reduce the Arnoldi relation to the retained space plus the residual.
/// # Arguments:
/// - `cycle`: Completed cycle containing the triangular factor and rotations.
/// - `keep`: Maximum number of retained directions.
/// # Returns:
/// - `Option`: Basis change, leading unitary reduction and triangular block on success.
fn compressed<T, S>(
    cycle: &ArnoldiCycle<T, S>,
    keep: usize,
) -> Option<(Array2<T>, Array2<T>, Array2<T>)>
where
    T: NOCIScalar + Into<Complex64>,
    S: RestartSpace<T>,
{
    let m = cycle.kfinal;
    let u = reduction(cycle);
    let r = cycle.h.slice(s![..m, ..m]).to_owned();
    if r.diag().iter().any(|x| x.abs() <= SMALL) {
        return None;
    }
    // Cancel `R^\dagger` from the harmonic Ritz equation, avoiding the normal equations.
    // `R y = \theta U_{1:m,1:m} y`, so the desired eigenvalues of the solve are largest.
    let inverse = r
        .solve_triangular(
            UPLO::Upper,
            Diag::NonUnit,
            &u.slice(s![..m, ..m]).to_owned(),
        )
        .ok()?;
    if !inverse.iter().all(|x| x.abs().is_finite()) {
        return None;
    }
    let change = directions(&inverse, &u, keep)?;
    let k = change.ncols() - 1;

    // `\bar H P_k = P_{k+1} B`. Reject a numerically unreliable subspace before overwriting Q.
    let image = adjoint(&u)
        .slice(s![.., ..m])
        .dot(&r.dot(&change.slice(s![..m, ..k])));
    let b = adjoint(&change).dot(&image);
    let error = &image - &change.dot(&b);
    let norm = |a: &Array2<T>| a.iter().map(|z| z.abs().powi(2)).sum::<f64>().sqrt();
    let loss = norm(&error);
    if !loss.is_finite() || loss > 1e-9 * norm(&image).max(1.) {
        return None;
    }

    // A square QR supplies the final column of the unitary too. Apply its adjoint to the
    // leading entries of every fresh Arnoldi column before continuing the Givens rotations.
    let mut padded = Array2::<T>::zeros((k + 1, k + 1));
    padded.slice_mut(s![.., ..k]).assign(&b);
    let (q, upper) = padded.qr().ok()?;
    Some((change, adjoint(&q), upper))
}

/// Restart with harmonic Ritz vectors. An unusable reduced problem falls back to the true
/// residual and the ordinary GMRES recurrence.
/// # Arguments:
/// - `space`: Host or GPU vector storage.
/// - `cycle`: Completed cycle to compress in place.
/// - `residual`: Newly computed true residual.
/// - `world`: MPI communicator of the solve.
/// # Returns:
/// - `bool`: Whether the cycle now holds a valid deflated restart.
pub(crate) fn deflate<T, S>(
    space: &S,
    cycle: &mut ArnoldiCycle<T, S>,
    residual: &S::Vector,
    world: &impl Communicator,
) -> bool
where
    T: NOCIScalar + Into<Complex64>,
    S: RestartSpace<T>,
{
    // Retain linear combinations of the Arnoldi vectors with harmonic Ritz values nearest
    // zero for the right-preconditioned operator. These can be slow to resolve after a restart.
    // The quarter-width rule and cap are tuning choices, not a theoretical optimum. They
    // bound the rotation cost and leave room for fresh directions without another input key.
    // At restart 256 we retain at most 24 directions, leaving at least 232 fresh steps.
    let keep = (cycle.kfinal / 4).min(MAXRETAINED);
    if keep == 0 {
        return false;
    }
    let mut reduced = if world.rank() == 0 {
        compressed(cycle, keep)
    } else {
        None
    };
    if world.size() > 1 {
        broadcast(world, &mut reduced);
    }
    let Some((change, leading, upper)) = reduced else {
        return false;
    };
    let k = change.ncols() - 1;
    space.rotate(&mut cycle.q, &change);

    // Project the true residual, including the global reductions on a distributed basis.
    let mut tail = space.copy(residual);
    let rhs = Array1::from(space.orthogonalise(&cycle.q, &mut tail, k));
    let beta = space.vector_norm(residual);
    let projected = rhs.iter().map(|z| z.abs().powi(2)).sum::<f64>().sqrt();
    if !projected.is_finite() || (projected - beta).abs() > 1e-8 * beta {
        return false;
    }
    cycle.h.fill(T::from_real(0.0));
    cycle
        .h
        .slice_mut(s![..=k, ..k])
        .assign(&upper.slice(s![.., ..k]));
    cycle.g.fill(T::from_real(0.0));
    cycle.g.slice_mut(s![..=k]).assign(&leading.dot(&rhs));
    cycle.leading = leading;
    cycle.cs.fill(0.0);
    cycle.sn.fill(T::from_real(0.0));
    cycle.kfinal = k;
    true
}
