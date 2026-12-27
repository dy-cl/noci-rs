// maths/gmres.rs
//! Restarted right-preconditioned GMRES for general linear systems.
//!
//! # References
//!
//! - Saad and Schultz, *SIAM J. Sci. Stat. Comput.* **7**, 856 (1986),
//!   [doi:10.1137/0907058](https://doi.org/10.1137/0907058).

#[path = "cpu/gmres.rs"]
mod cpu;
mod deflate;
mod distributed;
#[cfg(feature = "gpu")]
#[path = "gpu/gmres.rs"]
mod gpu;

// Public type re-exports.
pub use cpu::{HostBasis, HostKrylov};

// Restricted type re-exports.
pub(crate) use distributed::ArnoldiRows;
#[cfg(feature = "gpu")]
pub(crate) use gpu::DeviceKrylov;

// Restricted function re-exports.
pub(crate) use deflate::deflate;

// Standard library imports.
use std::ops::Range;
use std::time::Instant;

// External crate imports.
use ndarray::{Array1, Array2, s};
use num_complex::Complex64;

// Crate-root imports.
use crate::NOCIScalar;

const SMALL: f64 = 1e-14_f64;
const PRINTSTRIDE: usize = 1usize;
/// Vector entries per Rayon task. Fixed, so every reduction sums in the same order whatever the
/// thread count.
const CHUNK: usize = 4096;

/// Result of a GMRES linear solve.
pub struct GMRESResult<V> {
    /// Approximate solution vector.
    pub x: V,
    /// Root-mean-square residual norm.
    pub residual_rms: f64,
    /// Number of GMRES iterations performed.
    pub iterations: usize,
    /// Whether the residual reached the requested tolerance.
    pub converged: bool,
}

/// Vector storage and arithmetic on which GMRES runs: host arrays, or vectors resident on a GPU.
/// Every operation GMRES performs on a vector of the system's length goes through this trait.
/// The small Hessenberg least-squares problem always stays on the host.
pub trait KrylovSpace<T: NOCIScalar> {
    /// Full system vector, or the local rows of an orthogonalised direction.
    type Vector;
    /// Orthonormal Arnoldi basis of one restart cycle.
    type Basis;

    /// Wait for queued operations at the boundaries of a timed product.
    /// Host operations already complete before returning.
    /// # Arguments:
    /// - `self`: Vector space used by the timed operation.
    /// # Returns:
    /// - `()`: All preceding operations have completed.
    fn synchronise(&self) {}

    /// Zero vector.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `n`: Vector length.
    /// # Returns:
    /// - `Self::Vector`: Zero vector of length `n`.
    fn zeros(
        &self,
        n: usize,
    ) -> Self::Vector;

    /// Length of a vector.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Vector.
    /// # Returns:
    /// - `usize`: Number of entries of `v`.
    fn length(
        &self,
        v: &Self::Vector,
    ) -> usize;

    /// Copy of a vector.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Vector to copy.
    /// # Returns:
    /// - `Self::Vector`: Independent copy of `v`.
    fn copy(
        &self,
        v: &Self::Vector,
    ) -> Self::Vector;

    /// Conjugated inner product `x^\dagger y`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `x`: Left vector.
    /// - `y`: Right vector.
    /// # Returns:
    /// - `T`: Inner product `x^\dagger y`.
    fn inner_product(
        &self,
        x: &Self::Vector,
        y: &Self::Vector,
    ) -> T;

    /// Euclidean norm.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Vector to norm.
    /// # Returns:
    /// - `f64`: Euclidean norm of `v`.
    fn vector_norm(
        &self,
        v: &Self::Vector,
    ) -> f64;

    /// Combine the local norms of the orthogonalised direction,
    /// `\lVert w\rVert = (\sum_p \lVert w_p\rVert^2)^{1/2}`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Rows of the direction held on this rank.
    /// # Returns:
    /// - `f64`: Norm of the full direction.
    fn direction_norm(
        &self,
        v: &Self::Vector,
    ) -> f64 {
        self.vector_norm(v)
    }

    /// Agree on the true residual norm before testing convergence or starting a cycle.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Replicated residual on this rank.
    /// # Returns:
    /// - `f64`: The same norm for every rank of a distributed solve.
    fn residual_norm(
        &self,
        v: &Self::Vector,
    ) -> f64 {
        self.vector_norm(v)
    }

    /// Scale a vector in place, `v \leftarrow a v`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `a`: Scale factor.
    /// - `v`: Vector to scale.
    /// # Returns:
    /// - `()`: Scales `v` in place.
    fn scale(
        &self,
        a: T,
        v: &mut Self::Vector,
    );

    /// Add a scaled vector in place, `y \leftarrow y + a x`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `a`: Scale factor.
    /// - `x`: Vector to add.
    /// - `y`: Vector to update.
    /// # Returns:
    /// - `()`: Updates `y` in place.
    fn scaled_add(
        &self,
        a: T,
        x: &Self::Vector,
        y: &mut Self::Vector,
    );

    /// Start the Arnoldi basis of a restart cycle with `q_0 = r / \beta`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `r`: Residual at the start of the cycle.
    /// - `beta`: Norm of `r`.
    /// - `capacity`: Largest number of basis vectors the cycle can hold.
    /// # Returns:
    /// - `Self::Basis`: Basis holding `q_0`.
    fn basis(
        &self,
        r: &Self::Vector,
        beta: f64,
        capacity: usize,
    ) -> Self::Basis;

    /// Normalise an orthogonalised Arnoldi vector and append it to the basis,
    /// `q_{k+1} = w / \lVert w\rVert`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `q`: Arnoldi basis.
    /// - `w`: Orthogonalised Arnoldi vector.
    /// - `norm`: Norm of `w`.
    /// # Returns:
    /// - `()`: Appends `q_{k+1}` to `q`.
    fn extend(
        &self,
        q: &mut Self::Basis,
        w: Self::Vector,
        norm: f64,
    );

    /// Apply the right preconditioner to one basis vector, `z_k = M^{-1} q_k`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `q`: Arnoldi basis.
    /// - `k`: Index of the basis vector.
    /// - `precondition`: Right preconditioner `M^{-1}`.
    /// # Returns:
    /// - `Self::Vector`: Preconditioned vector `z_k`.
    fn precondition<P>(
        &self,
        q: &Self::Basis,
        k: usize,
        precondition: &P,
    ) -> Self::Vector
    where
        P: Fn(&Self::Vector) -> Self::Vector;

    /// Orthogonalise an Arnoldi vector against the first `k + 1` basis vectors by classical
    /// Gram-Schmidt applied twice, `h = Q^\dagger w`, `w \leftarrow w - Q h`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `q`: Arnoldi basis.
    /// - `w`: Full Arnoldi vector on entry, orthogonalised local rows on return.
    /// - `k`: Current Arnoldi iteration in the restart cycle.
    /// # Returns:
    /// - `Vec<T>`: Hessenberg column `h_{jk}`, `j \le k`, the sum of both passes.
    fn orthogonalise(
        &self,
        q: &Self::Basis,
        w: &mut Self::Vector,
        k: usize,
    ) -> Vec<T>;

    /// Combine basis vectors, `u = \sum_j y_j q_j`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `q`: Arnoldi basis.
    /// - `y`: Expansion coefficients, one per leading basis vector.
    /// - `n`: Vector length.
    /// # Returns:
    /// - `Self::Vector`: Combination `u`.
    fn combine(
        &self,
        q: &Self::Basis,
        y: &[T],
        n: usize,
    ) -> Self::Vector;
}

/// Access one column of the local Arnoldi basis at a time without replicating the basis.
pub(crate) trait RestartSpace<T: NOCIScalar>: KrylovSpace<T> {
    /// Rotate the basis in place, `Q_{m+1} P_{k+1}`, retaining only its first `k+1` columns.
    /// # Arguments:
    /// - `self`: Vector space holding the basis.
    /// - `q`: Basis to rotate.
    /// - `change`: Columns of `P` in the old basis.
    /// # Returns:
    /// - `()`: The new basis replaces the first columns of `q`.
    fn rotate(
        &self,
        q: &mut Self::Basis,
        change: &Array2<T>,
    );

    /// Global rows resident on this rank, or all rows for a replicated basis.
    /// # Arguments:
    /// - `self`: Vector space with the current row distribution.
    /// - `n`: Global length of the vector.
    /// # Returns:
    /// - `Range<usize>`: Rows of the local part of a column.
    fn rows(
        &self,
        n: usize,
    ) -> Range<usize>;

    /// Read the assigned global rows of column `k` for a restart write.
    /// # Arguments:
    /// - `self`: Vector space holding the basis.
    /// - `q`: Basis to read.
    /// - `k`: Zero-based column index.
    /// - `rows`: Global rows assigned to this rank.
    /// # Returns:
    /// - Coefficients in global row order.
    fn column(
        &self,
        q: &Self::Basis,
        k: usize,
        rows: Range<usize>,
    ) -> Vec<T>;

    /// Restore column `k` from all its local entries.
    /// # Arguments:
    /// - `self`: Vector space holding the basis.
    /// - `q`: Basis to restore.
    /// - `k`: Zero-based column index.
    /// - `entries`: Local coefficients in global row order.
    /// # Returns:
    /// - `()`: The basis now contains columns zero through `k`.
    fn restore(
        &self,
        q: &mut Self::Basis,
        k: usize,
        entries: Vec<T>,
    );
}

/// Storage for a single restarted Arnoldi cycle. The preconditioned directions
/// `z_j = M^{-1} q_j` are not stored: the preconditioner is linear, so a correction
/// `\sum_j y_j z_j` is formed as `M^{-1} \sum_j y_j q_j`.
pub(crate) struct ArnoldiCycle<T: NOCIScalar, S: KrylovSpace<T>> {
    /// Orthonormal Arnoldi basis `q_j`.
    pub(crate) q: S::Basis,
    /// Upper Hessenberg matrix after Givens rotations.
    pub(crate) h: Array2<T>,
    /// Rotated residual right-hand side.
    pub(crate) g: Array1<T>,
    /// Givens cosines for the columns already reduced.
    pub(crate) cs: Vec<f64>,
    /// Givens sines for the same columns.
    pub(crate) sn: Vec<T>,
    /// Left rotation of the retained block. Empty in an ordinary cycle.
    pub(crate) leading: Array2<T>,
    /// Occupied columns including retained directions.
    pub(crate) kfinal: usize,
    /// Whether the last column produced a new direction.
    has_next: bool,
}

/// Points at which a caller can restore a cycle, save its active basis, or save its solution.
pub(crate) enum GMRESStage<'a, T: NOCIScalar, S: KrylovSpace<T>> {
    /// New cycle, before the first matrix-vector product.
    Start(&'a mut ArnoldiCycle<T, S>),
    /// An unfinished solve after one more Arnoldi column and its Givens rotation.
    Step(&'a ArnoldiCycle<T, S>),
    /// Updated solution with a recomputed true residual and optional retained subspace.
    Boundary(Option<&'a ArnoldiCycle<T, S>>),
}

/// Parameters for a single restarted Arnoldi cycle.
struct ArnoldiParams<'a> {
    /// Global norm of the true residual at the start of this cycle.
    beta: f64,
    /// Maximum number of columns in this cycle.
    inner_max: usize,
    /// Remaining applications, excluding any retained directions.
    remaining: usize,
    /// GMRES restart cycle index.
    restart_id: usize,
    /// Total number of GMRES iterations before this cycle.
    total_iter: usize,
    /// Square-root of the vector length.
    rms: f64,
    /// Wall-time for GMRES.
    gmres_start: &'a Instant,
}

/// Iteration table printed by `gmres`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GMRESPrint {
    /// No output.
    Silent,
    /// Residual estimates, true residuals and timings.
    Residual,
    /// As `Residual`, with the Hylleraas functional `-\Re(b^\dagger x) - \Re(x^\dagger r)` of the
    /// solution at every restart, where the true residual `r` is at hand.
    Hylleraas,
}

impl<T: NOCIScalar, S: KrylovSpace<T>> ArnoldiCycle<T, S> {
    /// Number of retained directions, which do not count as new operator applications.
    /// # Arguments:
    /// - `self`: Arnoldi cycle after a restart.
    /// # Returns:
    /// - `usize`: Number of retained directions.
    pub(crate) fn retained(&self) -> usize {
        self.leading.nrows().saturating_sub(1)
    }
}

/// Distribute the remainder over the first ranks, one extra row each.
/// # Arguments:
/// - `n`: Number of rows.
/// - `rank`: Zero-based rank.
/// - `size`: Number of ranks.
/// # Returns:
/// - `Range<usize>`: Consecutive rows owned by `rank`.
pub(crate) fn interval(
    n: usize,
    rank: usize,
    size: usize,
) -> Range<usize> {
    let start = rank * (n / size) + rank.min(n % size);
    start..start + n / size + usize::from(rank < n % size)
}

/// Print the GMRES iteration table header.
/// # Arguments:
/// - `print`: Table layout.
/// # Returns:
/// - `()`: Prints the GMRES iteration header to standard output.
fn print_gmres_header(print: GMRESPrint) {
    println!();
    println!("  GMRES solve");
    if print == GMRESPrint::Hylleraas {
        println!("  {}", "-".repeat(148));
        println!(
            "  {:>8} {:>8} {:>16} {:>16} {:>18} {:>18} {:>16} {:>16}",
            "restart",
            "iter",
            "Res (est.)",
            "Res (true)",
            "E2 (Hyl)",
            "dE (Hyl-Proj)",
            "Apply / s",
            "Elapsed / s"
        );
    } else {
        println!("  {}", "-".repeat(110));
        println!(
            "  {:>8} {:>8} {:>16} {:>16} {:>16} {:>16}",
            "restart", "iter", "Res (est.)", "Res (true)", "Apply / s", "Elapsed / s"
        );
    }
}

/// Print a single GMRES iteration summary line.
/// # Arguments:
/// - `print`: Table layout.
/// - `restart_id`: GMRES restart cycle index.
/// - `iter`: Total GMRES iteration index.
/// - `residual_est`: Arnoldi/Givens residual estimate for the current Krylov solve.
/// - `apply_secs`: Time to apply the right preconditioner and the operator on this iteration.
/// - `elapsed_secs`: Total elapsed GMRES wall time.
/// # Returns:
/// - `()`: Prints the GMRES iteration summary to standard output.
fn print_gmres_iteration(
    print: GMRESPrint,
    restart_id: usize,
    iter: usize,
    residual_est: f64,
    apply_secs: f64,
    elapsed_secs: f64,
) {
    if print == GMRESPrint::Hylleraas {
        println!(
            "  {:>8} {:>8} {:>16.8e} {:>16} {:>18} {:>18} {:>16.6} {:>16.6}",
            restart_id, iter, residual_est, "-", "-", "-", apply_secs, elapsed_secs
        );
    } else {
        println!(
            "  {:>8} {:>8} {:>16.8e} {:>16} {:>16.6} {:>16.6}",
            restart_id, iter, residual_est, "-", apply_secs, elapsed_secs
        );
    }
}

/// Print a single GMRES restart summary line using the true residual, with the Hylleraas
/// functional of the solution in the `Hylleraas` layout.
/// # Arguments:
/// - `space`: Vector space of the solve.
/// - `print`: Table layout.
/// - `restart_id`: GMRES restart cycle index.
/// - `iter`: Total GMRES iteration index after the restart.
/// - `system`: Right-hand side `b`, solution `x` and its true residual `r = b - A x`.
/// - `residual_true`: True residual RMS used for the convergence test.
/// - `elapsed_secs`: Total elapsed GMRES wall time.
/// # Returns:
/// - `()`: Prints the GMRES restart summary to standard output.
fn print_gmres_restart_summary<S, T>(
    space: &S,
    print: GMRESPrint,
    restart_id: usize,
    iter: usize,
    system: (&S::Vector, &S::Vector, &S::Vector),
    residual_true: f64,
    elapsed_secs: f64,
) where
    S: KrylovSpace<T>,
    T: NOCIScalar + Into<Complex64>,
{
    let (b, x, r) = system;

    match print {
        GMRESPrint::Silent => {}
        GMRESPrint::Residual => println!(
            "  {:>8} {:>8} {:>16} {:>16.8e} {:>16} {:>16.6}",
            restart_id, iter, "-", residual_true, "-", elapsed_secs
        ),
        GMRESPrint::Hylleraas => {
            // `E_{2,\text{Hyl}} = -\Re(b^\dagger x) - \Re(x^\dagger r)`; the residual term is the
            // difference from the projected second-order energy.
            let b_dot_x: Complex64 = space.inner_product(b, x).into();
            let x_dot_r: Complex64 = space.inner_product(x, r).into();
            let delta_hyl_proj = -x_dot_r.re;
            println!(
                "  {:>8} {:>8} {:>16} {:>16.8e} {:>18.10e} {:>18.10e} {:>16} {:>16.6}",
                restart_id,
                iter,
                "-",
                residual_true,
                -b_dot_x.re + delta_hyl_proj,
                delta_hyl_proj,
                "-",
                elapsed_secs
            );
        }
    }
}

/// Build the true residual `b - A x`.
/// # Arguments:
/// - `space`: Vector space of the solve.
/// - `apply`: Matrix-vector product callback.
/// - `b`: Right-hand side vector.
/// - `x`: Current solution vector.
/// # Returns:
/// - `S::Vector`: True residual vector.
fn true_residual<S, F, T>(
    space: &S,
    apply: &mut F,
    b: &S::Vector,
    x: &S::Vector,
) -> S::Vector
where
    S: KrylovSpace<T>,
    F: FnMut(&S::Vector) -> S::Vector,
    T: NOCIScalar,
{
    // `r = b - A x`, formed in place as `r = -(A x) + b`.
    let mut r = apply(x);
    space.scale(T::from_real(-1.0), &mut r);
    space.scaled_add(T::from_real(1.0), b, &mut r);

    r
}

/// Apply all previous Givens rotations to the current Hessenberg column.
/// # Arguments:
/// - `h`: Hessenberg matrix to update.
/// - `leading`: Left rotation reducing the retained block.
/// - `cs`: Cosines of previous Givens rotations.
/// - `sn`: Sines of previous Givens rotations.
/// - `k`: Current Arnoldi iteration in the restart cycle.
/// # Returns:
/// - `()`: Updates the current column of `h` in place.
fn apply_previous_givens<T: NOCIScalar>(
    h: &mut Array2<T>,
    leading: &Array2<T>,
    cs: &[f64],
    sn: &[T],
    k: usize,
) {
    let n = leading.nrows();
    if n > 0 {
        let head = leading.dot(&h.slice(s![..n, k]));
        h.slice_mut(s![..n, k]).assign(&head);
    }
    for j in n.saturating_sub(1)..k {
        let csj = T::from_real(cs[j]);
        let temp = csj * h[(j, k)] + sn[j] * h[(j + 1, k)];
        h[(j + 1, k)] = -sn[j].conj() * h[(j, k)] + csj * h[(j + 1, k)];
        h[(j, k)] = temp;
    }
}

/// Build and apply the next Givens rotation.
/// # Arguments:
/// - `h`: Hessenberg matrix to update.
/// - `cs`: Cosines of Givens rotations.
/// - `sn`: Sines of Givens rotations.
/// - `g`: Rotated residual right-hand side.
/// - `k`: Current Arnoldi iteration in the restart cycle.
/// # Returns:
/// - `()`: Updates `h`, `cs`, `sn`, and `g` in place.
fn apply_current_givens<T: NOCIScalar>(
    h: &mut Array2<T>,
    cs: &mut [f64],
    sn: &mut [T],
    g: &mut Array1<T>,
    k: usize,
) {
    let x = h[(k, k)];
    let y = h[(k + 1, k)];
    let ax = x.abs();
    let ay = y.abs();
    let denom = (ax * ax + ay * ay).sqrt();

    // Choose the complex Givens rotation that annihilates `H_{k+1,k}`;
    // use the identity when both inputs are numerically zero.
    if denom > SMALL {
        cs[k] = ax / denom;
        sn[k] = if ax > SMALL {
            T::from_real(cs[k]) * y.conj() / x.conj()
        } else {
            T::from_real(1.0)
        };
    } else {
        cs[k] = 1.0;
        sn[k] = T::from_real(0.0);
    }

    let csk = T::from_real(cs[k]);
    let snk = sn[k];

    // Apply the same unitary 2x2 rotation to the Hessenberg column and
    // residual right-hand side so the least-squares problem stays equivalent.
    let h0 = h[(k, k)];
    let h1 = h[(k + 1, k)];
    h[(k, k)] = csk * h0 + snk * h1;
    h[(k + 1, k)] = -snk.conj() * h0 + csk * h1;

    let g0 = g[k];
    let g1 = g[k + 1];
    g[k] = csk * g0 + snk * g1;
    g[k + 1] = -snk.conj() * g0 + csk * g1;
}

/// Run one restarted Arnoldi cycle for a callback-defined right-preconditioned GMRES operator.
/// # Arguments:
/// - `space`: Vector space of the solve.
/// - `apply`: Matrix-vector product callback.
/// - `precondition`: Right-preconditioner callback.
/// - `rtrue`: True residual at the start of the restart cycle.
/// - `params`: Parameters for the current Arnoldi cycle.
/// - `retained`: Compressed basis and reduced problem from the preceding cycle.
/// - `tol`: Residual RMS tolerance.
/// - `print`: Table layout of each printed Arnoldi iteration.
/// - `checkpoint`: Restore a saved cycle or stop after a completed inner step.
/// # Returns:
/// - `Option<ArnoldiCycle>`: Completed cycle, or `None` when saved mid-cycle.
#[allow(clippy::too_many_arguments)]
fn run_arnoldi_cycle<S, F, P, T>(
    space: &S,
    apply: &mut F,
    precondition: &P,
    rtrue: &S::Vector,
    params: &ArnoldiParams<'_>,
    retained: Option<ArnoldiCycle<T, S>>,
    tol: f64,
    print: GMRESPrint,
    mut checkpoint: impl FnMut(GMRESStage<'_, T, S>) -> bool,
) -> Option<ArnoldiCycle<T, S>>
where
    S: KrylovSpace<T>,
    F: FnMut(&S::Vector) -> S::Vector,
    P: Fn(&S::Vector) -> S::Vector,
    T: NOCIScalar + Into<Complex64>,
{
    let mut cycle = retained.unwrap_or_else(|| {
        let beta = params.beta;
        let zero = T::from_real(0.0);
        let m = params.inner_max;
        let mut g = Array1::from_elem(m + 1, zero);
        g[0] = T::from_real(beta);
        ArnoldiCycle {
            q: space.basis(rtrue, beta, m + 1),
            h: Array2::from_elem((m + 1, m), zero),
            g,
            cs: vec![0.0; m],
            sn: vec![zero; m],
            leading: Array2::zeros((0, 0)),
            kfinal: 0,
            has_next: true,
        }
    });
    checkpoint(GMRESStage::Start(&mut cycle));
    let retained = cycle.retained();
    let end = cycle
        .cs
        .len()
        .min(params.remaining.saturating_add(retained));

    for k in cycle.kfinal..end {
        let ArnoldiCycle {
            q,
            h: h_rot,
            g,
            cs,
            sn,
            kfinal,
            leading,
            has_next,
        } = &mut cycle;
        // Time the full Arnoldi product `A M^{-1} q_k`. Only the reporting rank
        // needs to wait for queued GPU work at the two timing boundaries.
        if print != GMRESPrint::Silent {
            space.synchronise();
        }
        let t_apply = Instant::now();
        let z = space.precondition(q, k, precondition);
        let mut w = apply(&z);
        if print != GMRESPrint::Silent {
            space.synchronise();
        }
        let apply_secs = t_apply.elapsed().as_secs_f64();

        // Orthogonalise `A M^{-1} q_k` against the basis, filling the raw Hessenberg column.
        let column = space.orthogonalise(q, &mut w, k);
        for (j, &hjk) in column.iter().enumerate() {
            h_rot[(j, k)] += hjk;
        }

        // Normalise the new direction and append it to the Krylov basis if non-zero.
        let h_next = space.direction_norm(&w);
        h_rot[(k + 1, k)] = T::from_real(h_next);
        *has_next = h_next > SMALL;
        if *has_next {
            space.extend(q, w, h_next);
        }

        // Update the small least-squares problem with Givens rotations.
        apply_previous_givens(h_rot, leading, cs, sn, k);
        apply_current_givens(h_rot, cs, sn, g, k);

        *kfinal = k + 1;

        // Cheap GMRES residual estimate from the rotated least-squares RHS.
        let residual_est = g[k + 1].abs() / params.rms;
        let iter = params.total_iter + (k + 1 - retained);

        if print != GMRESPrint::Silent
            && (k == 0 || iter.is_multiple_of(PRINTSTRIDE) || residual_est <= tol)
        {
            print_gmres_iteration(
                print,
                params.restart_id,
                iter,
                residual_est,
                apply_secs,
                params.gmres_start.elapsed().as_secs_f64(),
            );
        }

        if residual_est <= tol || h_next <= SMALL {
            break;
        }
        if checkpoint(GMRESStage::Step(&cycle)) {
            return None;
        }
    }

    Some(cycle)
}

/// Update the solution vector with the right-preconditioned Krylov correction,
/// `x \leftarrow x + M^{-1} \sum_j y_j q_j`.
/// # Arguments:
/// - `space`: Vector space of the solve.
/// - `x`: Solution vector to update in place.
/// - `q`: Arnoldi basis vectors.
/// - `y`: Krylov expansion coefficients.
/// - `precondition`: Right preconditioner `M^{-1}`.
/// - `n`: Vector length.
/// # Returns:
/// - `()`: Updates `x` in place.
fn update_solution<S, P, T>(
    space: &S,
    x: &mut S::Vector,
    q: &S::Basis,
    y: &Array1<T>,
    precondition: &P,
    n: usize,
) where
    S: KrylovSpace<T>,
    P: Fn(&S::Vector) -> S::Vector,
    T: NOCIScalar,
{
    if y.is_empty() {
        return;
    }

    // `x \leftarrow x + M^{-1} u` with `u = \sum_j y_j q_j`, preconditioning once by linearity.
    let u = space.combine(q, y.as_slice().expect("coefficients are contiguous"), n);
    let correction = precondition(&u);
    space.scaled_add(T::from_real(1.0), &correction, x);
}

/// Solve the small upper-triangular least-squares problem after Arnoldi.
/// # Arguments:
/// - `h`: Rotated Hessenberg matrix.
/// - `g`: Rotated residual right-hand side.
/// - `kfinal`: Number of Arnoldi iterations completed in the current cycle.
/// # Returns:
/// - `Array1<T>`: Least-squares coefficients in the Krylov basis.
fn back_solve<T: NOCIScalar>(
    h: &Array2<T>,
    g: &Array1<T>,
    kfinal: usize,
) -> Array1<T> {
    let mut y = Array1::<T>::from_elem(kfinal, T::from_real(0.0));

    // Back-substitute through the rotated upper-triangular Hessenberg block;
    // zero pivots yield zero coefficients for dependent Krylov directions.
    for ii in 0..kfinal {
        let i = kfinal - 1 - ii;
        let mut rhs = g[i];

        for j in (i + 1)..kfinal {
            rhs -= h[(i, j)] * y[j];
        }

        y[i] = if h[(i, i)].abs() > SMALL {
            rhs / h[(i, i)]
        } else {
            T::from_real(0.0)
        };
    }

    y
}

/// Solve a linear system using restarted GMRES with a callback-defined right preconditioner.
/// # Arguments:
/// - `space`: Vector space of the solve, such as `HostKrylov` for host arrays.
/// - `apply`: Matrix-vector product callback.
/// - `precondition`: Linear right preconditioner `M^{-1}`. Linearity lets each cycle keep only
///   the Arnoldi basis and precondition the combined correction once.
/// - `system`: Right-hand side `b` and the initial guess `x_0`, zero when `None`.
/// - `restart`: Krylov dimension of each restart cycle.
/// - `max_iter`: Maximum total number of iterations.
/// - `tol`: Residual RMS tolerance, accepted only on the true residual.
/// - `print`: Iteration table to print, if any.
/// # Returns:
/// - `GMRESResult<S::Vector>`: Approximate solution vector together with final residual RMS,
///   number of iterations performed, and convergence flag.
#[allow(clippy::too_many_arguments)]
pub fn gmres<S, F, P, T>(
    space: &S,
    apply: F,
    precondition: P,
    system: (&S::Vector, Option<&S::Vector>),
    restart: usize,
    max_iter: usize,
    tol: f64,
    print: GMRESPrint,
) -> GMRESResult<S::Vector>
where
    S: KrylovSpace<T>,
    F: FnMut(&S::Vector) -> S::Vector,
    P: Fn(&S::Vector) -> S::Vector,
    T: NOCIScalar + Into<Complex64>,
{
    gmres_with_restart(
        space,
        apply,
        precondition,
        system,
        restart,
        max_iter,
        tol,
        print,
        (0, 0),
        |_, _| false,
        |_, _, _, _, _| false,
    )
}

/// Continue GMRES from a completed or interrupted cycle.
/// # Arguments:
/// - `space`, `apply`, `precondition`, `system`, `restart`, `max_iter`, `tol`, `print`: As in `gmres`.
/// - `start`: Iterations and complete cycles already performed on this system.
/// - `compress`: Reduce a completed Arnoldi cycle, returning whether to keep it.
/// - `checkpoint`: Given the cumulative iteration and cycle counts, true RMS residual and
///   solution and stage, return whether to leave the solver. Inside a cycle the counts,
///   solution and residual refer to its start.
/// # Returns:
/// - `GMRESResult<S::Vector>`: Current solution and cumulative iteration count.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gmres_with_restart<S, F, P, T>(
    space: &S,
    mut apply: F,
    precondition: P,
    system: (&S::Vector, Option<&S::Vector>),
    restart: usize,
    max_iter: usize,
    tol: f64,
    print: GMRESPrint,
    start: (usize, usize),
    mut compress: impl FnMut(&mut ArnoldiCycle<T, S>, &S::Vector) -> bool,
    mut checkpoint: impl FnMut(usize, usize, f64, &S::Vector, GMRESStage<'_, T, S>) -> bool,
) -> GMRESResult<S::Vector>
where
    S: KrylovSpace<T>,
    F: FnMut(&S::Vector) -> S::Vector,
    P: Fn(&S::Vector) -> S::Vector,
    T: NOCIScalar + Into<Complex64>,
{
    let gmres_start = Instant::now();
    let (b, x0) = system;
    let (mut total_iter, mut restart_id) = start;
    let n = space.length(b);

    // Start from the guess, or from zero without one.
    let mut x = match x0 {
        Some(x0) => space.copy(x0),
        None => space.zeros(n),
    };

    if print != GMRESPrint::Silent {
        print_gmres_header(print);
    }

    // Empty systems are already solved.
    if n == 0 {
        return GMRESResult {
            x,
            residual_rms: 0.0,
            iterations: total_iter,
            converged: true,
        };
    }

    let rms = (n as f64).sqrt();

    // The true residual of the initial guess is `b - A x_0`, which is `b` itself for `x_0 = 0`.
    let mut rtrue = match x0 {
        Some(_) => true_residual(space, &mut apply, b, &x),
        None => space.copy(b),
    };
    let mut beta = space.residual_norm(&rtrue);
    let mut residual_rms = beta / rms;

    if print != GMRESPrint::Silent {
        print_gmres_restart_summary(
            space,
            print,
            restart_id,
            total_iter,
            (b, &x, &rtrue),
            residual_rms,
            gmres_start.elapsed().as_secs_f64(),
        );
    }

    // Accept the initial guess if it already satisfies the true residual tolerance.
    if residual_rms <= tol || total_iter >= max_iter {
        checkpoint(
            total_iter,
            restart_id,
            residual_rms,
            &x,
            GMRESStage::Boundary(None),
        );
        return GMRESResult {
            x,
            residual_rms,
            iterations: total_iter,
            converged: residual_rms <= tol,
        };
    }

    let mut retained = None;
    while total_iter < max_iter {
        // Stop if the residual is numerically zero.
        if beta <= SMALL {
            residual_rms = beta / rms;

            if print != GMRESPrint::Silent {
                print_gmres_restart_summary(
                    space,
                    print,
                    restart_id,
                    total_iter,
                    (b, &x, &rtrue),
                    residual_rms,
                    gmres_start.elapsed().as_secs_f64(),
                );
            }

            checkpoint(
                total_iter,
                restart_id,
                residual_rms,
                &x,
                GMRESStage::Boundary(None),
            );
            return GMRESResult {
                x,
                residual_rms,
                iterations: total_iter,
                converged: residual_rms <= tol,
            };
        }

        // Build one Krylov subspace for the right-preconditioned operator A P^{-1}.
        let remaining = max_iter - total_iter;
        let arnoldi_params = ArnoldiParams {
            beta,
            inner_max: if start.1 > 0 {
                restart
            } else {
                restart.min(remaining)
            },
            remaining,
            restart_id,
            total_iter,
            rms,
            gmres_start: &gmres_start,
        };

        let Some(mut cycle) = run_arnoldi_cycle(
            space,
            &mut apply,
            &precondition,
            &rtrue,
            &arnoldi_params,
            retained.take(),
            tol,
            print,
            |stage| checkpoint(total_iter, restart_id, residual_rms, &x, stage),
        ) else {
            // The saved cycle contains the pending correction. Do not form it twice.
            break;
        };

        // Solve the small least-squares problem in the Krylov basis.
        let y = back_solve(&cycle.h, &cycle.g, cycle.kfinal);

        // Apply the right-preconditioned Krylov correction.
        update_solution(space, &mut x, &cycle.q, &y, &precondition, n);

        total_iter += cycle.kfinal - cycle.retained();

        // Recompute the true residual after each restart as the Arnoldi residual is only an estimate.
        rtrue = true_residual(space, &mut apply, b, &x);
        beta = space.residual_norm(&rtrue);
        residual_rms = beta / rms;

        if print != GMRESPrint::Silent {
            print_gmres_restart_summary(
                space,
                print,
                restart_id,
                total_iter,
                (b, &x, &rtrue),
                residual_rms,
                gmres_start.elapsed().as_secs_f64(),
            );
        }

        restart_id += 1;

        // Only a full, unconverged cycle can contribute a deflated restart. Reuse its
        // allocation so that two large bases never coexist.
        if total_iter < max_iter
            && residual_rms > tol
            && cycle.has_next
            && cycle.kfinal == restart
            && compress(&mut cycle, &rtrue)
        {
            if print != GMRESPrint::Silent {
                println!("  Retained vectors:   {}", cycle.retained());
            }
            retained = Some(cycle);
        }
        if checkpoint(
            total_iter,
            restart_id,
            residual_rms,
            &x,
            GMRESStage::Boundary(retained.as_ref()),
        ) || residual_rms <= tol
        {
            break;
        }
    }

    GMRESResult {
        x,
        residual_rms,
        iterations: total_iter,
        converged: residual_rms <= tol,
    }
}

/// Recover one real or complex entry from an MPI buffer.
/// # Arguments:
/// - `lanes`: Real part followed by the imaginary part for a complex scalar.
/// # Returns:
/// - `T`: Corresponding scalar.
/// # Panics
/// - If the scalar has no real component.
fn from_lanes<T: NOCIScalar>(lanes: &[f64]) -> T {
    T::from_real(lanes[0]) + T::from_imag(lanes.get(1).copied().unwrap_or(0.0))
}
