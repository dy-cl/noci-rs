// maths/cpu/wick.rs
//! Structural matrix operations are generic over `T: Copy` and therefore work for scalar and
//! packed entries without separate SIMD wrappers. Arithmetic reductions use distinct scalar and
//! packed implementations because they require different arithmetic traits and numerical paths.

// External crate imports.
#[cfg(feature = "gnocc")]
use ndarray::Array2;
use ndarray::ArrayView2;

// Crate-root imports.
use crate::NOCIScalar;
use crate::maths::Simd;

/// Calculate a runtime-rank determinant coefficient for an occupation bitstring.
/// NOCC supplies both the occupation mask and electron count at runtime, so this composed helper
/// has no fixed-rank or packed caller.
/// # Arguments:
/// - `c`: Orbital coefficient matrix in an orthonormal basis.
/// - `mask`: Occupation bitstring.
/// - `nel`: Number of occupied orbitals.
/// # Returns
/// - `T`: Determinant coefficient for the occupied rows and first `nel` columns.
#[cfg(feature = "gnocc")]
pub(crate) fn det_occupied_minor_dynamic<T: NOCIScalar>(
    c: &Array2<T>,
    mask: u128,
    nel: usize,
) -> T {
    // Decode the occupied rows in orbital order so the determinant has the same orientation as
    // the occupation bitstring.
    let mut rows = Vec::with_capacity(nel);

    for p in 0..c.nrows() {
        if ((mask >> p) & 1) == 1 {
            rows.push(p);
        }
    }

    // Materialise the occupied-row, leading-column square minor in row-major order.
    let mut matrix = Vec::with_capacity(nel * nel);
    for &row in &rows {
        for col in 0..nel {
            matrix.push(c[(row, col)]);
        }
    }

    // NOCC supplies `nel` at runtime, so this composed helper deliberately uses the dynamic
    // determinant path rather than introducing a rank dispatcher here.
    let mut lu = vec![T::from_real(0.0); nel * nel];
    det_dynamic(&mut lu, matrix.as_slice(), nel).unwrap_or_else(|| T::from_real(0.0))
}

/// Construct the rank-`L` contraction determinant.
/// `D_{ij} = X_{r_i c_j}` for `i >= j`, and `D_{ij} = Y_{r_i c_j}` for `i < j`.
/// Entry selection only copies `T`, so the same implementation accepts scalar or packed values.
/// # Arguments:
/// - `d`: Row-major `L x L` determinant storage.
/// - `x`: Lower-triangle and diagonal contraction matrix `X`.
/// - `y`: Upper-triangle contraction matrix `Y`.
/// - `rows`: Row labels `r_i`.
/// - `cols`: Column labels `c_j`.
/// # Returns
/// - `()`: Writes the contraction determinant into `d`.
#[inline(always)]
pub fn build_d_const<T: Copy, const L: usize>(
    d: &mut [T],
    x: &ArrayView2<T>,
    y: &ArrayView2<T>,
    rows: &[usize],
    cols: &[usize],
) {
    // Cache ndarray strides and base pointers once; orbital labels then map directly to matrix
    // offsets inside the fixed-rank loops.
    let xstr = x.strides();
    let ystr = y.strides();
    let xptr = x.as_ptr();
    let yptr = y.as_ptr();

    unsafe {
        for i in 0..L {
            let row = *rows.get_unchecked(i) as isize;
            let xr = row * xstr[0];
            let yr = row * ystr[0];
            let base = i * L;

            // The diagonal and lower triangle use `X` contractions.
            for j in 0..=i {
                let col = *cols.get_unchecked(j) as isize;
                *d.get_unchecked_mut(base + j) = *xptr.offset(xr + col * xstr[1]);
            }

            // The strict upper triangle uses `Y` contractions.
            for j in (i + 1)..L {
                let col = *cols.get_unchecked(j) as isize;
                *d.get_unchecked_mut(base + j) = *yptr.offset(yr + col * ystr[1]);
            }
        }
    }
}

/// Construct a runtime-rank contraction determinant.
/// `D_{ij} = X_{r_i c_j}` for `i >= j`, and `D_{ij} = Y_{r_i c_j}` for `i < j`.
/// Entry selection only copies `T`, so the same implementation accepts scalar or packed values.
/// # Arguments:
/// - `d`: Row-major determinant storage.
/// - `l`: Runtime determinant rank.
/// - `x`: Lower-triangle and diagonal contraction matrix `X`.
/// - `y`: Upper-triangle contraction matrix `Y`.
/// - `rows`: Row labels.
/// - `cols`: Column labels.
/// # Returns
/// - `()`: Writes the contraction determinant into `d`.
#[inline(always)]
pub fn build_d_dynamic<T: Copy>(
    d: &mut [T],
    l: usize,
    x: &ArrayView2<T>,
    y: &ArrayView2<T>,
    rows: &[usize],
    cols: &[usize],
) {
    // The runtime path uses the same fill convention as `build_d_const`, but carries `l` as the
    // matrix stride because ranks above `MAXEXCIT` are not monomorphised.
    let xstr = x.strides();
    let ystr = y.strides();
    let xptr = x.as_ptr();
    let yptr = y.as_ptr();

    unsafe {
        for i in 0..l {
            let row = *rows.get_unchecked(i) as isize;
            let xr = row * xstr[0];
            let yr = row * ystr[0];
            let base = i * l;

            // Copy the diagonal and lower triangle from `X`.
            for j in 0..=i {
                let col = *cols.get_unchecked(j) as isize;
                *d.get_unchecked_mut(base + j) = *xptr.offset(xr + col * xstr[1]);
            }

            // Copy the strict upper triangle from `Y`.
            for j in (i + 1)..l {
                let col = *cols.get_unchecked(j) as isize;
                *d.get_unchecked_mut(base + j) = *yptr.offset(yr + col * ystr[1]);
            }
        }
    }
}

/// Select each column of a runtime-rank matrix from `det0` or `det1`.
/// Bit `c` selects the source of column `c`.
/// Column selection only copies `T`, so the same implementation accepts scalar or packed values.
/// # Arguments:
/// - `d`: Mixed row-major matrix to write.
/// - `det0`: Matrix supplying columns whose bits are zero.
/// - `det1`: Matrix supplying columns whose bits are one.
/// - `l`: Runtime matrix rank.
/// - `bits`: Packed column-selection bitstring.
/// # Returns
/// - `()`: Writes the mixed matrix into `d`.
#[inline(always)]
pub fn mix_columns_dynamic<T: Copy>(
    d: &mut [T],
    det0: &[T],
    det1: &[T],
    l: usize,
    bits: u64,
) {
    unsafe {
        // This is the runtime-rank form of the same column-wise selection performed above.
        for row in 0..l {
            let base = row * l;

            for col in 0..l {
                let index = base + col;
                *d.get_unchecked_mut(index) = if ((bits >> col) & 1) != 0 {
                    *det1.get_unchecked(index)
                } else {
                    *det0.get_unchecked(index)
                };
            }
        }
    }
}

/// Construct the first minor obtained by deleting one row and one column from an `L x L` matrix.
/// Minor construction only copies `T`, so the same implementation accepts scalar or packed values.
/// # Arguments:
/// - `out`: Row-major `(L - 1) x (L - 1)` minor storage.
/// - `matrix`: Input row-major `L x L` matrix.
/// - `removed_row`: Removed row.
/// - `removed_col`: Removed column.
/// # Returns
/// - `()`: Writes the first minor into `out`.
#[inline(always)]
pub fn minor_const<T: Copy, const L: usize>(
    out: &mut [T],
    matrix: &[T],
    removed_row: usize,
    removed_col: usize,
) {
    // The first minor of a scalar matrix has no stored entries when its source order is zero or
    // one; callers evaluate the empty determinant separately.
    if L <= 1 {
        return;
    }

    // Compact retained rows and columns into a contiguous `(L - 1) x (L - 1)` matrix.
    let mut minor_row = 0usize;

    for row in 0..L {
        if row == removed_row {
            continue;
        }

        let mut minor_col = 0usize;

        for col in 0..L {
            if col == removed_col {
                continue;
            }

            unsafe {
                *out.get_unchecked_mut(minor_row * (L - 1) + minor_col) =
                    *matrix.get_unchecked(row * L + col);
            }

            minor_col += 1;
        }

        minor_row += 1;
    }
}

/// Construct the first minor obtained by deleting one row and one column from a runtime-rank
/// square matrix.
/// Minor construction only copies `T`, so the same implementation accepts scalar or packed values.
/// # Arguments:
/// - `out`: Row-major minor storage.
/// - `matrix`: Input row-major square matrix.
/// - `l`: Runtime matrix rank.
/// - `removed_row`: Removed row.
/// - `removed_col`: Removed column.
/// # Returns
/// - `()`: Writes the first minor into `out`.
#[inline(always)]
pub fn minor_dynamic<T: Copy>(
    out: &mut [T],
    matrix: &[T],
    l: usize,
    removed_row: usize,
    removed_col: usize,
) {
    // Preserve the fixed-rank empty-minor convention for a runtime source order.
    if l <= 1 {
        return;
    }

    // Source coordinates use stride `l`; output coordinates count only retained entries.
    let mut minor_row = 0usize;

    for row in 0..l {
        if row == removed_row {
            continue;
        }

        let mut minor_col = 0usize;

        for col in 0..l {
            if col == removed_col {
                continue;
            }

            unsafe {
                *out.get_unchecked_mut(minor_row * (l - 1) + minor_col) =
                    *matrix.get_unchecked(row * l + col);
            }

            minor_col += 1;
        }

        minor_row += 1;
    }
}

/// Construct the second minor obtained by deleting two rows and two columns from an `L x L`
/// matrix.
/// Minor construction only copies `T`, so the same implementation accepts scalar or packed values.
/// # Arguments:
/// - `out`: Row-major `(L - 2) x (L - 2)` second-minor storage.
/// - `matrix`: Input row-major `L x L` matrix.
/// - `row0`: First removed row.
/// - `row1`: Second removed row.
/// - `col0`: First removed column.
/// - `col1`: Second removed column.
/// # Returns
/// - `()`: Writes the second minor into `out`.
#[inline(always)]
pub fn second_minor_const<T: Copy, const L: usize>(
    out: &mut [T],
    matrix: &[T],
    row0: usize,
    row1: usize,
    col0: usize,
    col1: usize,
) {
    // Orders zero, one and two have an empty second minor, whose determinant is handled as one by
    // the determinant evaluator.
    if L <= 2 {
        return;
    }

    // `minor_row` and `minor_col` compact the retained entries while source coordinates continue
    // to use the original `L x L` stride.
    let mut minor_row = 0usize;

    for row in 0..L {
        if row == row0 || row == row1 {
            continue;
        }

        let mut minor_col = 0usize;

        for col in 0..L {
            if col == col0 || col == col1 {
                continue;
            }

            unsafe {
                *out.get_unchecked_mut(minor_row * (L - 2) + minor_col) =
                    *matrix.get_unchecked(row * L + col);
            }

            minor_col += 1;
        }

        minor_row += 1;
    }
}

/// Construct the second minor obtained by deleting two rows and two columns from a runtime-rank
/// square matrix.
/// Minor construction only copies `T`, so the same implementation accepts scalar or packed values.
/// # Arguments:
/// - `out`: Row-major second-minor storage.
/// - `matrix`: Input row-major square matrix.
/// - `l`: Runtime matrix rank.
/// - `row0`: First removed row.
/// - `row1`: Second removed row.
/// - `col0`: First removed column.
/// - `col1`: Second removed column.
/// # Returns
/// - `()`: Writes the second minor into `out`.
#[inline(always)]
pub fn second_minor_dynamic<T: Copy>(
    out: &mut [T],
    matrix: &[T],
    l: usize,
    row0: usize,
    row1: usize,
    col0: usize,
    col1: usize,
) {
    // Runtime ranks below three likewise have an empty second minor.
    if l <= 2 {
        return;
    }

    // Compact retained rows and columns while indexing the input with its runtime stride.
    let mut minor_row = 0usize;
    for row in 0..l {
        if row == row0 || row == row1 {
            continue;
        }

        let mut minor_col = 0usize;
        for col in 0..l {
            if col == col0 || col == col1 {
                continue;
            }

            unsafe {
                *out.get_unchecked_mut(minor_row * (l - 2) + minor_col) =
                    *matrix.get_unchecked(row * l + col);
            }
            minor_col += 1;
        }
        minor_row += 1;
    }
}

/// Compute independent determinants of packed compile-time `N x N` matrices using the
/// Faddeev-LeVerrier recurrence.
/// # Arguments:
/// - `matrix`: Row-major packed matrix entries.
/// # Returns
/// - `V`: Packed determinants, one independent determinant per SIMD lane.
#[inline(always)]
pub(crate) fn det_const<V: Simd<LANES>, const LANES: usize, const N: usize, const D: usize>(
    matrix: &[V]
) -> V {
    // Every lane follows the scalar recurrence independently, including the empty determinant.
    if N == 0 {
        return V::one();
    }

    let zero = V::zero();
    let one = V::one();
    let mut b = [zero; D];
    let mut product = [zero; D];

    // Start every packed recurrence with `B_0 = I`.
    for i in 0..N {
        b[i * N + i] = one;
    }

    for k in 1..=N {
        // Form packed `A B_{k-1}` with fused lane-local products and no shared pivot decision.
        product.fill(zero);

        for row in 0..N {
            for col in 0..N {
                let mut value = zero;

                for inner in 0..N {
                    value = V::madd(value, matrix[row * N + inner], b[inner * N + col]);
                }

                product[row * N + col] = value;
            }
        }

        // Compute packed `c_k = -tr(A B_{k-1}) / k`.
        let mut trace = zero;

        for i in 0..N {
            trace = V::add(trace, product[i * N + i]);
        }

        let coefficient = V::scale_real(trace, -1.0 / k as f64);

        // Convert the final characteristic coefficient to one determinant per lane.
        if k == N {
            return if (N & 1) == 0 {
                coefficient
            } else {
                V::sub(zero, coefficient)
            };
        }

        // Advance every lane with `B_k = A B_{k-1} + c_k I`.
        b.copy_from_slice(&product);

        for i in 0..N {
            let index = i * N + i;
            b[index] = V::add(b[index], coefficient);
        }
    }

    unreachable!()
}

/// Compute a determinant for a runtime-rank square matrix by complete-pivot LU.
/// This path evaluates one scalar matrix because packed lanes cannot share pivot decisions.
/// # Arguments:
/// - `lu`: Scratch matrix used by the factorisation.
/// - `matrix`: Input row-major square matrix.
/// - `n`: Runtime matrix rank.
/// # Returns
/// - `Option<T>`: Determinant, zero for a singular matrix, or `None` for non-finite arithmetic.
pub fn det_dynamic<T: NOCIScalar>(
    lu: &mut [T],
    matrix: &[T],
    n: usize,
) -> Option<T> {
    // Validate the runtime shape and caller-owned scratch before slicing.
    let nn = n.checked_mul(n)?;

    if matrix.len() < nn || lu.len() < nn {
        return None;
    }

    // `\det A = \det P \det Q \prod_k U_{kk}`, one for the empty matrix.
    let lu = &mut lu[..nn];
    lu.copy_from_slice(&matrix[..nn]);
    let mut determinant = T::from_real(lu_complete_in_place(lu, None, n)?);

    for k in 0..n {
        determinant *= lu[k * n + k];
    }

    if determinant.abs().is_finite() {
        Some(determinant)
    } else {
        None
    }
}

/// Factorise `P A Q = L U` by complete pivoting in caller-owned row-major storage, the strict lower
/// triangle receiving the unit lower `L` and the rest `U`. Each pivot is the largest entry of the
/// block still to be eliminated, so every multiplier is at most one in magnitude, and a zero pivot
/// means that block, and with it the rest of `U`, is zero.
/// # Arguments:
/// - `lu`: Runtime-rank matrix overwritten by its factors.
/// - `perm`: When present, receives the row order of `P` in its first `n` entries and the column
///   order of `Q` in the next `n`, so that `(P A Q)_{ij} = A_{perm_i, perm_{n + j}}`.
/// - `n`: Runtime matrix rank.
/// # Returns
/// - `Option<f64>`: The sign `\det P \det Q`, or `None` for a non-finite entry.
fn lu_complete_in_place<T: NOCIScalar>(
    lu: &mut [T],
    mut perm: Option<&mut [usize]>,
    n: usize,
) -> Option<f64> {
    // Start from the identity orders.
    if let Some(perm) = perm.as_deref_mut() {
        for i in 0..n {
            perm[i] = i;
            perm[n + i] = i;
        }
    }

    let mut sign = 1.0;

    for k in 0..n {
        // The largest entry of the remaining block is the pivot.
        let (mut prow, mut pcol, mut pabs) = (k, k, 0.0);

        for row in k..n {
            for col in k..n {
                let value = lu[row * n + col].abs();

                if !value.is_finite() {
                    return None;
                }

                if value > pabs {
                    (prow, pcol, pabs) = (row, col, value);
                }
            }
        }

        if pabs == 0.0 {
            break;
        }

        // Bring the pivot to `(k, k)`, recording the orders and the sign of each exchange.
        if prow != k {
            for col in 0..n {
                lu.swap(k * n + col, prow * n + col);
            }

            if let Some(perm) = perm.as_deref_mut() {
                perm.swap(k, prow);
            }

            sign = -sign;
        }

        if pcol != k {
            for row in 0..n {
                lu.swap(row * n + k, row * n + pcol);
            }

            if let Some(perm) = perm.as_deref_mut() {
                perm.swap(n + k, n + pcol);
            }

            sign = -sign;
        }

        // Eliminate below the pivot, keeping the multipliers in the strict lower triangle.
        let pivot = lu[k * n + k];

        for row in (k + 1)..n {
            let factor = lu[row * n + k] / pivot;
            lu[row * n + k] = factor;

            for col in (k + 1)..n {
                let entry = lu[k * n + col];
                lu[row * n + col] -= factor * entry;
            }
        }
    }

    Some(sign)
}

/// Compute independent determinants and cofactor matrices of packed compile-time `N x N` matrices
/// using the Faddeev-LeVerrier recurrence.
/// # Arguments:
/// - `cof`: Row-major packed cofactor matrix to write.
/// - `matrix`: Row-major packed matrix entries.
/// # Returns
/// - `V`: Packed determinants, one independent determinant per SIMD lane.
#[inline(always)]
pub(crate) fn adjugate_transpose_const<
    V: Simd<LANES>,
    const LANES: usize,
    const N: usize,
    const D: usize,
>(
    cof: &mut [V],
    matrix: &[V],
) -> V {
    // Each packed order-zero determinant is one and has no cofactor entries.
    if N == 0 {
        return V::one();
    }

    let zero = V::zero();
    let one = V::one();
    let mut b = [zero; D];
    let mut product = [zero; D];

    // Initialise packed `B_0 = I`; all lanes use the scalar recurrence independently.
    for i in 0..N {
        b[i * N + i] = one;
    }

    // The cofactor of each packed `1 x 1` matrix is the empty determinant.
    if N == 1 {
        cof[0] = one;
    }

    for k in 1..=N {
        // Form packed `A B_{k-1}` with the same structure as the scalar fixed kernel.
        product.fill(zero);

        for row in 0..N {
            for col in 0..N {
                let mut value = zero;

                for inner in 0..N {
                    value = V::madd(value, matrix[row * N + inner], b[inner * N + col]);
                }

                product[row * N + col] = value;
            }
        }

        // Obtain one characteristic-polynomial coefficient per lane from the packed trace.
        let mut trace = zero;

        for i in 0..N {
            trace = V::add(trace, product[i * N + i]);
        }

        let coefficient = V::scale_real(trace, -1.0 / k as f64);

        // Convert the last coefficients to packed determinants.
        if k == N {
            return if (N & 1) == 0 {
                coefficient
            } else {
                V::sub(zero, coefficient)
            };
        }

        // Advance every lane with `B_k = A B_{k-1} + c_k I`.
        b.copy_from_slice(&product);

        for i in 0..N {
            let index = i * N + i;
            b[index] = V::add(b[index], coefficient);
        }

        // Transpose `(-1)^(N-1) B_{N-1}` into the packed cofactor convention.
        if k + 1 == N {
            let sign = if ((N - 1) & 1) == 0 { 1.0 } else { -1.0 };

            for row in 0..N {
                for col in 0..N {
                    cof[row * N + col] = V::scale_real(b[col * N + row], sign);
                }
            }
        }
    }

    unreachable!()
}

/// Compute a runtime-rank determinant and cofactor matrix by complete-pivot LU, exactly for
/// singular matrices of any rank.
/// With `P A Q = L U` and `U = D V`, `D` the diagonal of `U` and `V` unit upper,
/// `adj A = \det P \det Q \; Q V^{-1} \Delta L^{-1} P` with `\Delta_i = \prod_{k \ne i} U_{kk}`.
/// No pivot is divided by except in forming `V`, whose entries complete pivoting bounds by one,
/// so the cofactors stay continuous as pivots vanish and need no singular-value threshold.
/// This path evaluates one scalar matrix because packed lanes cannot share pivot decisions.
/// The output convention is
/// `cof[A]_{rc} = (-1)^{r+c} det A[r|c] = adj(A)_{cr}`.
/// # Arguments:
/// - `cof`: Row-major cofactor matrix to write.
/// - `perm`: Scratch row and column orders, `2 n` entries.
/// - `lu`: Scratch matrix used by the factorisation.
/// - `matrix`: Input row-major square matrix.
/// - `n`: Runtime matrix rank.
/// # Returns
/// - `Option<T>`: Determinant, or `None` for non-finite arithmetic.
pub fn adjugate_transpose_dynamic<T: NOCIScalar>(
    cof: &mut [T],
    perm: &mut [usize],
    lu: &mut [T],
    matrix: &[T],
    n: usize,
) -> Option<T> {
    // Validate all caller-owned runtime scratch before slicing.
    let nn = n.checked_mul(n)?;

    if cof.len() < nn || perm.len() < 2 * n || lu.len() < nn || matrix.len() < nn {
        return None;
    }

    // The order-zero determinant is one and has no cofactor entries, and the cofactor of a `1 x 1`
    // matrix is the empty determinant.
    if n == 0 {
        return Some(T::from_real(1.0));
    }

    if n == 1 {
        cof[0] = T::from_real(1.0);
        return matrix[0].abs().is_finite().then_some(matrix[0]);
    }

    // Factorise `P A Q = L U`, and take `\det A` before the diagonal is reused.
    let lu = &mut lu[..nn];
    lu.copy_from_slice(&matrix[..nn]);
    let sign = lu_complete_in_place(lu, Some(&mut perm[..2 * n]), n)?;
    let mut determinant = T::from_real(sign);

    for k in 0..n {
        determinant *= lu[k * n + k];
    }

    // `V`, dividing each row of `U` right of the diagonal by its pivot. A zero pivot has a zero
    // row, which stands for the unit row of `V`.
    for k in 0..n {
        let pivot = lu[k * n + k];

        if pivot.abs() > 0.0 {
            for col in (k + 1)..n {
                lu[k * n + col] /= pivot;
            }
        }
    }

    // `V^{-1}` over the strict upper triangle, rows from the bottom and each row from the right.
    for i in (0..n).rev() {
        for j in ((i + 1)..n).rev() {
            let mut value = lu[i * n + j];

            for k in (i + 1)..j {
                value += lu[i * n + k] * lu[k * n + j];
            }

            lu[i * n + j] = -value;
        }
    }

    // `L^{-1}` over the strict lower triangle, columns from the left and each column downward.
    for j in 0..n {
        for i in (j + 1)..n {
            let mut value = lu[i * n + j];

            for k in (j + 1)..i {
                value += lu[i * n + k] * lu[k * n + j];
            }

            lu[i * n + j] = -value;
        }
    }

    // `V^{-1} \Delta`: column `k` scaled by `\Delta_k`, the product of the pivots before `k`, still
    // on the diagonal, times the product of those after it, which the diagonal no longer holds.
    let mut after = T::from_real(1.0);

    for k in (0..n).rev() {
        let mut delta = after;

        for i in 0..k {
            delta *= lu[i * n + i];
        }

        after *= lu[k * n + k];
        lu[k * n + k] = delta;

        for j in 0..k {
            lu[j * n + k] *= delta;
        }
    }

    // `cof_{perm_b, perm_{n + a}} = \det P \det Q (V^{-1} \Delta L^{-1})_{ab}`, the unit diagonal of
    // `L^{-1}` implied.
    for a in 0..n {
        for b in 0..n {
            let mut value = T::from_real(0.0);

            for k in a.max(b)..n {
                let lower = if k == b {
                    T::from_real(1.0)
                } else {
                    lu[k * n + b]
                };
                value += lu[a * n + k] * lower;
            }

            cof[perm[b] * n + perm[n + a]] = T::from_real(sign) * value;
        }
    }

    if determinant.abs().is_finite() {
        Some(determinant)
    } else {
        None
    }
}
