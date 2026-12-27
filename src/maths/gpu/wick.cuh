// maths/gpu/wick.cuh
// Device counterparts of the determinant routines of `maths/cpu/wick.rs`. The fixed-order templates
// `det_const`, `adjugate_transpose_const` and `second_minor_const` keep their matrices in
// registers, as the fixed-rank kernels use them, and evaluate by the Faddeev-LeVerrier recurrence
// as the host's do; `det_dynamic`, `adjugate_transpose_dynamic` and `second_minor_dynamic` take the
// order at run time and a caller-supplied work area, as the generic evaluators use them, on
// matrices in the per-thread scratch interleaved across the grid, and evaluate by complete-pivot LU
// as the host's do. `idx4` is the row-major rank-four tensor
// index. Matrices hold the chemistry scalar `T` of `gpu/scalar.cuh`.

#pragma once

#include "gpu/interleaved.cuh"
#include "gpu/scalar.cuh"

/// @brief Determinant of a row-major `N x N` matrix by the Faddeev-LeVerrier recurrence, the
/// counterpart of `det_const`.
/// @tparam N Order.
/// @param matrix Row-major matrix.
/// @return The determinant, one for `N = 0`.
template <int N>
__device__ T det_const(const T *matrix) {
    if constexpr (N == 0) {
        return 1.0;
    } else {
        T b[N * N];
        T product[N * N];

        // Start the recurrence with `B_0 = I`.
        #pragma unroll
        for (int i = 0; i < N * N; ++i) {
            b[i] = 0.0;
        }
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            b[i * N + i] = 1.0;
        }

        for (int k = 1; k <= N; ++k) {
            // `A B_{k-1}` and its characteristic coefficient `c_k = -tr(A B_{k-1}) / k`.
            T trace = 0.0;
            #pragma unroll
            for (int row = 0; row < N; ++row) {
                #pragma unroll
                for (int col = 0; col < N; ++col) {
                    T value = 0.0;
                    #pragma unroll
                    for (int inner = 0; inner < N; ++inner) {
                        value = multiply_add(matrix[row * N + inner], b[inner * N + col], value);
                    }
                    product[row * N + col] = value;
                }
                trace += product[row * N + row];
            }
            T coefficient = trace * (-1.0 / k);

            // `\det A = (-1)^N c_N`.
            if (k == N) {
                return (N & 1) == 0 ? coefficient : -coefficient;
            }

            // `B_k = A B_{k-1} + c_k I`.
            #pragma unroll
            for (int i = 0; i < N * N; ++i) {
                b[i] = product[i];
            }
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                b[i * N + i] += coefficient;
            }
        }

        return 0.0;
    }
}

/// @brief Determinant and cofactor matrix `C_{rc} = (-1)^{r+c} \det A[r|c]` of a row-major
/// `N x N` matrix by the Faddeev-LeVerrier recurrence, the counterpart of
/// `adjugate_transpose_const`.
/// @tparam N Order.
/// @param cof Row-major cofactor matrix to write; untouched for `N = 0`.
/// @param matrix Row-major matrix.
/// @return The determinant, one for `N = 0`.
template <int N>
__device__ T adjugate_transpose_const(T *cof, const T *matrix) {
    if constexpr (N == 0) {
        return 1.0;
    } else {
        T b[N * N];
        T product[N * N];

        // Start the recurrence with `B_0 = I`.
        #pragma unroll
        for (int i = 0; i < N * N; ++i) {
            b[i] = 0.0;
        }
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            b[i * N + i] = 1.0;
        }

        // The cofactor of a `1 x 1` matrix is the empty determinant.
        if constexpr (N == 1) {
            cof[0] = 1.0;
        }

        for (int k = 1; k <= N; ++k) {
            // `A B_{k-1}` and its characteristic coefficient `c_k = -tr(A B_{k-1}) / k`.
            T trace = 0.0;
            #pragma unroll
            for (int row = 0; row < N; ++row) {
                #pragma unroll
                for (int col = 0; col < N; ++col) {
                    T value = 0.0;
                    #pragma unroll
                    for (int inner = 0; inner < N; ++inner) {
                        value = multiply_add(matrix[row * N + inner], b[inner * N + col], value);
                    }
                    product[row * N + col] = value;
                }
                trace += product[row * N + row];
            }
            T coefficient = trace * (-1.0 / k);

            // `\det A = (-1)^N c_N`.
            if (k == N) {
                return (N & 1) == 0 ? coefficient : -coefficient;
            }

            // `B_k = A B_{k-1} + c_k I`.
            #pragma unroll
            for (int i = 0; i < N * N; ++i) {
                b[i] = product[i];
            }
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                b[i * N + i] += coefficient;
            }

            // `C = (-1)^{N-1} B_{N-1}^T`.
            if (k + 1 == N) {
                double sign = ((N - 1) & 1) == 0 ? 1.0 : -1.0;
                #pragma unroll
                for (int row = 0; row < N; ++row) {
                    #pragma unroll
                    for (int col = 0; col < N; ++col) {
                        cof[row * N + col] = sign * b[col * N + row];
                    }
                }
            }
        }

        return 0.0;
    }
}

/// @brief Second minor `A[\eta,\xi|z,y]` of a row-major `L x L` matrix, the counterpart of
/// `second_minor_const`.
/// @tparam L Order.
/// @param minor Row-major `(L - 2) x (L - 2)` minor to write.
/// @param matrix Row-major matrix.
/// @param eta First removed row.
/// @param xi Second removed row.
/// @param z First removed column.
/// @param y Second removed column.
template <int L>
__device__ void second_minor_const(
    T *minor, const T *matrix, int eta, int xi, int z, int y
) {
    // Copy every entry outside rows `\eta, \xi` and columns `z, y`, row by row.
    int k = 0;
    #pragma unroll
    for (int row = 0; row < L; ++row) {
        if (row == eta || row == xi) {
            continue;
        }
        #pragma unroll
        for (int col = 0; col < L; ++col) {
            if (col == z || col == y) {
                continue;
            }
            minor[k++] = matrix[row * L + col];
        }
    }
}

/// @brief Factorise `P A Q = L U` by complete pivoting in place, the strict lower triangle
/// receiving the unit lower `L` and the rest `U`, the counterpart of `lu_complete_in_place`. Each
/// pivot is the largest entry of the block still to be eliminated, so every multiplier is at most
/// one in magnitude, and a zero pivot means that block, and with it the rest of `U`, is zero.
/// @param lu Row-major matrix, overwritten by its factors.
/// @param perm Row order of `P` in entries `0..n` and column order of `Q` in `n..2n`, so that
/// `(P A Q)_{ij} = A_{perm_i, perm_{n + j}}`; not written when `track` is false.
/// @param n Order.
/// @param track Whether to record the orders.
/// @param sign Receives `\det P \det Q`.
/// @return False for a non-finite entry.
__device__ bool lu_complete_in_place(
    Interleaved<T> lu, Interleaved<int> perm, int n, bool track, double *sign
) {
    // Start from the identity orders.
    if (track) {
        for (int i = 0; i < n; ++i) {
            perm[i] = i;
            perm[n + i] = i;
        }
    }

    *sign = 1.0;

    for (int k = 0; k < n; ++k) {
        // The largest entry of the remaining block is the pivot.
        int prow = k;
        int pcol = k;
        double pabs = 0.0;
        for (int row = k; row < n; ++row) {
            for (int col = k; col < n; ++col) {
                double value = magnitude(lu[row * n + col]);
                if (!isfinite(value)) {
                    return false;
                }
                if (value > pabs) {
                    prow = row;
                    pcol = col;
                    pabs = value;
                }
            }
        }

        if (pabs == 0.0) {
            break;
        }

        // Bring the pivot to `(k, k)`, recording the orders and the sign of each exchange.
        if (prow != k) {
            for (int col = 0; col < n; ++col) {
                T entry = lu[k * n + col];
                lu[k * n + col] = lu[prow * n + col];
                lu[prow * n + col] = entry;
            }
            if (track) {
                int index = perm[k];
                perm[k] = perm[prow];
                perm[prow] = index;
            }
            *sign = -*sign;
        }

        if (pcol != k) {
            for (int row = 0; row < n; ++row) {
                T entry = lu[row * n + k];
                lu[row * n + k] = lu[row * n + pcol];
                lu[row * n + pcol] = entry;
            }
            if (track) {
                int index = perm[n + k];
                perm[n + k] = perm[n + pcol];
                perm[n + pcol] = index;
            }
            *sign = -*sign;
        }

        // Eliminate below the pivot, keeping the multipliers in the strict lower triangle.
        T pivot = lu[k * n + k];
        for (int row = k + 1; row < n; ++row) {
            T factor = lu[row * n + k] / pivot;
            lu[row * n + k] = factor;
            for (int col = k + 1; col < n; ++col) {
                lu[row * n + col] -= factor * lu[k * n + col];
            }
        }
    }

    return true;
}

/// @brief Determinant of a row-major `n x n` matrix of run-time order by complete-pivot LU, the
/// counterpart of `det_dynamic`.
/// @param det Receives the determinant, zero for a singular matrix and one for `n = 0`.
/// @param matrix Row-major matrix.
/// @param n Order.
/// @param work Work area of `2 n^2` entries.
/// @return False for non-finite arithmetic.
__device__ bool det_dynamic(T *det, Interleaved<T> matrix, int n, Interleaved<T> work) {
    // `\det A = \det P \det Q \prod_k U_{kk}`, one for the empty matrix.
    Interleaved<T> lu = work;
    for (int i = 0; i < n * n; ++i) {
        lu[i] = matrix[i];
    }

    double sign;
    if (!lu_complete_in_place(lu, (work + n * n).reinterpret<int>(), n, false, &sign)) {
        return false;
    }

    T determinant = sign;
    for (int k = 0; k < n; ++k) {
        determinant *= lu[k * n + k];
    }

    *det = determinant;
    return isfinite(magnitude(determinant));
}

/// @brief Determinant and cofactor matrix `C_{rc} = (-1)^{r+c} \det A[r|c]` of a row-major
/// `n x n` matrix of run-time order by complete-pivot LU, exactly for singular matrices of any
/// rank, the counterpart of `adjugate_transpose_dynamic`. With `P A Q = L U` and `U = D V`,
/// `adj A = \det P \det Q \; Q V^{-1} \Delta L^{-1} P` with `\Delta_i = \prod_{k \ne i} U_{kk}`.
/// @param det Receives the determinant, one for `n = 0`.
/// @param cof Row-major cofactor matrix to write; untouched for `n = 0`.
/// @param matrix Row-major matrix.
/// @param n Order.
/// @param work Work area of `2 n^2` entries: the factors, then the row and column orders.
/// @return False for non-finite arithmetic.
__device__ bool adjugate_transpose_dynamic(
    T *det, Interleaved<T> cof, Interleaved<T> matrix, int n, Interleaved<T> work
) {
    // The order-zero determinant is one and has no cofactor entries, and the cofactor of a `1 x 1`
    // matrix is the empty determinant.
    if (n == 0) {
        *det = 1.0;
        return true;
    }

    if (n == 1) {
        cof[0] = 1.0;
        *det = matrix[0];
        return isfinite(magnitude(matrix[0]));
    }

    // Factorise `P A Q = L U`, and take `\det A` before the diagonal is reused.
    Interleaved<T> lu = work;
    Interleaved<int> perm = (work + n * n).reinterpret<int>();
    for (int i = 0; i < n * n; ++i) {
        lu[i] = matrix[i];
    }

    double sign;
    if (!lu_complete_in_place(lu, perm, n, true, &sign)) {
        return false;
    }

    T determinant = sign;
    for (int k = 0; k < n; ++k) {
        determinant *= lu[k * n + k];
    }

    // `V`, dividing each row of `U` right of the diagonal by its pivot. A zero pivot has a zero
    // row, which stands for the unit row of `V`.
    for (int k = 0; k < n; ++k) {
        T pivot = lu[k * n + k];
        if (magnitude(pivot) > 0.0) {
            for (int col = k + 1; col < n; ++col) {
                lu[k * n + col] /= pivot;
            }
        }
    }

    // `V^{-1}` over the strict upper triangle, rows from the bottom and each row from the right.
    for (int i = n - 1; i >= 0; --i) {
        for (int j = n - 1; j > i; --j) {
            T value = lu[i * n + j];
            for (int k = i + 1; k < j; ++k) {
                value = multiply_add(lu[i * n + k], lu[k * n + j], value);
            }
            lu[i * n + j] = -value;
        }
    }

    // `L^{-1}` over the strict lower triangle, columns from the left and each column downward.
    for (int j = 0; j < n; ++j) {
        for (int i = j + 1; i < n; ++i) {
            T value = lu[i * n + j];
            for (int k = j + 1; k < i; ++k) {
                value = multiply_add(lu[i * n + k], lu[k * n + j], value);
            }
            lu[i * n + j] = -value;
        }
    }

    // `V^{-1} \Delta`: column `k` scaled by `\Delta_k`, the product of the pivots before `k`, still
    // on the diagonal, times the product of those after it, which the diagonal no longer holds.
    T after = 1.0;
    for (int k = n - 1; k >= 0; --k) {
        T delta = after;
        for (int i = 0; i < k; ++i) {
            delta *= lu[i * n + i];
        }
        after *= lu[k * n + k];
        lu[k * n + k] = delta;
        for (int j = 0; j < k; ++j) {
            lu[j * n + k] *= delta;
        }
    }

    // `C_{perm_b, perm_{n + a}} = \det P \det Q (V^{-1} \Delta L^{-1})_{ab}`, the unit diagonal of
    // `L^{-1}` implied.
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            T value = 0.0;
            for (int k = a > b ? a : b; k < n; ++k) {
                T lower = k == b ? T(1.0) : lu[k * n + b];
                value = multiply_add(lu[a * n + k], lower, value);
            }
            cof[perm[b] * n + perm[n + a]] = sign * value;
        }
    }

    *det = determinant;
    return isfinite(magnitude(determinant));
}

/// @brief Second minor `A[\eta,\xi|z,y]` of a row-major `n x n` matrix of run-time order.
/// @param minor Row-major `(n - 2) x (n - 2)` minor to write.
/// @param matrix Row-major matrix.
/// @param n Order.
/// @param eta First removed row.
/// @param xi Second removed row.
/// @param z First removed column.
/// @param y Second removed column.
__device__ void second_minor_dynamic(
    Interleaved<T> minor, Interleaved<T> matrix, int n, int eta, int xi, int z, int y
) {
    // Copy every entry outside rows `\eta, \xi` and columns `z, y`, row by row.
    int k = 0;
    for (int row = 0; row < n; ++row) {
        if (row == eta || row == xi) {
            continue;
        }
        for (int col = 0; col < n; ++col) {
            if (col == z || col == y) {
                continue;
            }
            minor[k++] = matrix[row * n + col];
        }
    }
}

/// @brief Position of `(p, q, r, s)` in a row-major rank-four tensor, the counterpart of `idx4`.
/// @param n Dimension of every axis.
/// @param p First index.
/// @param q Second index.
/// @param r Third index.
/// @param s Fourth index.
/// @return The flat position `((p n + q) n + r) n + s`.
__device__ unsigned long long idx4(unsigned long long n, int p, int q, int r, int s) {
    return ((p * n + q) * n + r) * n + s;
}
