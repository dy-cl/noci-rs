// maths/wick/device.cuh
// Device counterparts of the determinant routines of `maths/wick.rs`. The fixed-order templates
// `det_const`, `adjugate_transpose_const` and `second_minor_const` keep their matrices in
// registers, as the fixed-rank kernels use them; `det_dynamic`, `adjugate_transpose_dynamic` and
// `second_minor_dynamic` take the order at run time and a caller-supplied work area, as the
// generic evaluators use them, on matrices in the per-thread scratch interleaved across the grid.
// Every determinant and cofactor matrix comes from the pivot-free Faddeev-LeVerrier recurrence,
// which serves singular matrices and every order alike. `idx4` is the row-major rank-four tensor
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

/// @brief Determinant of a row-major `n x n` matrix of run-time order by the Faddeev-LeVerrier
/// recurrence, the generic counterpart of `det_dynamic`.
/// @param matrix Row-major matrix.
/// @param n Order.
/// @param work Work area of `2 n^2` entries.
/// @return The determinant, one for `n = 0`.
__device__ T det_dynamic(Interleaved<T> matrix, int n, Interleaved<T> work) {
    if (n == 0) {
        return 1.0;
    }

    // Split the work area into `B_k` and the product `A B_{k-1}`.
    Interleaved<T> b = work;
    Interleaved<T> product = work + n * n;

    // Start the recurrence with `B_0 = I`.
    for (int i = 0; i < n * n; ++i) {
        b[i] = 0.0;
    }
    for (int i = 0; i < n; ++i) {
        b[i * n + i] = 1.0;
    }

    for (int k = 1; k <= n; ++k) {
        // `A B_{k-1}` and its characteristic coefficient `c_k = -tr(A B_{k-1}) / k`.
        T trace = 0.0;
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < n; ++col) {
                T value = 0.0;
                for (int inner = 0; inner < n; ++inner) {
                    value = multiply_add(matrix[row * n + inner], b[inner * n + col], value);
                }
                product[row * n + col] = value;
            }
            trace += product[row * n + row];
        }
        T coefficient = trace * (-1.0 / k);

        // `\det A = (-1)^n c_n`.
        if (k == n) {
            return (n & 1) == 0 ? coefficient : -coefficient;
        }

        // `B_k = A B_{k-1} + c_k I`.
        for (int i = 0; i < n * n; ++i) {
            b[i] = product[i];
        }
        for (int i = 0; i < n; ++i) {
            b[i * n + i] += coefficient;
        }
    }

    return 0.0;
}

/// @brief Determinant and cofactor matrix `C_{rc} = (-1)^{r+c} \det A[r|c]` of a row-major
/// `n x n` matrix of run-time order by the Faddeev-LeVerrier recurrence, the generic counterpart
/// of `adjugate_transpose_dynamic`.
/// @param cof Row-major cofactor matrix to write; untouched for `n = 0`.
/// @param matrix Row-major matrix.
/// @param n Order.
/// @param work Work area of `2 n^2` entries.
/// @return The determinant, one for `n = 0`.
__device__ T adjugate_transpose_dynamic(
    Interleaved<T> cof, Interleaved<T> matrix, int n, Interleaved<T> work
) {
    if (n == 0) {
        return 1.0;
    }

    // Split the work area into `B_k` and the product `A B_{k-1}`.
    Interleaved<T> b = work;
    Interleaved<T> product = work + n * n;

    // Start the recurrence with `B_0 = I`.
    for (int i = 0; i < n * n; ++i) {
        b[i] = 0.0;
    }
    for (int i = 0; i < n; ++i) {
        b[i * n + i] = 1.0;
    }

    // The cofactor of a `1 x 1` matrix is the empty determinant.
    if (n == 1) {
        cof[0] = 1.0;
    }

    for (int k = 1; k <= n; ++k) {
        // `A B_{k-1}` and its characteristic coefficient `c_k = -tr(A B_{k-1}) / k`.
        T trace = 0.0;
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < n; ++col) {
                T value = 0.0;
                for (int inner = 0; inner < n; ++inner) {
                    value = multiply_add(matrix[row * n + inner], b[inner * n + col], value);
                }
                product[row * n + col] = value;
            }
            trace += product[row * n + row];
        }
        T coefficient = trace * (-1.0 / k);

        // `\det A = (-1)^n c_n`.
        if (k == n) {
            return (n & 1) == 0 ? coefficient : -coefficient;
        }

        // `B_k = A B_{k-1} + c_k I`.
        for (int i = 0; i < n * n; ++i) {
            b[i] = product[i];
        }
        for (int i = 0; i < n; ++i) {
            b[i * n + i] += coefficient;
        }

        // `C = (-1)^{n-1} B_{n-1}^T`.
        if (k + 1 == n) {
            double sign = ((n - 1) & 1) == 0 ? 1.0 : -1.0;
            for (int row = 0; row < n; ++row) {
                for (int col = 0; col < n; ++col) {
                    cof[row * n + col] = sign * b[col * n + row];
                }
            }
        }
    }

    return 0.0;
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
