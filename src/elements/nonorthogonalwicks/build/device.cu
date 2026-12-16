// elements/nonorthogonalwicks/build/device.cu
#include "gpu/scalar.cuh"

/// @brief Antisymmetrise `J_{rcij} = D_{rcij} - K_{ricj}` and store `[i,j,r,c]`.
/// @param direct Direct transformation in `[r,c,i,j]` order.
/// @param exchange Exchange transformation in `[r,i,c,j]` order.
/// @param n Number of molecular orbitals.
/// @param out The same-spin slot of the final Wick slab.
extern "C" __global__ void write4ijrc_device(
    const T *direct, const T *exchange, unsigned long long n, T *out
) {
    // A tile transposes the two composite indices. Adjacent threads read consecutive
    // j indices of both transforms and write consecutive c indices of the result.
    constexpr int WIDTH = 32;
    __shared__ T tile[WIDTH][WIDTH + 1];
    const auto nn = n * n;
    const auto rc = blockIdx.y * WIDTH + threadIdx.y;
    const auto ij = blockIdx.x * WIDTH + threadIdx.x;
    for (int k = 0; k < WIDTH; k += blockDim.y) {
        if (rc + k < nn && ij < nn) {
            const auto r = (rc + k) / n, c = (rc + k) % n;
            const auto i = ij / n, j = ij % n;
            tile[threadIdx.y + k][threadIdx.x] =
                direct[(rc + k) * nn + ij] - exchange[((r * n + i) * n + c) * n + j];
        }
    }
    __syncthreads();

    const auto row = blockIdx.x * WIDTH + threadIdx.y;
    const auto col = blockIdx.y * WIDTH + threadIdx.x;
    for (int k = 0; k < WIDTH; k += blockDim.y) {
        if (row + k < nn && col < nn) {
            out[(row + k) * nn + col] = tile[threadIdx.x][threadIdx.y + k];
        }
    }
}

/// @brief Form the two AO contractions `M^{(0)}` and `M^{(1)}` of one spin branch.
/// @param ket Paired occupied ket orbitals.
/// @param bra Paired occupied bra orbitals.
/// @param weights Inverse singular values, zero for removed pairs, negative for exact zeros.
/// @param n AO dimension.
/// @param o Number of occupied orbitals.
/// @param m0 `{}^{xw}W+{}^{ww}P+{}^{xw}P`.
/// @param m1 `{}^{xw}P`.
extern "C" __global__ void construct_m_device(
    const T *ket, const T *bra, const double *weights, unsigned n, unsigned o, T *m0, T *m1
) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * n) return;
    const auto mu = t / n, nu = t % n;
    T w = T(0.), p = T(0.), pp = T(0.);
    for (unsigned k = 0; k < o; ++k) {
        const T g = ket[mu * o + k], l = conjugate(bra[nu * o + k]);
        if (weights[k] < 0.) {
            pp = multiply_add(g, conjugate(ket[nu * o + k]), pp);
            p = multiply_add(g, l, p);
        } else {
            w = multiply_add(g * weights[k], l, w);
        }
    }
    m0[t] = w + pp + p;
    m1[t] = p;
}

/// @brief Transpose the input, with optional complex conjugation.
/// @param a Row-major matrix.
/// @param rows Row count.
/// @param cols Column count.
/// @param adjoint Take the adjoint instead of the ordinary transpose.
/// @param out Row-major result.
extern "C" __global__ void transpose_device(
    const T *a, unsigned rows, unsigned cols, unsigned adjoint, T *out
) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < rows * cols)
        out[(t % cols) * rows + t / cols] = adjoint ? conjugate(a[t]) : a[t];
}

/// @brief Subtract the direct orbital term of `Y^{(0)}` on the virtual columns.
/// @param orbitals Row or column orbitals of the contraction determinant.
/// @param first First virtual column.
/// @param last End of virtual columns.
/// @param nmo Column count.
/// @param len Number of elements in the matrix.
/// @param product Partially transformed coefficient matrix.
extern "C" __global__ void build_cx_xc_device(
    const T *orbitals, unsigned first, unsigned last, unsigned nmo, unsigned len, T *product
) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < len && first <= t % nmo && t % nmo < last) product[t] -= orbitals[t];
}

/// @brief Combine the three one-column terms when both zero-overlap counts vanish.
/// @param slab Wick intermediates in the shared layout.
/// @param fh One-electron column offset.
/// @param v Same-spin column offset.
/// @param vab Mixed-spin column offset.
/// @param out Combined column offset.
/// @param len Number of entries per column matrix.
extern "C" __global__ void write_hcol0_device(
    T *slab, unsigned long long fh, unsigned long long v, unsigned long long vab,
    unsigned long long out, unsigned len
) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < len) slab[out+t] = slab[fh+t] + slab[v+t] + slab[vab+t];
}
