// elements/nonorthogonalwicks/gpu/build.cu
#include "gpu/scalar.cuh"

/// @brief Antisymmetrise `J_{rcij} = D_{rcij} - K_{ricj}` and store `[i,j,r,c]`.
/// @param direct Direct transformation in `[r,c,i,j]` order.
/// @param exchange Exchange transformation in `[r,i,c,j]` order.
/// @param n Number of molecular orbitals.
/// @param out Same-spin slab block of `n^4` scalars in row-major `[i,j,r,c]` order.
extern "C" __global__ void write4ijrc_device(
    const T *direct, const T *exchange, unsigned long long n, T *out
) {
    // A tile transposes the two composite indices. Adjacent threads read consecutive
    // j indices of both transforms and write consecutive c indices of the result.
    // The extra element shifts consecutive tile rows by one scalar across
    // the shared-memory banks when a warp reads a column.
    __shared__ T tile[WARP][WARP + 1];

    const auto nn = n * n;
    const auto rc = blockIdx.y * WARP + threadIdx.y;
    const auto ij = blockIdx.x * WARP + threadIdx.x;
    const auto i = ij / n, j = ij % n;

    for (int k = 0; k < WARP; k += blockDim.y) {
        if (rc + k < nn && ij < nn) {
            const auto r = (rc + k) / n, c = (rc + k) % n;
            tile[threadIdx.y + k][threadIdx.x] =
                direct[(rc + k) * nn + ij] - exchange[((r * n + i) * n + c) * n + j];
        }
    }
    __syncthreads();

    // Each thread now reads the column filled by the other rows of its tile.
    const auto row = blockIdx.x * WARP + threadIdx.y;
    const auto col = blockIdx.y * WARP + threadIdx.x;
    for (int k = 0; k < WARP; k += blockDim.y) {
        if (row + k < nn && col < nn) {
            out[(row + k) * nn + col] = tile[threadIdx.x][threadIdx.y + k];
        }
    }
}

/// @brief Finish `C_X^\dagger` and `X_C^T` and store `M^T` for the traces.
/// Both virtual corrections share the tiled transpose to avoid separate passes over the factors.
/// @param m AO contraction, row-major `n \times n`.
/// @param row_adj Adjoint row orbitals `(V_x,O_w)^\dagger` in `[v,n]` order.
/// @param col Column orbitals `(O_x,V_w)` in row-major `[n,v]` order.
/// @param n Number of AOs.
/// @param v Number of MOs.
/// @param first First virtual column to subtract, or `v` for `m_i=1`.
/// @param xc Product `M S C_{\text{col}}` in `[n,v]` order before the virtual correction.
/// @param cx_adj Product `C_{\text{row}}^\dagger S M` in `[v,n]` order, corrected in place.
/// @param mt Unconjugated transpose of `M` in `[n,n]` order.
/// @param xc_t Unconjugated transpose of the corrected `X_C` in `[v,n]` order.
extern "C" __global__ void build_cx_xc_device(
    const T *m, const T *row_adj, const T *col, unsigned n, unsigned v, unsigned first,
    const T *xc, T *cx_adj, T *mt, T *xc_t
) {
    // Each plane handles one matrix. A padded pitch separates the shared-memory
    // banks used by consecutive lanes on the transposed read.
    __shared__ T tile[WARP][WARP + 1];
    const bool orbital = blockIdx.z == 1;
    const unsigned width = orbital ? v : n;
    const unsigned row = blockIdx.y * WARP;
    const unsigned column = blockIdx.x * WARP;
    const unsigned j = column + threadIdx.x;

    // On the orbital plane, subtract the ket virtuals before transposing `X_C`.
    // Setting `first = v` skips both virtual corrections for `m_i = 1`.
    for (unsigned k = threadIdx.y; k < WARP; k += blockDim.y) {
        if (row + k < n && j < width) {
            const auto t = (row + k) * width + j;
            T value = orbital ? xc[t] : m[t];
            if (orbital && j >= first) value -= col[t];
            tile[k][threadIdx.x] = value;
        }
    }
    __syncthreads();

    // Swap the tile coordinates so global stores are contiguous too.
    T *out = orbital ? xc_t : mt;
    const unsigned i = row + threadIdx.x;
    for (unsigned k = threadIdx.y; k < WARP; k += blockDim.y) {
        if (column + k < width && i < n) {
            const auto t = (column + k) * n + i;
            out[t] = tile[threadIdx.x][k];

            // The bra virtuals are the first v - first rows of the adjoint.
            if (orbital && column + k < v - first) cx_adj[t] -= row_adj[t];
        }
    }
}

/// @brief Combine both Hamiltonian columns when `m_\alpha=m_\beta=0`.
/// Both spin sums use the same replacement index. One launch reads each contribution once
/// and avoids a temporary matrix for `F_\sigma + V_{\sigma\sigma}`.
/// @param slab Wick matrices in row-major `[z,r]` order. All offsets count scalars.
/// @param ha Alpha one-electron offset.
/// @param va Alpha same-spin offset.
/// @param ab Alpha mixed-spin offset.
/// @param hb Beta one-electron offset.
/// @param vb Beta same-spin offset.
/// @param ba Beta mixed-spin offset.
/// @param out First of the consecutive alpha and beta result offsets.
/// @param len Number of entries `n_{\text{mo}}^2` in each column matrix.
extern "C" __global__ void write_hcol0_device(
    T *slab, unsigned long long ha, unsigned long long va, unsigned long long ab,
    unsigned long long hb, unsigned long long vb, unsigned long long ba,
    unsigned long long out, unsigned len
) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= len) return;

    slab[out + t] = slab[ha + t] + slab[va + t] + slab[ab + t];
    slab[out + len + t] = slab[hb + t] + slab[vb + t] + slab[ba + t];
}
