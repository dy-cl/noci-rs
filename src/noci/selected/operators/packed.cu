// noci/selected/operators/packed.cu
// Apply the stored upper triangle of M to a Krylov vector. Each MPI rank holds only its
// cyclically owned packed rows. Each tile writes both halves of the Hermitian product.
#include "gpu/scalar.cuh"

constexpr int TILE = 128;
constexpr int WARPS = THREADS / WARP;

/// @brief Contract one upper-triangular tile. Each warp accumulates rows and their
/// conjugate column contributions from the same loads. Each tile owns its output slots.
/// @param matrix Packed upper triangle of the rank-owned shifted Fock rows.
/// @param x Input Krylov vector in candidate order.
/// @param n Number of candidates.
/// @param first First owned candidate row.
/// @param stride Row stride between candidates owned by this rank.
/// @param partial One private candidate vector per tile index.
extern "C" __global__ void apply_packed_fock_tiles(
    const T *matrix, const R *x, unsigned long long n,
    unsigned long long first, unsigned long long stride, R *partial
) {
    const unsigned int row_tile = blockIdx.y, col_tile = blockIdx.x;
    if (col_tile < row_tile) {
        return;
    }
    const unsigned long long row0 = (unsigned long long)row_tile * TILE;
    const unsigned long long col0 = (unsigned long long)col_tile * TILE;
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;

    __shared__ alignas(R) unsigned char storage[(WARPS + 1) * TILE * sizeof(R)];
    R *reverse = reinterpret_cast<R *>(storage);
    R *diagonal = reverse + WARPS * TILE;
    R columns[TILE / WARP] = {};

    for (int i = warp; i < TILE && row0 + i < n; i += WARPS) {
        const unsigned long long a = row0 + i;
        R row = 0.0;
        if (a % stride == first) {
            // The preceding owned rows have lengths n-first, n-first-stride, ...
            const unsigned long long k = (a - first) / stride;
            const unsigned long long start = k * (2 * n - first - a + stride) / 2;
            const R xa = x[a];
            #pragma unroll
            for (int j = 0; j < TILE / WARP; ++j) {
                const unsigned long long b = col0 + j * WARP + lane;
                if (b >= a && b < n) {
                    const T value = matrix[start + (b - a)];
                    const R xb = x[b];
                    if (xb != R(0.0)) {
                        row = multiply_add(value, xb, row);
                    }
                    if (a != b && xa != R(0.0)) {
                        columns[j] = multiply_add(conjugate(value), xa, columns[j]);
                    }
                }
            }
            for (int offset = WARP / 2; offset > 0; offset /= 2) {
                row += shuffle_down(row, offset);
            }
        }
        if (lane == 0) {
            if (row_tile == col_tile) {
                diagonal[i] = row;
            } else {
                partial[col_tile * n + a] = row;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < TILE / WARP; ++j) {
        reverse[warp * TILE + j * WARP + lane] = columns[j];
    }
    __syncthreads();

    const unsigned long long b = col0 + threadIdx.x;
    if (b < n) {
        R sum = row_tile == col_tile ? diagonal[threadIdx.x] : R(0.0);
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            sum += reverse[w * TILE + threadIdx.x];
        }
        partial[row_tile * n + b] = sum;
    }
}

/// @brief Sum each output component's tile contributions in candidate order.
/// @param partial Tile contributions in candidate order.
/// @param n Number of candidates.
/// @param tiles Number of tiles on each candidate axis.
/// @param y Rank-local output vector before the MPI reduction.
extern "C" __global__ void sum_packed_fock_tiles(
    const R *partial, unsigned long long n, unsigned int tiles, R *y
) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        R sum = 0.0;
        for (unsigned int k = 0; k < tiles; ++k) {
            sum += partial[k * n + i];
        }
        y[i] = sum;
    }
}
