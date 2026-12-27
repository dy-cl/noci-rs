// noci/selected/gpu/packed.cu
// Apply the stored upper triangle of M to a Krylov vector. Each MPI rank holds only its
// cyclically owned packed rows. Each tile writes both halves of the Hermitian product.
#include "gpu/reduction.cuh"
#include "gpu/scalar.cuh"

// One thread per output column in a tile. The launch in `packed.rs` uses the same width.
constexpr int TILE = 128;
constexpr int WARPS = THREADS / WARP;

/// @brief Apply one upper-triangular tile of `M = F - E_0 S` to a Krylov vector.
/// Each off-diagonal entry supplies both `M_{ab} x_b` and `M_{ab}^* x_a`.
/// @param matrix Upper triangle packed by owned row `a`, with columns `a` through `n-1`.
/// @param x Input Krylov vector of length `n` in candidate order.
/// @param n Number of candidates.
/// @param first First owned candidate row.
/// @param stride Row stride between candidates owned by this rank.
/// @param partial Contributions in `[source tile, target candidate]` order, shape `[ceil(n/TILE), n]`.
extern "C" __global__ void apply_packed_fock_tiles(
    const T *matrix, const R *x, unsigned long long n,
    unsigned long long first, unsigned long long stride, R *partial
) {
    // A block above the diagonal also supplies the reflected tile below it.
    const unsigned int row_tile = blockIdx.y, col_tile = blockIdx.x;
    if (col_tile < row_tile) {
        return;
    }

    const unsigned long long row0 = (unsigned long long)row_tile * TILE;
    const unsigned long long col0 = (unsigned long long)col_tile * TILE;
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;

    // Keep the reflected contributions separate by warp. On the diagonal
    // both directions target the same vector, so defer the row writes too.
    __shared__ alignas(R) unsigned char storage[(WARPS + 1) * TILE * sizeof(R)];
    R *reverse = reinterpret_cast<R *>(storage);
    R *diagonal = reverse + WARPS * TILE;
    R columns[TILE / WARP] = {};

    // A warp visits one row at a time. Rows owned by another MPI rank must
    // overwrite the previous product's partial sum with zero.
    for (int i = warp; i < TILE && row0 + i < n; i += WARPS) {
        const unsigned long long a = row0 + i;
        R row = 0.0;

        if (a % stride == first) {
            // Sum the lengths `n - first - q * stride` of the preceding `k`
            // owned rows to locate the diagonal entry of row `a`.
            const unsigned long long k = (a - first) / stride;
            const unsigned long long start = k * (2 * n - first - a + stride) / 2;
            const R xa = x[a];

            // Adjacent lanes load consecutive columns. The diagonal contributes
            // once and the final tile can end partway through a warp.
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

            // Reduce the direct product to lane zero. Each lane keeps its
            // reflected products across all rows assigned to this warp.
            for (int offset = WARP / 2; offset > 0; offset /= 2) {
                row += shuffle_down(row, offset);
            }
        }

        // For a direct contribution to `y_a`, the source is the column tile.
        if (lane == 0) {
            if (row_tile == col_tile) {
                diagonal[i] = row;
            } else {
                partial[col_tile * n + a] = row;
            }
        }
    }

    // Publish each warp's column sums before switching to one thread per column.
    #pragma unroll
    for (int j = 0; j < TILE / WARP; ++j) {
        reverse[warp * TILE + j * WARP + lane] = columns[j];
    }
    __syncthreads();

    // For the reflected contribution to `y_b`, the source is the row tile.
    // On the diagonal combine both directions here so each slot has one writer.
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
