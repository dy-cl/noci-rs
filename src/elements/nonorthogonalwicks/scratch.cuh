// elements/nonorthogonalwicks/scratch.cuh

#pragma once

#include "maths/wick/device.cuh"

/// @brief Per-thread matrices of the generic evaluators, the counterpart of `WickScratch`.
/// Interleave each matrix entry across the grid so adjacent lanes in a warp access consecutive
/// addresses. The GPU can coalesce those reads into fewer memory transactions.
/// Index `0` is alpha and `1` beta.
struct WickScratch {
    /// Row labels `r_\eta` of each spin.
    Interleaved<int> rows[2];
    /// Column labels `c_z` of each spin.
    Interleaved<int> cols[2];
    /// All-`m_i = 0` contraction matrix of each spin.
    Interleaved<T> d0[2];
    /// All-`m_i = 1` contraction matrix of each spin.
    Interleaved<T> d1[2];
    /// Contraction matrix of the current distribution of each spin.
    Interleaved<T> mixed[2];
    /// Cofactor matrix of each spin.
    Interleaved<T> cof[2];
    /// First or second minor.
    Interleaved<T> minor;
    /// LU factors and the row and column permutations for complete pivoting.
    Interleaved<T> work;
};

/// @brief Return views into the shared allocation for a single thread: entry `e`
/// of thread `t` is at `scratch[e * nthread + t]`.
/// @param scratch Scratch of `11 L^2 + 2 L` entries for each thread of the grid, `L = lmax`: eight
/// matrices for the two spins, the minor and the LU work area, then the labels.
/// @param thread Index of this thread in the grid.
/// @param nthread Number of threads in the grid.
/// @param lmax Largest contraction order of either spin.
/// @return The scratch.
__device__ WickScratch wick_scratch(
    T *scratch, unsigned long long thread, unsigned long long nthread, int lmax
) {
    // This thread's view of the matrix part, `L^2` entries per matrix.
    unsigned long long area = (unsigned long long)lmax * lmax;
    Interleaved<T> slice = {scratch + thread, nthread};
    WickScratch w;

    // Four matrices of each spin, then the minor and the `2 L^2` LU work area.
    for (int s = 0; s < 2; ++s) {
        w.d0[s] = slice + (4 * s + 0) * area;
        w.d1[s] = slice + (4 * s + 1) * area;
        w.mixed[s] = slice + (4 * s + 2) * area;
        w.cof[s] = slice + (4 * s + 3) * area;
    }
    w.minor = slice + 8 * area;
    w.work = slice + 9 * area;

    // Four label arrays of `lmax` integers fill the last `2 lmax` entries, interleaved as
    // integers.
    Interleaved<int> labels = {(int *)(scratch + 11 * area * nthread) + thread, nthread};
    w.rows[0] = labels;
    w.cols[0] = labels + lmax;
    w.rows[1] = labels + 2 * lmax;
    w.cols[1] = labels + 3 * lmax;

    return w;
}
