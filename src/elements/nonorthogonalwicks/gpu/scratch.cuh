// elements/nonorthogonalwicks/gpu/scratch.cuh

#pragma once

#include "maths/gpu/wick.cuh"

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
/// @param scratch Interleaved workspace. With `L = lmax`, a two-spin thread uses
/// `11 L^2 + 2 L` scalars for eight matrices, a minor, LU work and labels.
/// A single-spin factor row supplies its own labels and uses `6 L^2` scalars.
/// @param thread Index of this thread in the grid.
/// @param nthread Number of threads in the grid.
/// @param lmax Largest contraction order of either spin.
/// @param spin Factor-row spin (`0` for alpha, `1` for beta), or `-1` for both spins.
/// @return The scratch views for this thread, empty when fixed ranks use local arrays.
__device__ WickScratch wick_scratch(
    T *scratch, unsigned long long thread, unsigned long long nthread, int lmax, int spin = -1
) {
    WickScratch w{};
    if (spin >= 0 && lmax == 0) return w;

    // This thread's view of the matrix part, `L^2` entries per matrix.
    unsigned long long area = (unsigned long long)lmax * lmax;
    Interleaved<T> slice = {scratch + thread, nthread};

    // A factor row supplies its own orbital labels and uses one WickScratch.
    // Two-spin elements also need the opposite spin and a minor matrix.
    const int count = spin < 0 ? 2 : 1;
    for (int k = 0; k < count; ++k) {
        const int s = spin < 0 ? k : spin;
        w.d0[s] = slice + (4 * k + 0) * area;
        w.d1[s] = slice + (4 * k + 1) * area;
        w.mixed[s] = slice + (4 * k + 2) * area;
        w.cof[s] = slice + (4 * k + 3) * area;
    }

    if (spin >= 0) {
        w.work = slice + 4 * area;
        return w;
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
