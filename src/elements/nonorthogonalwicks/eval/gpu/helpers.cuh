// elements/nonorthogonalwicks/eval/gpu/helpers.cuh

#pragma once

#include "elements/nonorthogonalwicks/gpu/scratch.cuh"
#include "elements/nonorthogonalwicks/gpu/types.cuh"

/// Largest contraction order of one spin within the fixed ranks, a bra and a ket excitation of
/// rank `MAXEXCIT`.
#define MAXL (2 * MAXEXCIT)

/// @brief First mask of `MCombinations::new`, including the full 64-bit distribution.
/// @param m Number of assignments.
/// @return A mask with its lowest `m` bits set.
__device__ unsigned long long first_m_combination(int m) {
    return m >= 64 ? ~0ULL : (1ULL << m) - 1;
}

/// @brief Advance a distribution mask to the next with the same number of set bits, Gosper's
/// successor, the counterpart of `MCombinations::next`. Start from `(1 << m) - 1`, or zero for
/// `m = 0`.
/// @param mask Current mask, updated in place.
/// @param bits Number of contractions the mask spans.
/// @return Whether a next mask exists.
__device__ bool next_m_combination(unsigned long long *mask, int bits) {
    // The empty mask of `m = 0` is the one distribution.
    unsigned long long x = *mask;
    if (x == 0) {
        return false;
    }

    // Carry the lowest set bit `c` into the run above it, then refill the run's other bits from
    // the bottom.
    unsigned long long c = x & (~x + 1);
    unsigned long long r = x + c;
    unsigned long long successor = (((r ^ x) >> 2) / c) | r;

    // A carry out of bit 63 wraps `r` to zero. Never shift by the full width of the word.
    if (r == 0 || (bits < 64 && successor >= (1ULL << bits))) {
        return false;
    }

    *mask = successor;
    return true;
}

/// @brief Stored same-spin `\mathcal J` slot of the assignments `(m_1, m_2, m_{other}, m_{fixed})`
/// and whether the two label pairs are read exchanged, the counterpart of `jslot`.
/// @param m1 First operator assignment.
/// @param m2 Second operator assignment.
/// @param other Assignment of the other column.
/// @param fixed Assignment of the fixed column.
/// @param swap Whether the label pairs are exchanged, to write.
/// @return The slot.
__device__ int jslot(int m1, int m2, int other, int fixed, bool *swap) {
    // Ten stored slots serve the sixteen assignments; an assignment equal to a stored one with
    // the label pairs exchanged reads that slot swapped.
    const int slots[16] = {0, 1, 2, 3, 1, 4, 5, 6, 2, 5, 7, 8, 3, 6, 8, 9};
    const bool swaps[16] = {
        false, false, false, false, true, false, false, false,
        true, true, false, false, true, true, true, false,
    };

    // Table index `k = 8 m_1 + 4 m_2 + 2 m_{other} + m_{fixed}`.
    int k = (m1 << 3) | (m2 << 2) | (other << 1) | fixed;
    *swap = swaps[k];
    return slots[k];
}

/// @brief Cofactors of the first minor `D[\eta|z]`, as in `minor_adjt` in `helpers.rs`.
/// @param cof Cofactor matrix of the minor.
/// @param matrix Full contraction matrix.
/// @param l Order of the full matrix.
/// @param eta Row to remove.
/// @param z Column to remove.
/// @param w Thread-local matrix views.
/// @return Whether the factorisation succeeded.
__device__ bool minor_adjt(
    Interleaved<T> cof, Interleaved<T> matrix, int l, int eta, int z, const WickScratch &w
) {
    // Pack the first minor in row-major order.
    int k = 0;
    for (int row = 0; row < l; ++row) {
        if (row != eta) {
            for (int col = 0; col < l; ++col) {
                if (col != z) {
                    w.minor[k++] = matrix[row * l + col];
                }
            }
        }
    }

    // One LU factorisation supplies all signed second minors for this row and column.
    T det;
    return adjugate_transpose_dynamic(&det, cof, w.minor, l - 1, w.work);
}
