// elements/nonorthogonalwicks/eval/gpu/overlap.cuh

#pragma once

#include "elements/nonorthogonalwicks/eval/gpu/helpers.cuh"
#include "elements/nonorthogonalwicks/eval/gpu/prepare.cuh"

/// @brief Same-spin overlap without Fock contractions, as in `xw_overlap_prepared`.
/// @tparam L Fixed order, or `-1` to use the dynamic determinant.
/// @param spin Intermediates of this branch.
/// @param slab Wick tensor storage.
/// @param l Contraction order.
/// @param rows Row labels.
/// @param cols Column labels.
/// @param w Per-thread scratch.
/// @return Phased reference overlap times the sum over column assignments.
template <int L, typename Labels>
__device__ T xw_overlap_prepared(
    const DeviceWicksSpin &spin, const T *slab, int l, Labels rows, Labels cols, const WickScratch &w
) {
    if (spin.m > (unsigned long long)l) {
        return 0.0;
    }

    // The empty contraction has determinant one. Fixed orders use local storage.
    if constexpr (L == 0) {
        return spin.pref;
    }
    T fixed[L > 0 ? L * L : 1];
    unsigned long long bits = first_m_combination((int)spin.m);
    T sum = 0.0;
    do {
        // Only determinant columns carry assignments. There is no operator assignment.
        for (int z = 0; z < l; ++z) {
            int m = (bits >> z) & 1;
            for (int eta = 0; eta < l; ++eta) {
                const T *xy = slab + (eta >= z ? spin.x[m] : spin.y[m]);
                T value = xy[rows[eta] * spin.nmo + cols[z]];
                if constexpr (L > 0) {
                    fixed[eta * L + z] = value;
                } else {
                    w.minor[eta * l + z] = value;
                }
            }
        }

        // Overlaps need only the determinant, so skip all cofactor work.
        if constexpr (L > 0) {
            sum += det_const<L>(fixed);
        } else {
            T det;
            if (det_dynamic(&det, w.minor, l, w.work)) {
                sum += det;
            }
        }
    } while (next_m_combination(&bits, l));

    return spin.pref * sum;
}

/// @brief Select the fixed determinant order for an overlap, as in `dispatch_spin_ranks`.
/// @param spin Scalar metadata and offsets of one spin branch.
/// @param slab Resident Wick intermediates.
/// @param l Contraction order of this spin.
/// @param rows Row labels in bra-first order.
/// @param cols Column labels in bra-first order.
/// @param w Per-thread workspace for runtime ranks.
/// @return Overlap of this spin branch.
template <int L>
__device__ T dispatch_overlap_ranks(
    const DeviceWicksSpin &spin, const T *slab, int l, const int *rows, const int *cols,
    const WickScratch &w
) {
    if constexpr (L < MAXL) {
        if (l != L) {
            return dispatch_overlap_ranks<L + 1>(spin, slab, l, rows, cols, w);
        }
    }
    return xw_overlap_prepared<L>(spin, slab, L, rows, cols, w);
}

/// @brief Sum the branches of one spin including both excitation phases, as in `xw_overlap`.
/// @param pair Ordered reference pair.
/// @param combinations Wick records of all branches.
/// @param slab Wick tensor storage.
/// @param bra Bra spin string.
/// @param ket Ket spin string.
/// @param s Spin index.
/// @param w Per-thread scratch.
/// @return Spin overlap.
__device__ T xw_overlap(
    const DeviceWicksPair &pair, const DeviceWicksCombination *combinations, const T *slab,
    const DeviceSpinString &bra, const DeviceSpinString &ket, int s, const WickScratch &w
) {
    const DeviceWicksSpin &first = combinations[pair.start].spin[s];
    int nocc = (int)first.nocc;
    unsigned long long count = s == 0 ? pair.na : pair.nb;
    unsigned long long step = s == 0 ? pair.nb : 1;
    T sum = 0.0;

    // Every branch of a spin has the same excitation labels.
    if (nocc - count_below(bra.occupation, nocc) <= MAXEXCIT
        && nocc - count_below(ket.occupation, nocc) <= MAXEXCIT) {
        int rows[MAXL], cols[MAXL];
        int l = construct_determinant_indices(first, bra.occupation, ket.occupation, rows, cols);
        for (unsigned long long k = 0; k < count; ++k) {
            const auto &spin = combinations[pair.start + k * step].spin[s];
            sum += dispatch_overlap_ranks<0>(spin, slab, l, rows, cols, w);
        }
    } else {
        int l = construct_determinant_indices(
            first, bra.occupation, ket.occupation, w.rows[s], w.cols[s]);
        for (unsigned long long k = 0; k < count; ++k) {
            const auto &spin = combinations[pair.start + k * step].spin[s];
            sum += xw_overlap_prepared<-1>(spin, slab, l, w.rows[s], w.cols[s], w);
        }
    }

    return (bra.phase * ket.phase) * sum;
}
