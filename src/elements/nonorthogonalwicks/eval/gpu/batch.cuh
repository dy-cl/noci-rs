// elements/nonorthogonalwicks/eval/gpu/batch.cuh

#pragma once

#include "elements/nonorthogonalwicks/eval/gpu/onebody.cuh"
#include "elements/nonorthogonalwicks/eval/gpu/prepare.cuh"

/// @brief Sum the branches of one spin with the same labels as `xw_spin_factor_row` in
/// `eval/cpu/batch.rs`. Alpha visits combinations `(k, 0)` and beta visits `(0, k)`.
/// Both sums include the excitation phases of the bra and ket.
/// @param pair Locations of the ordered pair in the branch table.
/// @param combinations Wick metadata of each near-zero corner.
/// @param slab Resident Wick intermediates.
/// @param s Spin index, zero for alpha and one for beta.
/// @param l Contraction order of this spin.
/// @param rows Row labels in bra-first order.
/// @param cols Column labels in bra-first order.
/// @param w Per-thread workspace for runtime ranks.
/// @param phase Product of the two excitation phases.
/// @param overlap Overlap including both excitation phases.
/// @param fock Generalised Fock factor with the same phases.
template <bool Fixed, typename Rows, typename Cols>
__device__ void xw_spin_factor_prepared(
    const DeviceWicksPair &pair, const DeviceWicksCombination *combinations, const T *slab,
    int s, int l, Rows rows, Cols cols, const WickScratch &w, double phase, T *overlap, T *fock
) {
    // Beta varies fastest, so an alpha step skips a complete row of beta branches.
    unsigned long long branches = s == 0 ? pair.na : pair.nb;
    unsigned long long step = s == 0 ? pair.nb : 1;
    T sum_s = 0.0;
    T sum_f = 0.0;

    for (unsigned long long k = 0; k < branches; ++k) {
        const DeviceWicksSpin &spin = combinations[pair.start + k * step].spin[s];
        T so, fo;
        if constexpr (Fixed) {
            dispatch_spin_ranks<0>(l, spin, slab, rows, cols, &so, &fo);
        } else if (spin.m == 0) {
            xw_onebody_m0_gen(spin, slab, s, l, rows, cols, w, &so, &fo);
        } else {
            xw_onebody_gen(spin, slab, s, l, rows, cols, w, &so, &fo);
        }

        sum_s += so;
        sum_f += fo;
    }

    // Excitation phases are common to every branch of this pair.
    *overlap = phase * sum_s;
    *fock = phase * sum_f;
}

/// @brief Overlap and generalised-Fock factors of one pair of spin strings, summed over the
/// near-zero branches of their spin and carrying both excitation phases, the counterpart of one
/// source of `xw_spin_factor_row`. Ranks within `MAXEXCIT` take the fixed-order kernels and larger
/// ones the generic evaluator. A determinant pair's elements follow from its two spin factors,
/// `S = S_\alpha S_\beta` and `F = F_\alpha S_\beta + S_\alpha F_\beta`.
/// @param pair Location of the reference pair's combinations.
/// @param combinations Intermediates of every combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param bra Bra spin string, excited from reference `x`.
/// @param ket Ket spin string, excited from reference `w`.
/// @param s `0` for alpha, `1` for beta.
/// @param w Scratch of this thread.
/// @param overlap Overlap factor to write.
/// @param fock Generalised-Fock factor to write.
__device__ void xw_spin_factor(
    const DeviceWicksPair &pair,
    const DeviceWicksCombination *combinations,
    const T *slab,
    const DeviceSpinString &bra,
    const DeviceSpinString &ket,
    int s,
    const WickScratch &w,
    T *overlap,
    T *fock
) {
    const DeviceWicksSpin &first = combinations[pair.start].spin[s];
    int nocc = (int)first.nocc;
    double phase = bra.phase * ket.phase;
    if (nocc - count_below(bra.occupation, nocc) <= MAXEXCIT
        && nocc - count_below(ket.occupation, nocc) <= MAXEXCIT) {
        int rows[MAXL], cols[MAXL];
        int l = construct_determinant_indices(first, bra.occupation, ket.occupation, rows, cols);
        xw_spin_factor_prepared<true>(pair, combinations, slab, s, l, rows, cols, w, phase,
                                      overlap, fock);
    } else {
        auto rows = w.rows[s];
        auto cols = w.cols[s];
        int l = construct_determinant_indices(first, bra.occupation, ket.occupation, rows, cols);
        xw_spin_factor_prepared<false>(pair, combinations, slab, s, l, rows, cols, w, phase,
                                       overlap, fock);
    }
}
