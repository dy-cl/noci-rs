// elements/nonorthogonalwicks/eval/gpu/onebody.cuh

#pragma once

#include "elements/nonorthogonalwicks/eval/gpu/helpers.cuh"

/// @brief Overlap and generalised-Fock factors of one spin with `m = 0` and fixed order `L`,
/// excluding the excitation phases, the counterpart of `OneBodyFactor::packed`:
/// `S = \tilde S \det D` and
/// `F = \tilde S (F_0 \det D - \sum_{\eta z} C_{\eta z} \mathcal F_{\eta z})`.
/// @tparam L Contraction order.
/// @param spin Same-spin intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param rows Row labels.
/// @param cols Column labels.
/// @param overlap Overlap factor to write.
/// @param fock Generalised-Fock factor to write.
template <int L>
__device__ void xw_onebody_m0_const(
    const DeviceWicksSpin &spin,
    const T *slab,
    const int *rows,
    const int *cols,
    T *overlap,
    T *fock
) {
    if constexpr (L == 0) {
        // No contractions: `\det D = 1`, so `S = \tilde S` and `F = \tilde S F_0`.
        *overlap = spin.pref;
        *fock = spin.pref * spin.f0f[0];
    } else {
        // The `m = 0` contraction blocks `X^{(0)}` and `Y^{(0)}`.
        unsigned long long n = spin.nmo;
        const T *x0 = slab + spin.x[0];
        const T *y0 = slab + spin.y[0];

        T d[L * L];
        T cof[L * L];

        // `D_{\eta z} = X^{(0)}_{r_\eta c_z}` for `\eta \ge z`, `Y^{(0)}` otherwise.
        #pragma unroll
        for (int eta = 0; eta < L; ++eta) {
            #pragma unroll
            for (int z = 0; z < L; ++z) {
                d[eta * L + z] = (eta >= z ? x0 : y0)[rows[eta] * n + cols[z]];
            }
        }

        // `\det D` and the cofactors `C_{\eta z}`.
        T det = adjugate_transpose_const<L>(cof, d);

        // `R_F = \sum_{\eta z} C_{\eta z} \mathcal F_{\eta z}`, with `\mathcal F` stored
        // transposed.
        const T *ff = slab + spin.ff[0][0];
        T replacement = 0.0;
        #pragma unroll
        for (int eta = 0; eta < L; ++eta) {
            #pragma unroll
            for (int z = 0; z < L; ++z) {
                replacement = multiply_add(
                    cof[eta * L + z], ff[cols[z] * n + rows[eta]], replacement);
            }
        }

        // `S = \tilde S \det D` and `F = \tilde S (F_0 \det D - R_F)`.
        *overlap = spin.pref * det;
        *fock = spin.pref * (det * spin.f0f[0] - replacement);
    }
}

/// @brief Overlap and generalised-Fock factors of one spin with `m > 0` and fixed order `L`,
/// excluding the excitation phases, the counterpart of `OneBodyFactor::packed_m`:
/// `S = \tilde S \sum_{\sum_z m_z = m} \det D` and
/// `F = \tilde S \sum_{m_1 + \sum_z m_z = m} [F_0^{(m_1)} \det D
///      - \sum_{\eta z} C_{\eta z} \mathcal F^{(m_1, m_z)}_{\eta z}]`.
/// @tparam L Contraction order.
/// @param spin Same-spin intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param rows Row labels.
/// @param cols Column labels.
/// @param overlap Overlap factor to write.
/// @param fock Generalised-Fock factor to write.
template <int L>
__device__ void xw_onebody_m_const(
    const DeviceWicksSpin &spin,
    const T *slab,
    const int *rows,
    const int *cols,
    T *overlap,
    T *fock
) {
    // Matrix size, kept at least one so `L = 0` still declares arrays.
    constexpr int D = L * L > 0 ? L * L : 1;

    // No distribution satisfies `m_1 + \sum_z m_z = m` when `m > L + 1`.
    int m = (int)spin.m;
    *overlap = 0.0;
    *fock = 0.0;

    if (m > L + 1) {
        return;
    }

    // Both endpoints, `D^{(m)}_{\eta z} = X^{(m)}_{r_\eta c_z}` for `\eta \ge z`, `Y^{(m)}`
    // otherwise.
    unsigned long long n = spin.nmo;
    T d0[D], d1[D], mixed[D], cof[D];
    #pragma unroll
    for (int eta = 0; eta < L; ++eta) {
        #pragma unroll
        for (int z = 0; z < L; ++z) {
            unsigned long long at = rows[eta] * n + cols[z];
            d0[eta * L + z] = (slab + (eta >= z ? spin.x[0] : spin.y[0]))[at];
            d1[eta * L + z] = (slab + (eta >= z ? spin.x[1] : spin.y[1]))[at];
        }
    }

    // Bit 0 is the operator assignment `m_1`; bits `1..=L` select the determinant columns.
    unsigned long long bits = first_m_combination(m);
    T sum_s = 0.0;
    T sum_f = 0.0;
    do {
        // Column `z` of `D` comes from the endpoint of its assignment `m_z`.
        #pragma unroll
        for (int z = 0; z < L; ++z) {
            const T *source = ((bits >> (z + 1)) & 1) ? d1 : d0;
            #pragma unroll
            for (int row = 0; row < L; ++row) {
                mixed[row * L + z] = source[row * L + z];
            }
        }

        // `\det D` and cofactors; the overlap takes only distributions with `m_1 = 0`.
        int m1 = bits & 1;
        T det = adjugate_transpose_const<L>(cof, mixed);

        if (m1 == 0) {
            sum_s += det;
        }

        // `R_F` with each column reading the transposed block of its own assignment.
        T replacement = 0.0;
        #pragma unroll
        for (int z = 0; z < L; ++z) {
            const T *ff = slab + spin.ff[m1][(bits >> (z + 1)) & 1];
            #pragma unroll
            for (int eta = 0; eta < L; ++eta) {
                replacement = multiply_add(
                    cof[eta * L + z], ff[cols[z] * n + rows[eta]], replacement);
            }
        }

        // `F_0^{(m_1)} \det D - R_F` of this distribution.
        sum_f += det * spin.f0f[m1] - replacement;
    } while (next_m_combination(&bits, L + 1));

    // Scale both sums by the reduced reference overlap `\tilde S`.
    *overlap = spin.pref * sum_s;
    *fock = spin.pref * sum_f;
}

/// @brief Generic `m = 0` factor, as in `xw_onebody_m0_gen_prepared` in `onebody.rs`.
/// @param spin Same-spin intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param s `0` for alpha, `1` for beta.
/// @param l Contraction order.
/// @param rows Row labels.
/// @param cols Column labels.
/// @param w Matrix workspace of this thread.
/// @param overlap Overlap factor to write.
/// @param fock Generalised-Fock factor to write.
template <typename Rows, typename Cols>
__device__ void xw_onebody_m0_gen(
    const DeviceWicksSpin &spin,
    const T *slab,
    int s,
    int l,
    Rows rows,
    Cols cols,
    const WickScratch &w,
    T *overlap,
    T *fock
) {
    // Only one endpoint and one distribution contribute.
    unsigned long long n = spin.nmo;
    Interleaved<T> d = w.d0[s];
    for (int eta = 0; eta < l; ++eta) {
        for (int z = 0; z < l; ++z) {
            const T *xy = slab + (eta >= z ? spin.x[0] : spin.y[0]);
            d[eta * l + z] = xy[rows[eta] * n + cols[z]];
        }
    }

    // Retain the overlap if the cofactor calculation fails, as on the host.
    T det;
    if (!adjugate_transpose_dynamic(&det, w.cof[s], d, l, w.work)) {
        *overlap = det_dynamic(&det, d, l, w.work) ? spin.pref * det : T(0.0);
        *fock = 0.0;
        return;
    }

    // Contract the cofactor matrix with the transposed generalised Fock columns.
    const T *ff = slab + spin.ff[0][0];
    T replacement = 0.0;
    for (int z = 0; z < l; ++z) {
        for (int eta = 0; eta < l; ++eta) {
            replacement = multiply_add(
                w.cof[s][eta * l + z], ff[cols[z] * n + rows[eta]], replacement);
        }
    }

    *overlap = spin.pref * det;
    *fock = spin.pref * (det * spin.f0f[0] - replacement);
}

/// @brief Generic `m > 0` factor, as in `xw_onebody_gen_prepared` in `onebody.rs`.
/// @param spin Same-spin intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param s `0` for alpha, `1` for beta.
/// @param l Contraction order.
/// @param rows Row labels.
/// @param cols Column labels.
/// @param w Matrix workspace of this thread.
/// @param overlap Overlap factor to write.
/// @param fock Generalised-Fock factor to write.
template <typename Rows, typename Cols>
__device__ void xw_onebody_gen(
    const DeviceWicksSpin &spin,
    const T *slab,
    int s,
    int l,
    Rows rows,
    Cols cols,
    const WickScratch &w,
    T *overlap,
    T *fock
) {
    // No distribution satisfies `m_1 + \sum_z m_z = m` when `m > L + 1`.
    int m = (int)spin.m;
    *overlap = 0.0;
    *fock = 0.0;

    if (m > l + 1) {
        return;
    }

    // Both endpoints in the scratch, `D^{(m)}_{\eta z} = X^{(m)}_{r_\eta c_z}` for `\eta \ge z`,
    // `Y^{(m)}` otherwise.
    unsigned long long n = spin.nmo;
    for (int eta = 0; eta < l; ++eta) {
        for (int z = 0; z < l; ++z) {
            unsigned long long at = rows[eta] * n + cols[z];
            w.d0[s][eta * l + z] = (slab + (eta >= z ? spin.x[0] : spin.y[0]))[at];
            w.d1[s][eta * l + z] = (slab + (eta >= z ? spin.x[1] : spin.y[1]))[at];
        }
    }

    // Bit 0 is the operator assignment `m_1`; bits `1..=L` select the determinant columns.
    unsigned long long bits = first_m_combination(m);
    T sum_s = 0.0;
    T sum_f = 0.0;
    do {
        // Take each column from the endpoint assigned by its bit.
        Interleaved<T> d = w.mixed[s];
        for (int z = 0; z < l; ++z) {
            Interleaved<T> source = ((bits >> (z + 1)) & 1) ? w.d1[s] : w.d0[s];
            for (int row = 0; row < l; ++row) {
                d[row * l + z] = source[row * l + z];
            }
        }

        // `\det D` and cofactors; the overlap takes only distributions with `m_1 = 0`.
        int m1 = bits & 1;
        T det;
        if (!adjugate_transpose_dynamic(&det, w.cof[s], d, l, w.work)) {
            // As on the host, retain only the overlap if the cofactors cannot be evaluated.
            if (m1 == 0 && det_dynamic(&det, d, l, w.work)) {
                sum_s += det;
            }
            continue;
        }

        if (m1 == 0) {
            sum_s += det;
        }

        // `R_F` with each column reading the transposed block of its own assignment.
        T replacement = 0.0;
        for (int z = 0; z < l; ++z) {
            const T *ff = slab + spin.ff[m1][(bits >> (z + 1)) & 1];
            for (int eta = 0; eta < l; ++eta) {
                replacement = multiply_add(
                    w.cof[s][eta * l + z], ff[cols[z] * n + rows[eta]], replacement);
            }
        }

        // `F_0^{(m_1)} \det D - R_F` of this distribution.
        sum_f += det * spin.f0f[m1] - replacement;
    } while (next_m_combination(&bits, l + 1));

    // Scale both sums by the reduced reference overlap `\tilde S`.
    *overlap = spin.pref * sum_s;
    *fock = spin.pref * sum_f;
}

/// @brief Choose the fixed-order one-body kernel of order `l`, the counterpart of
/// `dispatch_spin_ranks!`: `xw_onebody_m0_const` for `m = 0`, `xw_onebody_m_const` otherwise.
/// @tparam L Order tried at this step of the chain.
/// @param l Contraction order, at most `MAXL`.
/// @param spin Same-spin intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param rows Row labels.
/// @param cols Column labels.
/// @param overlap Overlap factor to write.
/// @param fock Generalised-Fock factor to write.
template <int L>
__device__ void dispatch_spin_ranks(
    int l,
    const DeviceWicksSpin &spin,
    const T *slab,
    const int *rows,
    const int *cols,
    T *overlap,
    T *fock
) {
    // Climb the orders until `L = l`, then choose the kernel by `m`.
    if constexpr (L <= MAXL) {
        if (l != L) {
            dispatch_spin_ranks<L + 1>(l, spin, slab, rows, cols, overlap, fock);
        } else if (spin.m == 0) {
            xw_onebody_m0_const<L>(spin, slab, rows, cols, overlap, fock);
        } else {
            xw_onebody_m_const<L>(spin, slab, rows, cols, overlap, fock);
        }
    }
}
