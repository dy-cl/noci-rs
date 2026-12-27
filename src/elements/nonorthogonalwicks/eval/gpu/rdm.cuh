// elements/nonorthogonalwicks/eval/gpu/rdm.cuh

#pragma once

#include "elements/nonorthogonalwicks/eval/gpu/helpers.cuh"
#include "elements/nonorthogonalwicks/eval/gpu/prepare.cuh"

/// @brief Same-spin rank-`K` transition-density element with `m = 0` and fixed augmented order
/// `D = K + L`, the counterpart of `xw_rdmk_same_m0_const` with one lane:
/// `{}^{xw}\tilde S\det\mathbf D_{\mathrm{RDM}}^{\mathbf p\mathbf q}`, kept when its magnitude
/// exceeds `tol`. The labels stand in operator order, bra pairs, the `K` external pairs, then the
/// ket pairs; entries come from `X^{(0)}` on and below the diagonal and throughout the external
/// block, and from `Y^{(0)}` otherwise. Excitation phases are left to the caller.
/// @tparam D Augmented order.
/// @param spin Same-spin intermediates of the combination.
/// @param f Extended contractions of the combination and spin.
/// @param rdm Slab of the extended contractions.
/// @param rows Row labels.
/// @param cols Column labels.
/// @param rx Number of bra pairs.
/// @param k External rank `K`.
/// @param tol Threshold on the element.
/// @return The element.
template <int D>
__device__ T xw_rdmk_same_m0_const(
    const DeviceWicksSpin &spin,
    const DeviceRdmFundamental &f,
    const T *rdm,
    const int *rows,
    const int *cols,
    int rx,
    int k,
    double tol
) {
    // `X^{(0)}` on and below the diagonal and in the external block, `Y^{(0)}` above.
    const T *x0 = rdm + f.x[0];
    const T *y0 = rdm + f.y[0];
    T d[D * D];
    #pragma unroll
    for (int i = 0; i < D; ++i) {
        #pragma unroll
        for (int j = 0; j < D; ++j) {
            bool x = i >= j || (rx <= i && j < rx + k);
            d[i * D + j] = (x ? x0 : y0)[rows[i] * f.n + cols[j]];
        }
    }

    // `{}^{xw}\tilde S \det \mathbf D_{\mathrm{RDM}}`, screened by `tol`.
    T value = spin.pref * det_const<D>(d);

    return magnitude(value) > tol ? value : T(0.0);
}

/// @brief Same-spin rank-`K` transition-density element with `m > 0` and fixed augmented order
/// `D`, the counterpart of `xw_rdmk_same_m_const` with one lane:
/// `{}^{xw}\tilde S\sum_{m_1+\cdots+m_D=m}\det\mathbf D_{\mathrm{RDM}}(m_1,\ldots,m_D)`, each term
/// kept when its magnitude exceeds `tol`. Column `z` of a term comes from the `m_z` endpoint.
/// @tparam D Augmented order.
/// @param spin Same-spin intermediates of the combination.
/// @param f Extended contractions of the combination and spin.
/// @param rdm Slab of the extended contractions.
/// @param rows Row labels.
/// @param cols Column labels.
/// @param rx Number of bra pairs.
/// @param k External rank `K`.
/// @param tol Threshold on each term.
/// @return The element.
template <int D>
__device__ T xw_rdmk_same_m_const(
    const DeviceWicksSpin &spin,
    const DeviceRdmFundamental &f,
    const T *rdm,
    const int *rows,
    const int *cols,
    int rx,
    int k,
    double tol
) {
    // Both endpoints, `Y^{(m)}` strictly above the diagonal outside the external block and
    // `X^{(m)}` elsewhere.
    const T *x[2] = {rdm + f.x[0], rdm + f.x[1]};
    const T *y[2] = {rdm + f.y[0], rdm + f.y[1]};
    T d0[D * D], d1[D * D], mixed[D * D];
    #pragma unroll
    for (int i = 0; i < D; ++i) {
        #pragma unroll
        for (int j = 0; j < D; ++j) {
            bool upper = !(i >= j || (rx <= i && j < rx + k));
            unsigned long long at = rows[i] * f.n + cols[j];
            d0[i * D + j] = (upper ? y[0] : x[0])[at];
            d1[i * D + j] = (upper ? y[1] : x[1])[at];
        }
    }

    // Every binary column assignment with `\sum_z m_z = m`.
    int m = (int)spin.m;
    unsigned long long bits = first_m_combination(m);
    T sum = 0.0;
    do {
        // Column `z` from the endpoint of its assignment `m_z`.
        #pragma unroll
        for (int z = 0; z < D; ++z) {
            const T *source = ((bits >> z) & 1) ? d1 : d0;
            #pragma unroll
            for (int row = 0; row < D; ++row) {
                mixed[row * D + z] = source[row * D + z];
            }
        }

        // Keep the term when `|\det \mathbf D_{\mathrm{RDM}}(m_1,\ldots,m_D)| > tol`.
        T term = det_const<D>(mixed);
        if (magnitude(term) > tol) {
            sum += term;
        }
    } while (next_m_combination(&bits, D));

    // Scale by `{}^{xw}\tilde S`.
    return spin.pref * sum;
}

/// @brief Same-spin rank-`K` transition-density element with `m = 0` and run-time augmented
/// order beyond the fixed ranks, the counterpart of `xw_rdmk_same_m0_gen_prepared`: the
/// determinant is kept when its magnitude exceeds `tol`, then scaled by `{}^{xw}\tilde S`.
/// @param spin Same-spin intermediates of the combination.
/// @param f Extended contractions of the combination and spin.
/// @param rdm Slab of the extended contractions.
/// @param s `0` for alpha, `1` for beta, whose scratch holds the labels.
/// @param d Augmented order.
/// @param rx Number of bra pairs.
/// @param k External rank `K`.
/// @param w Scratch of this thread.
/// @param tol Threshold on the determinant.
/// @return The element.
__device__ T xw_rdmk_same_m0_gen(
    const DeviceWicksSpin &spin,
    const DeviceRdmFundamental &f,
    const T *rdm,
    int s,
    int d,
    int rx,
    int k,
    const WickScratch &w,
    double tol
) {
    // `X^{(0)}` on and below the diagonal and in the external block, `Y^{(0)}` above.
    const T *x0 = rdm + f.x[0];
    const T *y0 = rdm + f.y[0];

    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            bool x = i >= j || (rx <= i && j < rx + k);
            w.d0[s][i * d + j] = (x ? x0 : y0)[w.rows[s][i] * f.n + w.cols[s][j]];
        }
    }

    // `{}^{xw}\tilde S \det \mathbf D_{\mathrm{RDM}}`, screened by `tol` before scaling.
    T value;
    if (!det_dynamic(&value, w.d0[s], d, w.work)) {
        return 0.0;
    }

    return magnitude(value) > tol ? spin.pref * value : T(0.0);
}

/// @brief Same-spin rank-`K` transition-density element with `m > 0` and run-time augmented
/// order beyond the fixed ranks, the counterpart of `xw_rdmk_same_gen_prepared`.
/// @param spin Same-spin intermediates of the combination.
/// @param f Extended contractions of the combination and spin.
/// @param rdm Slab of the extended contractions.
/// @param s `0` for alpha, `1` for beta, whose scratch holds the labels.
/// @param d Augmented order.
/// @param rx Number of bra pairs.
/// @param k External rank `K`.
/// @param w Scratch of this thread.
/// @param tol Threshold on each term.
/// @return The element.
__device__ T xw_rdmk_same_gen(
    const DeviceWicksSpin &spin,
    const DeviceRdmFundamental &f,
    const T *rdm,
    int s,
    int d,
    int rx,
    int k,
    const WickScratch &w,
    double tol
) {
    // Both endpoints, `Y^{(m)}` strictly above the diagonal outside the external block and
    // `X^{(m)}` elsewhere.
    const T *x[2] = {rdm + f.x[0], rdm + f.x[1]};
    const T *y[2] = {rdm + f.y[0], rdm + f.y[1]};

    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            bool upper = !(i >= j || (rx <= i && j < rx + k));
            unsigned long long at = w.rows[s][i] * f.n + w.cols[s][j];
            w.d0[s][i * d + j] = (upper ? y[0] : x[0])[at];
            w.d1[s][i * d + j] = (upper ? y[1] : x[1])[at];
        }
    }

    // Every binary column assignment with `\sum_z m_z = m`.
    int m = (int)spin.m;
    unsigned long long bits = first_m_combination(m);
    T sum = 0.0;
    do {
        // Column `z` from the endpoint of its assignment `m_z`.
        for (int z = 0; z < d; ++z) {
            Interleaved<T> source = ((bits >> z) & 1) ? w.d1[s] : w.d0[s];
            for (int row = 0; row < d; ++row) {
                w.mixed[s][row * d + z] = source[row * d + z];
            }
        }
        // Keep the term when `|\det \mathbf D_{\mathrm{RDM}}(m_1,\ldots,m_D)| > tol`.
        T term;
        if (det_dynamic(&term, w.mixed[s], d, w.work) && magnitude(term) > tol) {
            sum += term;
        }
    } while (next_m_combination(&bits, d));

    // Scale by `{}^{xw}\tilde S`.
    return spin.pref * sum;
}

/// @brief Choose the fixed-order transition-density kernel of augmented order `d`, the
/// counterpart of `dispatch_rdm_ranks!`: `xw_rdmk_same_m0_const` for `m = 0`,
/// `xw_rdmk_same_m_const` otherwise.
/// @tparam D Order tried at this step of the chain.
/// @param d Augmented order, at most `MAXL + 1`.
/// @param spin Same-spin intermediates of the combination.
/// @param f Extended contractions of the combination and spin.
/// @param rdm Slab of the extended contractions.
/// @param rows Row labels.
/// @param cols Column labels.
/// @param rx Number of bra pairs.
/// @param k External rank `K`.
/// @param tol Threshold.
/// @return The element.
template <int D>
__device__ T dispatch_rdm_ranks(
    int d,
    const DeviceWicksSpin &spin,
    const DeviceRdmFundamental &f,
    const T *rdm,
    const int *rows,
    const int *cols,
    int rx,
    int k,
    double tol
) {
    // Climb the orders until `D = d`, then choose the kernel by `m`; beyond `MAXL + 1` is unused.
    if constexpr (D <= MAXL + 1) {
        if (d != D) {
            return dispatch_rdm_ranks<D + 1>(d, spin, f, rdm, rows, cols, rx, k, tol);
        } else if (spin.m == 0) {
            return xw_rdmk_same_m0_const<D>(spin, f, rdm, rows, cols, rx, k, tol);
        } else {
            return xw_rdmk_same_m_const<D>(spin, f, rdm, rows, cols, rx, k, tol);
        }
    } else {
        return 0.0;
    }
}
