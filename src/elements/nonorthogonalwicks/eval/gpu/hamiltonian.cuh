// elements/nonorthogonalwicks/eval/gpu/hamiltonian.cuh

#pragma once

#include "elements/nonorthogonalwicks/eval/gpu/helpers.cuh"
#include "elements/nonorthogonalwicks/eval/gpu/prepare.cuh"

/// @brief Determinant, cofactors, one-column term `R` and two-column term `Q` of one spin with
/// `m = 0` and fixed order `L`, as `xw_hamiltonian_overlap_m0_const` forms them:
/// `R = \sum_{\eta z} C_{\eta z} \mathcal H_{\eta z}` and
/// `Q = \sum_{\eta<\xi, z<y} (-1)^{\eta+\xi+z+y} \det D[\eta,\xi|z,y]
///      (\mathcal J_{\eta z,\xi y} - \mathcal J_{\eta y,\xi z})`.
/// @tparam L Contraction order.
/// @param spin Same-spin intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param rows Row labels.
/// @param cols Column labels.
/// @param cof Cofactor matrix to write.
/// @param det Determinant to write.
/// @param r One-column term to write.
/// @param q Two-column term to write.
template <int L>
__device__ void xw_hamiltonian_same_m0_const(
    const DeviceWicksSpin &spin,
    const T *slab,
    const int *rows,
    const int *cols,
    T *cof,
    T *det,
    T *r,
    T *q
) {
    // The `m = 0` contraction blocks `X^{(0)}` and `Y^{(0)}`, with `L = 0` keeping one entry.
    constexpr int D = L * L > 0 ? L * L : 1;
    unsigned long long n = spin.nmo;
    const T *x0 = slab + spin.x[0];
    const T *y0 = slab + spin.y[0];

    // `D_{\eta z} = X^{(0)}_{r_\eta c_z}` for `\eta \ge z`, `Y^{(0)}` otherwise.
    T d[D];
    #pragma unroll
    for (int eta = 0; eta < L; ++eta) {
        #pragma unroll
        for (int z = 0; z < L; ++z) {
            d[eta * L + z] = (eta >= z ? x0 : y0)[rows[eta] * n + cols[z]];
        }
    }

    // `\det D` and the cofactors `C_{\eta z}`.
    *det = adjugate_transpose_const<L>(cof, d);

    // `Q`: second minors against the antisymmetrised two-column intermediates.
    T two = 0.0;
    if constexpr (L >= 2) {
        constexpr int M = (L - 2) * (L - 2) > 0 ? (L - 2) * (L - 2) : 1;
        const T *j = slab + spin.j[0];
        T minor[M];
        for (int eta = 0; eta < L; ++eta) {
            for (int xi = eta + 1; xi < L; ++xi) {
                for (int z = 0; z < L; ++z) {
                    for (int y = z + 1; y < L; ++y) {
                        // `\det D[\eta,\xi|z,y]`.
                        second_minor_const<L>(minor, d, eta, xi, z, y);
                        T second = det_const<L - 2>(minor);

                        // `\mathcal J_{\eta z,\xi y} - \mathcal J_{\eta y,\xi z}`.
                        T direct = j[idx4(n, rows[eta], cols[z], rows[xi], cols[y])];
                        T exchange = j[idx4(n, rows[eta], cols[y], rows[xi], cols[z])];

                        // Accumulate with `(-1)^{\eta+\xi+z+y}`.
                        double sign = ((eta + xi + z + y) & 1) == 0 ? 1.0 : -1.0;
                        two = multiply_add(sign * second, direct - exchange, two);
                    }
                }
            }
        }
    }

    *q = two;

    // `R = \sum_{\eta z} C_{\eta z} \mathcal H_{\eta z}`, with `\mathcal H` stored transposed.
    const T *hcol0 = slab + spin.hcol0;
    T one = 0.0;
    #pragma unroll
    for (int z = 0; z < L; ++z) {
        #pragma unroll
        for (int eta = 0; eta < L; ++eta) {
            one = multiply_add(cof[eta * L + z], hcol0[cols[z] * n + rows[eta]], one);
        }
    }

    *r = one;
}

/// @brief Hamiltonian and overlap elements of one combination with `m_\alpha = m_\beta = 0` and
/// fixed orders, the counterpart of `xw_hamiltonian_overlap_m0_const`:
/// `H = p (g_0 d_\alpha d_\beta - d_\beta R_\alpha - d_\alpha R_\beta + Q_\alpha d_\beta
///         + Q_\beta d_\alpha + Q_{\alpha\beta})` and `S = p d_\alpha d_\beta`, with
/// `p = p_x p_w {}^{xw}\tilde S_\alpha {}^{xw}\tilde S_\beta`.
/// @tparam LA Alpha contraction order.
/// @tparam LB Beta contraction order.
/// @param c Intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param rows_a Alpha row labels.
/// @param cols_a Alpha column labels.
/// @param rows_b Beta row labels.
/// @param cols_b Beta column labels.
/// @param phase Product of the four excitation phases `p_x p_w`.
/// @param enuc Nuclear repulsion energy.
/// @param h Hamiltonian element to write.
/// @param s Overlap element to write.
template <int LA, int LB>
__device__ void xw_hamiltonian_overlap_m0_const(
    const DeviceWicksCombination &c,
    const T *slab,
    const int *rows_a,
    const int *cols_a,
    const int *rows_b,
    const int *cols_b,
    double phase,
    double enuc,
    T *h,
    T *s
) {
    // Cofactor sizes, kept at least one so an order of zero still declares arrays.
    constexpr int DA = LA * LA > 0 ? LA * LA : 1;
    constexpr int DB = LB * LB > 0 ? LB * LB : 1;

    // `d_\sigma`, `C^\sigma`, `R_\sigma` and `Q_\sigma` of each spin.
    T cof_a[DA], cof_b[DB];
    T det_a, det_b, r_a, r_b, q_a, q_b;
    xw_hamiltonian_same_m0_const<LA>(c.spin[0], slab, rows_a, cols_a, cof_a, &det_a, &r_a, &q_a);
    xw_hamiltonian_same_m0_const<LB>(c.spin[1], slab, rows_b, cols_b, cof_b, &det_b, &r_b, &q_b);

    // `Q_{\alpha\beta} = \sum_{\eta z, \xi y} C^\alpha_{\eta z} \mathcal{II}_{\eta z,\xi y}
    // C^\beta_{\xi y}`.
    unsigned long long n = c.mixed.nab;
    const T *ii = slab + c.mixed.ii[0][0][0][0];
    T mixed = 0.0;
    for (int z = 0; z < LA; ++z) {
        for (int eta = 0; eta < LA; ++eta) {
            T inner = 0.0;
            #pragma unroll
            for (int y = 0; y < LB; ++y) {
                #pragma unroll
                for (int xi = 0; xi < LB; ++xi) {
                    T value = ii[idx4(n, rows_a[eta], cols_a[z], rows_b[xi], cols_b[y])];
                    inner = multiply_add(cof_b[xi * LB + y], value, inner);
                }
            }
            mixed = multiply_add(cof_a[eta * LA + z], inner, mixed);
        }
    }

    // `g_0 = E_nuc + F^h_{0,\alpha} + F^h_{0,\beta} + (V_{0,\alpha\alpha} + V_{0,\beta\beta}) / 2
    //        + V_{\alpha\beta,0}`.
    T g0 = enuc + c.spin[0].f0h[0] + 0.5 * c.spin[0].v0[0] + c.spin[1].f0h[0]
        + 0.5 * c.spin[1].v0[0] + c.mixed.vab0[0][0];

    // `g_0 d_\alpha d_\beta - d_\beta R_\alpha - d_\alpha R_\beta + Q_\alpha d_\beta
    //  + Q_\beta d_\alpha + Q_{\alpha\beta}`.
    T det_ab = det_a * det_b;
    T core = g0 * det_ab;
    core = multiply_add(-det_b, r_a, core);
    core = multiply_add(-det_a, r_b, core);
    core = multiply_add(q_a, det_b, core);
    core = multiply_add(q_b, det_a, core);
    core += mixed;

    // `p = p_x p_w {}^{xw}\tilde S_\alpha {}^{xw}\tilde S_\beta`.
    T p = phase * c.spin[0].pref * c.spin[1].pref;
    *h = p * core;
    *s = p * det_ab;
}

/// @brief Same-spin overlap `s`, one-body `H_1` and two-body `H_2` sums of one spin with fixed
/// order `L`, the counterpart of `xw_hamiltonian_same_m_const`, over the distributions of `m` onto
/// the two operator contractions and the `L` columns. `H_2` carries the factor two of the
/// one-column class; the caller applies the Hamiltonian's one half.
/// @tparam L Contraction order.
/// @param spin Same-spin intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param rows Row labels.
/// @param cols Column labels.
/// @param d0 All-`m_i = 0` endpoint.
/// @param d1 All-`m_i = 1` endpoint.
/// @param overlap Overlap sum to write.
/// @param one One-body sum to write.
/// @param two Two-body sum to write.
template <int L>
__device__ void xw_hamiltonian_same_m_const(
    const DeviceWicksSpin &spin,
    const T *slab,
    const int *rows,
    const int *cols,
    const T *d0,
    const T *d1,
    T *overlap,
    T *one,
    T *two
) {
    // Matrix size, kept at least one so `L = 0` still declares arrays.
    constexpr int D = L * L > 0 ? L * L : 1;

    // Start the three sums from zero.
    *overlap = 0.0;
    *one = 0.0;
    *two = 0.0;

    // No distribution satisfies `m_1 + m_2 + \sum_z m_z = m` when `m > L + 2`.
    int m = (int)spin.m;
    if (m > L + 2) {
        return;
    }

    // Matrix of the current distribution and its cofactors.
    unsigned long long n = spin.nmo;
    T mixed[D], cof[D];

    // Bits 0 and 1 are the operator assignments `m_1` and `m_2`; bits `2..L+2` select the columns.
    unsigned long long bits = first_m_combination(m);
    do {
        // Column `z` of `D` comes from the endpoint of its assignment `m_z`.
        #pragma unroll
        for (int z = 0; z < L; ++z) {
            const T *source = ((bits >> (z + 2)) & 1) ? d1 : d0;
            #pragma unroll
            for (int row = 0; row < L; ++row) {
                mixed[row * L + z] = source[row * L + z];
            }
        }

        // Operator assignments, `\det D` and the cofactors.
        int m1 = bits & 1;
        int m2 = (bits >> 1) & 1;
        T det = adjugate_transpose_const<L>(cof, mixed);

        // Overlap class: both operator assignments are zero.
        if (m1 == 0 && m2 == 0) {
            *overlap += det;
        }

        // One-body class for `m_2 = 0`:
        // `F^h_0{}^{(m_1)} d - \sum_{\eta z} C_{\eta z} \mathcal F^{h(m_1, m_z)}_{\eta z}`.
        if (m2 == 0) {
            T replacement = 0.0;
            #pragma unroll
            for (int z = 0; z < L; ++z) {
                const T *fh = slab + spin.fh[m1][(bits >> (z + 2)) & 1];
                #pragma unroll
                for (int eta = 0; eta < L; ++eta) {
                    replacement = multiply_add(
                        cof[eta * L + z], fh[cols[z] * n + rows[eta]], replacement);
                }
            }

            *one += det * spin.f0h[m1] - replacement;
        }

        // Scalar and one-column classes:
        // `V_0^{(m_1+m_2)} d - 2 \sum_{\eta z} C_{\eta z} \mathcal V^{(m_1, m_2, m_z)}_{\eta z}`.
        T replacement = 0.0;
        #pragma unroll
        for (int z = 0; z < L; ++z) {
            const T *v = slab + spin.v[m1][m2][(bits >> (z + 2)) & 1];
            #pragma unroll
            for (int eta = 0; eta < L; ++eta) {
                replacement = multiply_add(
                    cof[eta * L + z], v[cols[z] * n + rows[eta]], replacement);
            }
        }

        T term = det * spin.v0[m1 + m2] - 2.0 * replacement;

        // Two-column class: the ordered pairs fixing `(\eta, z)` or `(\xi, y)` enter with
        // `(-1)^{\eta+\xi+z+y}`, those fixing `(\eta, y)` or `(\xi, z)` with the opposite sign.
        if constexpr (L >= 2) {
            constexpr int M = (L - 2) * (L - 2) > 0 ? (L - 2) * (L - 2) : 1;
            T minor[M];
            for (int eta = 0; eta < L; ++eta) {
                for (int xi = eta + 1; xi < L; ++xi) {
                    for (int z = 0; z < L; ++z) {
                        for (int y = z + 1; y < L; ++y) {
                            // `\det D[\eta,\xi|z,y]`.
                            second_minor_const<L>(minor, mixed, eta, xi, z, y);
                            T second = det_const<L - 2>(minor);

                            // Fixed and other label pairs `(row, column)` of the four ordered
                            // terms.
                            const int ordered[4][4] = {
                                {eta, z, xi, y},
                                {xi, y, eta, z},
                                {eta, y, xi, z},
                                {xi, z, eta, y},
                            };

                            // Each term reads the `\mathcal J` slot of its column assignments.
                            T entries[4];
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const int *o = ordered[k];
                                int mf = (bits >> (o[1] + 2)) & 1;
                                int mo = (bits >> (o[3] + 2)) & 1;
                                bool swap;
                                const T *j = slab + spin.j[jslot(m1, m2, mo, mf, &swap)];

                                // A slot stored for the exchanged assignment reads the label pairs
                                // swapped.
                                entries[k] = swap
                                    ? j[idx4(n, rows[o[2]], cols[o[3]], rows[o[0]], cols[o[1]])]
                                    : j[idx4(n, rows[o[0]], cols[o[1]], rows[o[2]], cols[o[3]])];
                            }

                            // Accumulate the signed difference with `(-1)^{\eta+\xi+z+y}`.
                            T difference =
                                (entries[0] + entries[1]) - (entries[2] + entries[3]);
                            double sign = ((eta + xi + z + y) & 1) == 0 ? 1.0 : -1.0;
                            term = multiply_add(sign * second, difference, term);
                        }
                    }
                }
            }
        }

        *two += term;
    } while (next_m_combination(&bits, L + 2));
}

/// @brief Hamiltonian and overlap elements of one combination with `m_\alpha > 0` or
/// `m_\beta > 0` and fixed orders, the counterpart of `xw_hamiltonian_overlap_m_const`:
/// `S = p s_\alpha s_\beta` and
/// `H = E_nuc S + p [H_{2,\alpha\beta} + H_{1,\alpha} s_\beta + H_{1,\beta} s_\alpha
///                   + H_{2,\alpha\alpha} s_\beta / 2 + H_{2,\beta\beta} s_\alpha / 2]`.
/// @tparam LA Alpha contraction order.
/// @tparam LB Beta contraction order.
/// @param c Intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param rows_a Alpha row labels.
/// @param cols_a Alpha column labels.
/// @param rows_b Beta row labels.
/// @param cols_b Beta column labels.
/// @param phase Product of the four excitation phases `p_x p_w`.
/// @param enuc Nuclear repulsion energy.
/// @param h Hamiltonian element to write.
/// @param s Overlap element to write.
template <int LA, int LB>
__device__ void xw_hamiltonian_overlap_m_const(
    const DeviceWicksCombination &c,
    const T *slab,
    const int *rows_a,
    const int *cols_a,
    const int *rows_b,
    const int *cols_b,
    double phase,
    double enuc,
    T *h,
    T *s
) {
    // Matrix sizes, kept at least one so an order of zero still declares arrays.
    constexpr int DA = LA * LA > 0 ? LA * LA : 1;
    constexpr int DB = LB * LB > 0 ? LB * LB : 1;

    // Both endpoints of both spins, `D^{(m)}_{\eta z} = X^{(m)}_{r_\eta c_z}` for `\eta \ge z`,
    // `Y^{(m)}` otherwise; alpha first.
    T d0_a[DA], d1_a[DA], d0_b[DB], d1_b[DB];
    unsigned long long na = c.spin[0].nmo;
    unsigned long long nb = c.spin[1].nmo;
    #pragma unroll
    for (int eta = 0; eta < LA; ++eta) {
        #pragma unroll
        for (int z = 0; z < LA; ++z) {
            unsigned long long at = rows_a[eta] * na + cols_a[z];
            d0_a[eta * LA + z] = (slab + (eta >= z ? c.spin[0].x[0] : c.spin[0].y[0]))[at];
            d1_a[eta * LA + z] = (slab + (eta >= z ? c.spin[0].x[1] : c.spin[0].y[1]))[at];
        }
    }

    // Beta endpoints.
    #pragma unroll
    for (int eta = 0; eta < LB; ++eta) {
        #pragma unroll
        for (int z = 0; z < LB; ++z) {
            unsigned long long at = rows_b[eta] * nb + cols_b[z];
            d0_b[eta * LB + z] = (slab + (eta >= z ? c.spin[1].x[0] : c.spin[1].y[0]))[at];
            d1_b[eta * LB + z] = (slab + (eta >= z ? c.spin[1].x[1] : c.spin[1].y[1]))[at];
        }
    }

    // Same-spin sums `s_\sigma`, `H_{1,\sigma}` and `H_{2,\sigma\sigma}` of each spin.
    T s_a, h1_a, h2_a, s_b, h1_b, h2_b;
    xw_hamiltonian_same_m_const<LA>(
        c.spin[0], slab, rows_a, cols_a, d0_a, d1_a, &s_a, &h1_a, &h2_a);
    xw_hamiltonian_same_m_const<LB>(
        c.spin[1], slab, rows_b, cols_b, d0_b, d1_b, &s_b, &h1_b, &h2_b);

    // Mixed-spin sum over the independent alpha and beta distributions; bit 0 of each spin's
    // assignment is the operator contraction and the rest select the columns.
    T h2_ab = 0.0;
    int ma = (int)c.spin[0].m;
    int mb = (int)c.spin[1].m;

    if (ma <= LA + 1 && mb <= LB + 1) {
        // Mixed-spin dimension and the per-distribution matrices and cofactors.
        unsigned long long n = c.mixed.nab;
        T mixed_a[DA], mixed_b[DB], cof_a[DA], cof_b[DB];

        // Every alpha distribution.
        unsigned long long bits_a = first_m_combination(ma);
        do {
            // Alpha column `z` from the endpoint of its assignment `m_{\alpha z}`.
            #pragma unroll
            for (int z = 0; z < LA; ++z) {
                const T *source = ((bits_a >> (z + 1)) & 1) ? d1_a : d0_a;
                #pragma unroll
                for (int row = 0; row < LA; ++row) {
                    mixed_a[row * LA + z] = source[row * LA + z];
                }
            }

            // Alpha operator assignment `m_{\alpha 0}`, `d_\alpha` and `C^\alpha`.
            int ma0 = bits_a & 1;
            T det_a = adjugate_transpose_const<LA>(cof_a, mixed_a);

            // Every beta distribution; beta column `y` from the endpoint of `m_{\beta y}`.
            unsigned long long bits_b = first_m_combination(mb);
            do {
                #pragma unroll
                for (int y = 0; y < LB; ++y) {
                    const T *source = ((bits_b >> (y + 1)) & 1) ? d1_b : d0_b;
                    #pragma unroll
                    for (int row = 0; row < LB; ++row) {
                        mixed_b[row * LB + y] = source[row * LB + y];
                    }
                }

                // Beta operator assignment `m_{\beta 0}`, `d_\beta` and `C^\beta`.
                int mb0 = bits_b & 1;
                T det_b = adjugate_transpose_const<LB>(cof_b, mixed_b);

                // Scalar class `V_{\alpha\beta,0}^{(m_{\alpha 0},m_{\beta 0})} d_\alpha d_\beta`.
                T term = c.mixed.vab0[ma0][mb0] * (det_a * det_b);

                // `-d_\beta \sum_{\eta z} C^\alpha_{\eta z} \mathcal V^\alpha_{\eta z}`.
                T replacement_a = 0.0;
                #pragma unroll
                for (int z = 0; z < LA; ++z) {
                    const T *v = slab + c.mixed.vab[ma0][mb0][(bits_a >> (z + 1)) & 1];
                    #pragma unroll
                    for (int eta = 0; eta < LA; ++eta) {
                        replacement_a = multiply_add(
                            cof_a[eta * LA + z], v[cols_a[z] * n + rows_a[eta]], replacement_a);
                    }
                }
                term = multiply_add(-det_b, replacement_a, term);

                // `-d_\alpha \sum_{\xi y} C^\beta_{\xi y} \mathcal V^\beta_{\xi y}`.
                T replacement_b = 0.0;
                #pragma unroll
                for (int y = 0; y < LB; ++y) {
                    const T *v = slab + c.mixed.vba[mb0][ma0][(bits_b >> (y + 1)) & 1];
                    #pragma unroll
                    for (int xi = 0; xi < LB; ++xi) {
                        replacement_b = multiply_add(
                            cof_b[xi * LB + y], v[cols_b[y] * n + rows_b[xi]], replacement_b);
                    }
                }
                term = multiply_add(-det_a, replacement_b, term);

                // `\sum_{\eta z, \xi y} C^\alpha_{\eta z} \mathcal{II}_{\eta z,\xi y}
                // C^\beta_{\xi y}`, each block chosen by the four assignments.
                for (int z = 0; z < LA; ++z) {
                    int maz = (bits_a >> (z + 1)) & 1;
                    for (int eta = 0; eta < LA; ++eta) {
                        T inner = 0.0;
                        #pragma unroll
                        for (int y = 0; y < LB; ++y) {
                            const T *ii =
                                slab + c.mixed.ii[ma0][maz][mb0][(bits_b >> (y + 1)) & 1];
                            #pragma unroll
                            for (int xi = 0; xi < LB; ++xi) {
                                T value =
                                    ii[idx4(n, rows_a[eta], cols_a[z], rows_b[xi], cols_b[y])];
                                inner = multiply_add(cof_b[xi * LB + y], value, inner);
                            }
                        }
                        term = multiply_add(cof_a[eta * LA + z], inner, term);
                    }
                }

                h2_ab += term;
            } while (next_m_combination(&bits_b, LB + 1));
        } while (next_m_combination(&bits_a, LA + 1));
    }

    // `H_{2,\alpha\beta} + H_{1,\alpha} s_\beta + H_{1,\beta} s_\alpha
    //  + H_{2,\alpha\alpha} s_\beta / 2 + H_{2,\beta\beta} s_\alpha / 2`.
    T core = h2_ab;
    core = multiply_add(h1_a, s_b, core);
    core = multiply_add(h1_b, s_a, core);
    core = multiply_add(0.5 * h2_a, s_b, core);
    core = multiply_add(0.5 * h2_b, s_a, core);

    // `p = p_x p_w {}^{xw}\tilde S_\alpha {}^{xw}\tilde S_\beta`, `S = p s_\alpha s_\beta` and
    // `H = E_nuc S + p [\ldots]`.
    T p = phase * c.spin[0].pref * c.spin[1].pref;
    T overlap = p * (s_a * s_b);
    *s = overlap;
    *h = multiply_add(enuc, overlap, p * core);
}

/// @brief Run-time-order counterpart of `xw_hamiltonian_same_m0_const` for orders beyond the fixed
/// ranks, its matrices in the scratch.
/// @param spin Same-spin intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param s `0` for alpha, `1` for beta.
/// @param l Contraction order.
/// @param w Scratch of this thread, with the labels of spin `s` written.
/// @param det Determinant to write.
/// @param r One-column term to write.
/// @param q Two-column term to write.
__device__ void xw_hamiltonian_same_m0_gen(
    const DeviceWicksSpin &spin,
    const T *slab,
    int s,
    int l,
    const WickScratch &w,
    T *det,
    T *r,
    T *q
) {
    // Labels, matrix and cofactors of spin `s` in the scratch.
    Interleaved<int> rows = w.rows[s];
    Interleaved<int> cols = w.cols[s];
    Interleaved<T> d = w.d0[s];
    Interleaved<T> cof = w.cof[s];

    // `D_{\eta z} = X^{(0)}_{r_\eta c_z}` for `\eta \ge z`, `Y^{(0)}` otherwise.
    unsigned long long n = spin.nmo;
    for (int eta = 0; eta < l; ++eta) {
        for (int z = 0; z < l; ++z) {
            d[eta * l + z] = (slab + (eta >= z ? spin.x[0] : spin.y[0]))[rows[eta] * n + cols[z]];
        }
    }

    // `\det D` and the cofactors `C_{\eta z}`.
    if (!adjugate_transpose_dynamic(det, cof, d, l, w.work)) {
        // Retain the overlap alone, and clear the cofactors used by the mixed-spin class.
        if (!det_dynamic(det, d, l, w.work)) {
            *det = 0.0;
        }
        for (int i = 0; i < l * l; ++i) {
            cof[i] = 0.0;
        }
        *r = 0.0;
        *q = 0.0;
        return;
    }

    // `Q`: second minors against the antisymmetrised two-column intermediates.
    const T *j = slab + spin.j[0];
    T two = 0.0;
    for (int eta = 0; eta < l; ++eta) {
        for (int xi = eta + 1; xi < l; ++xi) {
            for (int z = 0; z < l; ++z) {
                for (int y = z + 1; y < l; ++y) {
                    // `\det D[\eta,\xi|z,y]`.
                    second_minor_dynamic(w.minor, d, l, eta, xi, z, y);
                    T second;
                    if (!det_dynamic(&second, w.minor, l - 2, w.work)) {
                        continue;
                    }

                    // `\mathcal J_{\eta z,\xi y} - \mathcal J_{\eta y,\xi z}`.
                    T direct = j[idx4(n, rows[eta], cols[z], rows[xi], cols[y])];
                    T exchange = j[idx4(n, rows[eta], cols[y], rows[xi], cols[z])];

                    // Accumulate with `(-1)^{\eta+\xi+z+y}`.
                    double sign = ((eta + xi + z + y) & 1) == 0 ? 1.0 : -1.0;
                    two = multiply_add(sign * second, direct - exchange, two);
                }
            }
        }
    }

    *q = two;

    // `R = \sum_{\eta z} C_{\eta z} \mathcal H_{\eta z}`, with `\mathcal H` stored transposed.
    const T *hcol0 = slab + spin.hcol0;
    T one = 0.0;
    for (int z = 0; z < l; ++z) {
        for (int eta = 0; eta < l; ++eta) {
            one = multiply_add(cof[eta * l + z], hcol0[cols[z] * n + rows[eta]], one);
        }
    }

    *r = one;
}

/// @brief Hamiltonian and overlap elements of one combination with `m_\alpha = m_\beta = 0`
/// beyond the fixed ranks, the generic counterpart of `xw_hamiltonian_overlap_m0_gen_prepared`:
/// `H` and `S` as in `xw_hamiltonian_overlap_m0_const`.
/// @param c Intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param la Alpha contraction order.
/// @param lb Beta contraction order.
/// @param w Scratch of this thread, with the labels of both spins written.
/// @param phase Product of the four excitation phases `p_x p_w`.
/// @param enuc Nuclear repulsion energy.
/// @param h Hamiltonian element to write.
/// @param s Overlap element to write.
__device__ void xw_hamiltonian_overlap_m0_gen(
    const DeviceWicksCombination &c,
    const T *slab,
    int la,
    int lb,
    const WickScratch &w,
    double phase,
    double enuc,
    T *h,
    T *s
) {
    // `d_\sigma`, `R_\sigma` and `Q_\sigma` of each spin, with the cofactors `C^\sigma` left in
    // the scratch.
    T det_a, det_b, r_a, r_b, q_a, q_b;
    xw_hamiltonian_same_m0_gen(c.spin[0], slab, 0, la, w, &det_a, &r_a, &q_a);
    xw_hamiltonian_same_m0_gen(c.spin[1], slab, 1, lb, w, &det_b, &r_b, &q_b);

    // `Q_{\alpha\beta} = \sum_{\eta z, \xi y} C^\alpha_{\eta z} \mathcal{II}_{\eta z,\xi y}
    // C^\beta_{\xi y}`.
    unsigned long long n = c.mixed.nab;
    const T *ii = slab + c.mixed.ii[0][0][0][0];
    T mixed = 0.0;
    for (int z = 0; z < la; ++z) {
        for (int eta = 0; eta < la; ++eta) {
            T inner = 0.0;
            for (int y = 0; y < lb; ++y) {
                for (int xi = 0; xi < lb; ++xi) {
                    T value =
                        ii[idx4(n, w.rows[0][eta], w.cols[0][z], w.rows[1][xi], w.cols[1][y])];
                    inner = multiply_add(w.cof[1][xi * lb + y], value, inner);
                }
            }
            mixed = multiply_add(w.cof[0][eta * la + z], inner, mixed);
        }
    }

    // `g_0 = E_nuc + F^h_{0,\alpha} + F^h_{0,\beta} + (V_{0,\alpha\alpha} + V_{0,\beta\beta}) / 2
    //        + V_{\alpha\beta,0}`.
    T g0 = enuc + c.spin[0].f0h[0] + 0.5 * c.spin[0].v0[0] + c.spin[1].f0h[0]
        + 0.5 * c.spin[1].v0[0] + c.mixed.vab0[0][0];

    // `g_0 d_\alpha d_\beta - d_\beta R_\alpha - d_\alpha R_\beta + Q_\alpha d_\beta
    //  + Q_\beta d_\alpha + Q_{\alpha\beta}`.
    T det_ab = det_a * det_b;
    T core = g0 * det_ab;
    core = multiply_add(-det_b, r_a, core);
    core = multiply_add(-det_a, r_b, core);
    core = multiply_add(q_a, det_b, core);
    core = multiply_add(q_b, det_a, core);
    core += mixed;

    // `p = p_x p_w {}^{xw}\tilde S_\alpha {}^{xw}\tilde S_\beta`.
    T p = phase * c.spin[0].pref * c.spin[1].pref;
    *h = p * core;
    *s = p * det_ab;
}

/// @brief Run-time-order counterpart of `xw_hamiltonian_same_m_const` for orders beyond the fixed
/// ranks, its matrices in the scratch.
/// @param spin Same-spin intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param s `0` for alpha, `1` for beta.
/// @param l Contraction order.
/// @param w Scratch of this thread, with the labels and endpoints of spin `s` written.
/// @param overlap Overlap sum to write.
/// @param one One-body sum to write.
/// @param two Two-body sum to write.
__device__ void xw_hamiltonian_same_m_gen(
    const DeviceWicksSpin &spin,
    const T *slab,
    int s,
    int l,
    const WickScratch &w,
    T *overlap,
    T *one,
    T *two
) {
    // Start the three sums from zero.
    *overlap = 0.0;
    *one = 0.0;
    *two = 0.0;

    // No distribution satisfies `m_1 + m_2 + \sum_z m_z = m` when `m > L + 2`.
    int m = (int)spin.m;
    if (m > l + 2) {
        return;
    }

    // Labels of spin `s`, the matrix of the current distribution and its cofactors.
    Interleaved<int> rows = w.rows[s];
    Interleaved<int> cols = w.cols[s];
    Interleaved<T> mixed = w.mixed[s];
    Interleaved<T> cof = w.cof[s];
    unsigned long long n = spin.nmo;

    // Bits 0 and 1 are the operator assignments `m_1` and `m_2`; bits `2..L+2` select the columns.
    unsigned long long bits = first_m_combination(m);
    do {
        // Column `z` of `D` comes from the endpoint of its assignment `m_z`.
        for (int z = 0; z < l; ++z) {
            Interleaved<T> source = ((bits >> (z + 2)) & 1) ? w.d1[s] : w.d0[s];
            for (int row = 0; row < l; ++row) {
                mixed[row * l + z] = source[row * l + z];
            }
        }

        // Operator assignments, `\det D` and the cofactors.
        int m1 = bits & 1;
        int m2 = (bits >> 1) & 1;
        T det;
        if (!adjugate_transpose_dynamic(&det, cof, mixed, l, w.work)) {
            // Only distributions with both operator assignments zero enter the overlap.
            if (m1 == 0 && m2 == 0 && det_dynamic(&det, mixed, l, w.work)) {
                *overlap += det;
            }
            continue;
        }

        // Overlap class: both operator assignments are zero.
        if (m1 == 0 && m2 == 0) {
            *overlap += det;
        }

        // One-body class for `m_2 = 0`:
        // `F^h_0{}^{(m_1)} d - \sum_{\eta z} C_{\eta z} \mathcal F^{h(m_1, m_z)}_{\eta z}`.
        if (m2 == 0) {
            T replacement = 0.0;
            for (int z = 0; z < l; ++z) {
                const T *fh = slab + spin.fh[m1][(bits >> (z + 2)) & 1];
                for (int eta = 0; eta < l; ++eta) {
                    replacement = multiply_add(
                        cof[eta * l + z], fh[cols[z] * n + rows[eta]], replacement);
                }
            }

            *one += det * spin.f0h[m1] - replacement;
        }

        // Scalar and one-column classes:
        // `V_0^{(m_1+m_2)} d - 2 \sum_{\eta z} C_{\eta z} \mathcal V^{(m_1, m_2, m_z)}_{\eta z}`.
        T replacement = 0.0;
        for (int z = 0; z < l; ++z) {
            const T *v = slab + spin.v[m1][m2][(bits >> (z + 2)) & 1];
            for (int eta = 0; eta < l; ++eta) {
                replacement = multiply_add(
                    cof[eta * l + z], v[cols[z] * n + rows[eta]], replacement);
            }
        }

        T term = det * spin.v0[m1 + m2] - 2.0 * replacement;

        // Reuse the full cofactor buffer after the one-column terms. As in
        // `xw_hamiltonian_overlap_gen_prepared`, factor each first minor only once.
        for (int eta = 0; eta < l - 1; ++eta) {
            for (int z = 0; z < l - 1; ++z) {
                if (!minor_adjt(cof, mixed, l, eta, z, w)) {
                    continue;
                }

                for (int xi = eta + 1; xi < l; ++xi) {
                    for (int y = z + 1; y < l; ++y) {
                        // The cofactor already includes `(-1)^{(\xi-1)+(y-1)}`.
                        T second = cof[(xi - 1) * (l - 1) + y - 1];

                        // Fixed and other label pairs `(row, column)` of the four ordered terms.
                        const int ordered[4][4] = {
                            {eta, z, xi, y},
                            {xi, y, eta, z},
                            {eta, y, xi, z},
                            {xi, z, eta, y},
                        };

                        // Each term reads the `\mathcal J` slot of its column assignments.
                        T entries[4];
                        for (int k = 0; k < 4; ++k) {
                            const int *o = ordered[k];
                            int mf = (bits >> (o[1] + 2)) & 1;
                            int mo = (bits >> (o[3] + 2)) & 1;
                            bool swap;
                            const T *j = slab + spin.j[jslot(m1, m2, mo, mf, &swap)];

                            // A slot stored for the exchanged assignment reads the label pairs
                            // swapped.
                            entries[k] = swap
                                ? j[idx4(n, rows[o[2]], cols[o[3]], rows[o[0]], cols[o[1]])]
                                : j[idx4(n, rows[o[0]], cols[o[1]], rows[o[2]], cols[o[3]])];
                        }

                        // Accumulate the signed difference with `(-1)^{\eta+z}`.
                        T difference = (entries[0] + entries[1]) - (entries[2] + entries[3]);
                        double sign = ((eta + z) & 1) == 0 ? 1.0 : -1.0;
                        term = multiply_add(sign * second, difference, term);
                    }
                }
            }
        }

        *two += term;
    } while (next_m_combination(&bits, l + 2));
}

/// @brief Hamiltonian and overlap elements of one combination with `m_\alpha > 0` or
/// `m_\beta > 0` beyond the fixed ranks, the generic counterpart of
/// `xw_hamiltonian_overlap_gen_prepared`: `H` and `S` as in `xw_hamiltonian_overlap_m_const`.
/// @param c Intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param la Alpha contraction order.
/// @param lb Beta contraction order.
/// @param w Scratch of this thread, with the labels of both spins written.
/// @param phase Product of the four excitation phases `p_x p_w`.
/// @param enuc Nuclear repulsion energy.
/// @param h Hamiltonian element to write.
/// @param s Overlap element to write.
__device__ void xw_hamiltonian_overlap_gen(
    const DeviceWicksCombination &c,
    const T *slab,
    int la,
    int lb,
    const WickScratch &w,
    double phase,
    double enuc,
    T *h,
    T *s
) {
    // Both endpoints of both spins, `D^{(m)}_{\eta z} = X^{(m)}_{r_\eta c_z}` for `\eta \ge z`,
    // `Y^{(m)}` otherwise.
    int l[2] = {la, lb};
    for (int k = 0; k < 2; ++k) {
        unsigned long long n = c.spin[k].nmo;
        for (int eta = 0; eta < l[k]; ++eta) {
            for (int z = 0; z < l[k]; ++z) {
                unsigned long long at = w.rows[k][eta] * n + w.cols[k][z];
                w.d0[k][eta * l[k] + z] =
                    (slab + (eta >= z ? c.spin[k].x[0] : c.spin[k].y[0]))[at];
                w.d1[k][eta * l[k] + z] =
                    (slab + (eta >= z ? c.spin[k].x[1] : c.spin[k].y[1]))[at];
            }
        }
    }

    // Same-spin sums `s_\sigma`, `H_{1,\sigma}` and `H_{2,\sigma\sigma}` of each spin.
    T s_a, h1_a, h2_a, s_b, h1_b, h2_b;
    xw_hamiltonian_same_m_gen(c.spin[0], slab, 0, la, w, &s_a, &h1_a, &h2_a);
    xw_hamiltonian_same_m_gen(c.spin[1], slab, 1, lb, w, &s_b, &h1_b, &h2_b);

    // Mixed-spin sum over the independent alpha and beta distributions.
    T h2_ab = 0.0;
    int ma = (int)c.spin[0].m;
    int mb = (int)c.spin[1].m;

    if (ma <= la + 1 && mb <= lb + 1) {
        // Mixed-spin dimension, then every alpha distribution.
        unsigned long long n = c.mixed.nab;
        unsigned long long bits_a = first_m_combination(ma);
        do {
            // Alpha column `z` from the endpoint of its assignment `m_{\alpha z}`.
            for (int z = 0; z < la; ++z) {
                Interleaved<T> source = ((bits_a >> (z + 1)) & 1) ? w.d1[0] : w.d0[0];
                for (int row = 0; row < la; ++row) {
                    w.mixed[0][row * la + z] = source[row * la + z];
                }
            }

            // Alpha operator assignment `m_{\alpha 0}`, `d_\alpha` and `C^\alpha`.
            int ma0 = bits_a & 1;
            T det_a;
            if (!adjugate_transpose_dynamic(&det_a, w.cof[0], w.mixed[0], la, w.work)) {
                continue;
            }

            // Every beta distribution; beta column `y` from the endpoint of `m_{\beta y}`.
            unsigned long long bits_b = first_m_combination(mb);
            do {
                for (int y = 0; y < lb; ++y) {
                    Interleaved<T> source = ((bits_b >> (y + 1)) & 1) ? w.d1[1] : w.d0[1];
                    for (int row = 0; row < lb; ++row) {
                        w.mixed[1][row * lb + y] = source[row * lb + y];
                    }
                }

                // Beta operator assignment `m_{\beta 0}`, `d_\beta` and `C^\beta`.
                int mb0 = bits_b & 1;
                T det_b;
                if (!adjugate_transpose_dynamic(&det_b, w.cof[1], w.mixed[1], lb, w.work)) {
                    continue;
                }

                // Scalar class `V_{\alpha\beta,0}^{(m_{\alpha 0},m_{\beta 0})} d_\alpha d_\beta`.
                T term = c.mixed.vab0[ma0][mb0] * (det_a * det_b);

                // `-d_\beta \sum_{\eta z} C^\alpha_{\eta z} \mathcal V^\alpha_{\eta z}`.
                T replacement_a = 0.0;
                for (int z = 0; z < la; ++z) {
                    const T *v = slab + c.mixed.vab[ma0][mb0][(bits_a >> (z + 1)) & 1];
                    for (int eta = 0; eta < la; ++eta) {
                        replacement_a = multiply_add(w.cof[0][eta * la + z],
                            v[w.cols[0][z] * n + w.rows[0][eta]], replacement_a);
                    }
                }
                term = multiply_add(-det_b, replacement_a, term);

                // `-d_\alpha \sum_{\xi y} C^\beta_{\xi y} \mathcal V^\beta_{\xi y}`.
                T replacement_b = 0.0;
                for (int y = 0; y < lb; ++y) {
                    const T *v = slab + c.mixed.vba[mb0][ma0][(bits_b >> (y + 1)) & 1];
                    for (int xi = 0; xi < lb; ++xi) {
                        replacement_b = multiply_add(w.cof[1][xi * lb + y],
                            v[w.cols[1][y] * n + w.rows[1][xi]], replacement_b);
                    }
                }
                term = multiply_add(-det_a, replacement_b, term);

                // `\sum_{\eta z, \xi y} C^\alpha_{\eta z} \mathcal{II}_{\eta z,\xi y}
                // C^\beta_{\xi y}`, each block chosen by the four assignments.
                for (int z = 0; z < la; ++z) {
                    int maz = (bits_a >> (z + 1)) & 1;
                    for (int eta = 0; eta < la; ++eta) {
                        T inner = 0.0;
                        for (int y = 0; y < lb; ++y) {
                            const T *ii =
                                slab + c.mixed.ii[ma0][maz][mb0][(bits_b >> (y + 1)) & 1];
                            for (int xi = 0; xi < lb; ++xi) {
                                T value = ii[idx4(n, w.rows[0][eta], w.cols[0][z],
                                    w.rows[1][xi], w.cols[1][y])];
                                inner = multiply_add(w.cof[1][xi * lb + y], value, inner);
                            }
                        }
                        term = multiply_add(w.cof[0][eta * la + z], inner, term);
                    }
                }

                h2_ab += term;
            } while (next_m_combination(&bits_b, lb + 1));
        } while (next_m_combination(&bits_a, la + 1));
    }

    // `H_{2,\alpha\beta} + H_{1,\alpha} s_\beta + H_{1,\beta} s_\alpha
    //  + H_{2,\alpha\alpha} s_\beta / 2 + H_{2,\beta\beta} s_\alpha / 2`.
    T core = h2_ab;
    core = multiply_add(h1_a, s_b, core);
    core = multiply_add(h1_b, s_a, core);
    core = multiply_add(0.5 * h2_a, s_b, core);
    core = multiply_add(0.5 * h2_b, s_a, core);

    // `p = p_x p_w {}^{xw}\tilde S_\alpha {}^{xw}\tilde S_\beta`, `S = p s_\alpha s_\beta` and
    // `H = E_nuc S + p [\ldots]`.
    T p = phase * c.spin[0].pref * c.spin[1].pref;
    T overlap = p * (s_a * s_b);
    *s = overlap;
    *h = multiply_add(enuc, overlap, p * core);
}

/// @brief Choose the fixed-order Hamiltonian kernel of orders `(la, lb)`, the counterpart of
/// `dispatch_hamiltonian_ranks!`: `xw_hamiltonian_overlap_m0_const` when both spins have `m = 0`,
/// `xw_hamiltonian_overlap_m_const` otherwise. The chain walks every `(LA, LB)` with
/// `LA + LB \le` `MAXL`.
/// @tparam LA Alpha order tried at this step of the chain.
/// @tparam LB Beta order tried at this step of the chain.
/// @param la Alpha contraction order.
/// @param lb Beta contraction order.
/// @param c Intermediates of the combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param labels Alpha rows and columns, then beta rows and columns.
/// @param phase Product of the four excitation phases `p_x p_w`.
/// @param enuc Nuclear repulsion energy.
/// @param h Hamiltonian element to write.
/// @param s Overlap element to write.
template <int LA, int LB>
__device__ void dispatch_hamiltonian_ranks(
    int la,
    int lb,
    const DeviceWicksCombination &c,
    const T *slab,
    const int (&labels)[4][MAXL],
    double phase,
    double enuc,
    T *h,
    T *s
) {
    // Walk `LB` up within `LA + LB \le` `MAXL`, then the next `LA`, until `(LA, LB) = (la, lb)`;
    // then choose the kernel by `m`.
    if constexpr (LA <= MAXL) {
        if constexpr (LA + LB > MAXL) {
            dispatch_hamiltonian_ranks<LA + 1, 0>(la, lb, c, slab, labels, phase, enuc, h, s);
        } else if (la != LA || lb != LB) {
            dispatch_hamiltonian_ranks<LA, LB + 1>(la, lb, c, slab, labels, phase, enuc, h, s);
        } else if (c.spin[0].m == 0 && c.spin[1].m == 0) {
            xw_hamiltonian_overlap_m0_const<LA, LB>(
                c, slab, labels[0], labels[1], labels[2], labels[3], phase, enuc, h, s);
        } else {
            xw_hamiltonian_overlap_m_const<LA, LB>(
                c, slab, labels[0], labels[1], labels[2], labels[3], phase, enuc, h, s);
        }
    }
}

/// @brief Hamiltonian and overlap elements of one determinant pair, summed over every near-zero
/// branch combination of the reference pair, the counterpart of
/// `xw_hamiltonian_overlap_prepared_batched`. Pairs within the host's fixed ranks,
/// `R_{x\alpha} + R_{x\beta} \le` `MAXEXCIT` and `R_{w\alpha} + R_{w\beta} \le` `MAXEXCIT`, take
/// the fixed-order kernels and the rest the generic evaluators.
/// @param pair Location of the reference pair's combinations.
/// @param combinations Intermediates of every combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param bra Bra determinant, excited from reference `x`.
/// @param ket Ket determinant, excited from reference `w`.
/// @param enuc Nuclear repulsion energy.
/// @param w Scratch of this thread.
/// @param h Hamiltonian element to write.
/// @param s Overlap element to write.
__device__ void xw_hamiltonian_overlap(
    const DeviceWicksPair &pair,
    const DeviceWicksCombination *combinations,
    const T *slab,
    const DeviceDeterminant &bra,
    const DeviceDeterminant &ket,
    double enuc,
    const WickScratch &w,
    T *h,
    T *s
) {
    // Every combination of the pair shares the orbital spaces and so the labels.
    const DeviceWicksCombination &first = combinations[pair.start];
    int nocc_a = (int)first.spin[0].nocc;
    int nocc_b = (int)first.spin[1].nocc;

    // Each determinant's excitation rank, the reference orbitals of both spins it leaves empty.
    int rank_bra = nocc_a - count_below(bra.occupation[0], nocc_a)
        + nocc_b - count_below(bra.occupation[1], nocc_b);
    int rank_ket = nocc_a - count_below(ket.occupation[0], nocc_a)
        + nocc_b - count_below(ket.occupation[1], nocc_b);
    bool fixed = rank_bra <= MAXEXCIT && rank_ket <= MAXEXCIT;

    // `p_x p_w`, the four excitation phases, and the number of branch combinations.
    double phase = bra.phase[0] * bra.phase[1] * ket.phase[0] * ket.phase[1];
    unsigned long long ncombination = pair.na * pair.nb;

    // Sum `H` and `S` over the combinations.
    *h = 0.0;
    *s = 0.0;

    if (fixed) {
        // Fixed ranks: labels in registers and the order-`(L_\alpha, L_\beta)` kernels.
        int labels[4][MAXL];
        int la = construct_determinant_indices(
            first.spin[0], bra.occupation[0], ket.occupation[0], labels[0], labels[1]);
        int lb = construct_determinant_indices(
            first.spin[1], bra.occupation[1], ket.occupation[1], labels[2], labels[3]);
        for (unsigned long long k = 0; k < ncombination; ++k) {
            T hk, sk;
            dispatch_hamiltonian_ranks<0, 0>(
                la, lb, combinations[pair.start + k], slab, labels, phase, enuc, &hk, &sk);

            *h += hk;
            *s += sk;
        }
    } else {
        // Larger ranks: labels in the scratch and the generic evaluators, chosen by `m`.
        int la = construct_determinant_indices(
            first.spin[0], bra.occupation[0], ket.occupation[0], w.rows[0], w.cols[0]);
        int lb = construct_determinant_indices(
            first.spin[1], bra.occupation[1], ket.occupation[1], w.rows[1], w.cols[1]);
        for (unsigned long long k = 0; k < ncombination; ++k) {
            const DeviceWicksCombination &c = combinations[pair.start + k];
            T hk, sk;
            if (c.spin[0].m == 0 && c.spin[1].m == 0) {
                xw_hamiltonian_overlap_m0_gen(c, slab, la, lb, w, phase, enuc, &hk, &sk);
            } else {
                xw_hamiltonian_overlap_gen(c, slab, la, lb, w, phase, enuc, &hk, &sk);
            }

            *h += hk;
            *s += sk;
        }
    }
}
