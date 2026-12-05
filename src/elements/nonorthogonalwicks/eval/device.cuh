// elements/nonorthogonalwicks/eval/device.cuh
// Device counterparts of the Wick evaluators of `onebody.rs`, `hamiltonian.rs`, `rdm.rs`,
// `batch.rs` and `helpers.rs`, one determinant pair or spin-string pair per thread, with the same
// two tiers as the host:
//
// - fixed-rank templates on the contraction orders, their matrices in registers:
//   `xw_onebody_m0_const` and `xw_onebody_m_const` for `OneBodyFactor::packed` and `packed_m`, and
//   `xw_hamiltonian_overlap_m0_const` and `xw_hamiltonian_overlap_m_const`, chosen by
//   `dispatch_spin_ranks` and `dispatch_hamiltonian_ranks` within the ranks the host compiles,
//   `R_x, R_w \le` `MAXEXCIT` per spin and `R_{x\alpha} + R_{x\beta}, R_{w\alpha} + R_{w\beta} \le`
//   `MAXEXCIT` for the Hamiltonian, and `xw_rdmk_same_m0_const` and `xw_rdmk_same_m_const` for
//   the transition densities, chosen by `dispatch_rdm_ranks`;
// - generic evaluators of run-time order beyond those ranks, `xw_onebody_gen`,
//   `xw_hamiltonian_overlap_m0_gen`, `xw_hamiltonian_overlap_gen`, `xw_rdmk_same_m0_gen` and
//   `xw_rdmk_same_gen`, their matrices in the per-thread `WickScratch`.
//
// `xw_spin_factor` and `xw_hamiltonian_overlap` are the entry points. They read the intermediates
// that `DeviceWicks` in `view/device.rs` copies, the determinants and spin strings of
// `determinant/state/device.cuh`, and the determinants and cofactors of `maths/wick/device.cuh`.
//
// For bra and ket excitations of one spin with ranks `R_x` and `R_w`, `L = R_x + R_w` contraction
// labels are `(r_k, c_k) = (a_k - N_occ, i_k)` for the bra and `(N_virt + j_k, b_k)` for the ket,
// read from the occupations. The contraction matrix of a distribution `\{m_z\}` has
// `D_{\eta z} = X^{(m_z)}_{r_\eta c_z}` for `\eta \ge z` and `Y^{(m_z)}_{r_\eta c_z}` otherwise;
// its distributions put the `m` zero-overlap orbital pairs on the operator contractions and
// columns, `m_i \in \{0, 1\}`.

#pragma once

#include "determinant/state/device.cuh"
#include "maths/wick/device.cuh"

/// Largest contraction order of one spin within the fixed ranks, a bra and a ket excitation of
/// rank `MAXEXCIT`.
#define MAXL (2 * MAXEXCIT)

/// @brief Same-spin intermediates of one combination, laid out as `DeviceWicksSpin`.
struct DeviceWicksSpin {
    /// Number `m` of zero-overlap orbital pairs.
    unsigned long long m;
    /// Number of molecular orbitals.
    unsigned long long nmo;
    /// Number of occupied orbitals.
    unsigned long long nocc;
    /// Reduced reference overlap with its orbital-pairing phase, `{}^{xw}\tilde S`.
    T pref;
    /// `X^{(m_i)}`, row-major `nmo x nmo`.
    unsigned long long x[2];
    /// `Y^{(m_i)}`, row-major `nmo x nmo`.
    unsigned long long y[2];
    /// Generalised-Fock columns `\mathcal F^{(m_i,m_j)}`, stored transposed.
    unsigned long long ff[2][2];
    /// One-electron columns `\mathcal F^{h(m_i,m_j)}`, stored transposed.
    unsigned long long fh[2][2];
    /// Same-spin one-column `\mathcal V^{(m_i,m_j,m_k)}`, stored transposed.
    unsigned long long v[2][2][2];
    /// Same-spin two-column `\mathcal J` slots, `nmo^4` entries each.
    unsigned long long j[10];
    /// Combined one-column `\mathcal H`, stored transposed, only when both spins have `m = 0`.
    unsigned long long hcol0;
    /// Generalised-Fock reference elements `F_0^{(m_1)}`.
    T f0f[2];
    /// One-electron reference elements `F_0^{h,(m_1)}`.
    T f0h[2];
    /// Same-spin two-electron reference elements `V_0^{(m_1+m_2)}`.
    T v0[3];
};

/// @brief Mixed-spin intermediates of one combination, laid out as `DeviceWicksMixed`.
struct DeviceWicksMixed {
    /// Orbital dimension of the mixed-spin intermediates.
    unsigned long long nab;
    /// Alpha one-column `\mathcal V^{\alpha(m_{\alpha 0},m_{\beta 0},m_{\alpha z})}`, transposed.
    unsigned long long vab[2][2][2];
    /// Beta one-column `\mathcal V^{\beta(m_{\beta 0},m_{\alpha 0},m_{\beta y})}`, transposed.
    unsigned long long vba[2][2][2];
    /// Two-column `\mathcal{II}^{(m_{\alpha 0},m_{\alpha z},m_{\beta 0},m_{\beta y})}`.
    unsigned long long ii[2][2][2][2];
    /// Reference elements `V_{\alpha\beta,0}^{(m_{\alpha 0},m_{\beta 0})}`.
    T vab0[2][2];
    /// Reference elements `V_{\beta\alpha,0}^{(m_{\beta 0},m_{\alpha 0})}`.
    T vba0[2][2];
};

/// @brief Intermediates of one near-zero branch combination, laid out as `DeviceWicksCombination`.
struct DeviceWicksCombination {
    /// Alpha and beta same-spin intermediates.
    DeviceWicksSpin spin[2];
    /// Mixed-spin intermediates.
    DeviceWicksMixed mixed;
};

/// @brief Location of one ordered reference pair's combinations, laid out as `DeviceWicksPair`.
struct DeviceWicksPair {
    /// Position of combination `(0, 0)`; `(i_\alpha, i_\beta)` is at
    /// `start + i_\alpha n_\beta + i_\beta`.
    unsigned long long start;
    /// Number of alpha branches.
    unsigned long long na;
    /// Number of beta branches.
    unsigned long long nb;
};

/// @brief Extended contractions of one combination and spin in the external RDM basis, laid out
/// as `DeviceRdmFundamental` in `view/device.rs`: the counterpart of `RdmFundamental`, each matrix
/// `extend_rdm_d` of the `m_i` endpoint.
struct DeviceRdmFundamental {
    /// Extended `X^{(m_i)}`, row-major `n x n`.
    unsigned long long x[2];
    /// Extended `Y^{(m_i)}`, row-major `n x n`.
    unsigned long long y[2];
    /// Dimension `n_{\text{mo}} + n_{\text{RDM}}`.
    unsigned long long n;
};

/// @brief Per-thread matrices of the generic evaluators, the counterpart of `WickScratch`, carved
/// by `wick_scratch` from a scratch array interleaved across the threads of the grid, so a warp's
/// lanes reading the same entry read consecutive addresses. Index `0` is alpha and `1` beta.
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
    /// Second minor.
    Interleaved<T> minor;
    /// Work area of the Faddeev-LeVerrier recurrence.
    Interleaved<T> work;
};

/// @brief Carve one thread's scratch from a scratch array interleaved across the grid: entry `e`
/// of thread `t` is at `scratch[e * nthread + t]`.
/// @param scratch Scratch of `11 L^2 + 2 L` entries for each thread of the grid, `L = lmax`: eight
/// matrices for the two spins, the second minor and the two recurrence matrices, then the labels.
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

    // Four matrices of each spin, then the second minor and the `2 L^2` recurrence work area.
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

    // Stop once a set bit leaves the `bits` contractions.
    if (successor >= (1ULL << bits)) {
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

/// @brief Contraction labels of one spin, the counterpart of `construct_determinant_indices`.
/// Holes are the reference orbitals below `N_occ` a spin string leaves empty and particles the
/// orbitals from `N_occ` it fills, both ascending.
/// @tparam Labels Label array: registers for the fixed ranks, interleaved scratch otherwise.
/// @param spin Same-spin intermediates of the combination.
/// @param bra Bra spin-string occupation, excited from reference `x`.
/// @param ket Ket spin-string occupation, excited from reference `w`.
/// @param rows Row labels `r_\eta` to write.
/// @param cols Column labels `c_z` to write.
/// @return The order `L = R_x + R_w`.
template <typename Labels>
__device__ int construct_determinant_indices(
    const DeviceWicksSpin &spin,
    const unsigned long long *bra,
    const unsigned long long *ket,
    Labels rows,
    Labels cols
) {
    // Orbital spaces of the frame; ket rows follow the `N_virt` bra virtual rows.
    int nmo = (int)spin.nmo;
    int nocc = (int)spin.nocc;
    int nvirt = nmo - nocc;

    // Bra pairs `(r_k, c_k) = (a_k - N_occ, i_k)`.
    int rx = 0;
    int ax = 0;
    for (int p = 0; p < nmo; ++p) {
        bool filled = (bra[p >> 6] >> (p & 63)) & 1;
        if (p < nocc && !filled) {
            cols[rx++] = p;
        } else if (p >= nocc && filled) {
            rows[ax++] = p - nocc;
        }
    }

    // Ket pairs `(r_{R_x + k}, c_{R_x + k}) = (N_virt + j_k, b_k)`.
    int rw = 0;
    int bw = 0;
    for (int p = 0; p < nmo; ++p) {
        bool filled = (ket[p >> 6] >> (p & 63)) & 1;
        if (p < nocc && !filled) {
            rows[rx + rw++] = nvirt + p;
        } else if (p >= nocc && filled) {
            cols[rx + bw++] = p;
        }
    }

    return rx + rw;
}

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
    unsigned long long bits = m == 0 ? 0 : (1ULL << m) - 1;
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

/// @brief Overlap and generalised-Fock factors of one spin of any `m` and run-time order beyond the
/// fixed ranks, excluding the excitation phases, the generic counterpart of
/// `xw_onebody_gen_prepared`, `S` and `F` as in `xw_onebody_m_const`. With `m = 0` the
/// distribution sums hold the one empty distribution.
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
            if (m != 0) {
                w.d1[s][eta * l + z] = (slab + (eta >= z ? spin.x[1] : spin.y[1]))[at];
            }
        }
    }

    // Bit 0 is the operator assignment `m_1`; bits `1..=L` select the determinant columns.
    unsigned long long bits = m == 0 ? 0 : (1ULL << m) - 1;
    T sum_s = 0.0;
    T sum_f = 0.0;
    do {
        // The zero-nullity branch uses its sole endpoint directly, as on the CPU.
        Interleaved<T> d = w.d0[s];
        if (m != 0) {
            d = w.mixed[s];
            for (int z = 0; z < l; ++z) {
                Interleaved<T> source = ((bits >> (z + 1)) & 1) ? w.d1[s] : w.d0[s];
                for (int row = 0; row < l; ++row) {
                    d[row * l + z] = source[row * l + z];
                }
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
            const T *ff = slab + spin.ff[m1][m == 0 ? 0 : (bits >> (z + 1)) & 1];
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

/// Sum one spin's branches using the same labels for each branch. Alpha visits combinations
/// (k, 0) and beta visits (0, k). Include both strings' excitation phases in the result.
template <bool Fixed, typename Rows, typename Cols>
__device__ void xw_spin_factor_prepared(
    const DeviceWicksPair &pair, const DeviceWicksCombination *combinations, const T *slab,
    int s, int l, Rows rows, Cols cols, const WickScratch &w, double phase, T *overlap, T *fock
) {
    unsigned long long branches = s == 0 ? pair.na : pair.nb;
    unsigned long long step = s == 0 ? pair.nb : 1;
    T sum_s = 0.0;
    T sum_f = 0.0;
    for (unsigned long long k = 0; k < branches; ++k) {
        const DeviceWicksSpin &spin = combinations[pair.start + k * step].spin[s];
        T so, fo;
        if constexpr (Fixed) {
            dispatch_spin_ranks<0>(l, spin, slab, rows, cols, &so, &fo);
        } else {
            xw_onebody_gen(spin, slab, s, l, rows, cols, w, &so, &fo);
        }
        sum_s += so;
        sum_f += fo;
    }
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
    unsigned long long bits = m == 0 ? 0 : (1ULL << m) - 1;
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
        unsigned long long bits_a = ma == 0 ? 0 : (1ULL << ma) - 1;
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
            unsigned long long bits_b = mb == 0 ? 0 : (1ULL << mb) - 1;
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
    unsigned long long bits = m == 0 ? 0 : (1ULL << m) - 1;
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

        // Two-column class: the ordered pairs fixing `(\eta, z)` or `(\xi, y)` enter with
        // `(-1)^{\eta+\xi+z+y}`, those fixing `(\eta, y)` or `(\xi, z)` with the opposite sign.
        for (int eta = 0; eta < l; ++eta) {
            for (int xi = eta + 1; xi < l; ++xi) {
                for (int z = 0; z < l; ++z) {
                    for (int y = z + 1; y < l; ++y) {
                        // `\det D[\eta,\xi|z,y]`.
                        second_minor_dynamic(w.minor, mixed, l, eta, xi, z, y);
                        T second;
                        if (!det_dynamic(&second, w.minor, l - 2, w.work)) {
                            continue;
                        }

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

                        // Accumulate the signed difference with `(-1)^{\eta+\xi+z+y}`.
                        T difference = (entries[0] + entries[1]) - (entries[2] + entries[3]);
                        double sign = ((eta + xi + z + y) & 1) == 0 ? 1.0 : -1.0;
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
        unsigned long long bits_a = ma == 0 ? 0 : (1ULL << ma) - 1;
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
            unsigned long long bits_b = mb == 0 ? 0 : (1ULL << mb) - 1;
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
    unsigned long long bits = (1ULL << m) - 1;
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
    unsigned long long bits = (1ULL << m) - 1;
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
