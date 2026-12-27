// noci/factorise/gpu/onebody.cu
// Kernels of DeviceOneBodyFactorisation. Each grouped cross-frame product uses
// two cuBLAS multiplications in the chemistry scalar T. For real chemistry and
// complex Krylov vectors, adjacent rows carry the real and imaginary parts.
// Each rank applies whole group pairs. Both directions reuse the same two
// [S, F] tables, whether stored or regenerated from Wick intermediates.
// Coupling projections batch the three same-parent vectors with forward S tables.

#include "elements/nonorthogonalwicks/eval/gpu/mod.cuh"
#include "elements/orthogonal/eval/gpu/mod.cuh"
#include "elements/gpu/pairs.cuh"
#include "noci/factorise/gpu/onebody.cuh"

/// @brief Read a Krylov scalar from one or two chemistry-scalar planes.
/// @param values Position of the first plane.
/// @param stride Distance to the second plane, if present.
/// @return The coefficient in the Krylov scalar.
__device__ inline R coefficient(const T *values, Index stride) {
#if PLANES == 2
    return R(values[0], values[stride]);
#else
    return values[0];
#endif
}

/// @brief Pack `C_{s_1 s_2}` into the zeroed source rectangle.
/// @param entries Source entries ordered by alpha and beta string.
/// @param n Number of entries.
/// @param first First spin, zero for alpha and one for beta.
/// @param ns First-spin row length.
/// @param x Input amplitudes.
/// @param c Source matrix with first-spin strings contiguous.
extern "C" __global__ void pack_coefficients_device(
    const DeviceFactorEntry *entries, Index n, Index first, Index ns, const R *x, T *c
) {
    const Index k = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;

    // Only the first occurrence writes the sum for a repeated pair.
    const auto &e = entries[k];
    if (k && entries[k - 1].spin[0] == e.spin[0] && entries[k - 1].spin[1] == e.spin[1]) return;

    R value = x[e.det];
    for (Index j = k + 1; j < n && entries[j].spin[0] == e.spin[0]
                                  && entries[j].spin[1] == e.spin[1]; ++j) {
        value += x[entries[j].det];
    }

    // The first table has the reverse orientation. Conjugating each chemistry
    // plane leaves real and imaginary components over real orbitals unchanged.
    for (int p = 0; p < PLANES; ++p) {
        c[(PLANES * e.spin[1 - first] + p) * ns + e.spin[first]] = conjugate(plane(value, p));
    }
}

/// @brief Transpose `(\Theta, \Theta^F)` to `(\Theta^F + \lambda\Theta, \Theta)`.
/// @param theta First product with adjacent overlap and Fock halves in each row.
/// @param nt Number of first-spin target strings.
/// @param ns Number of second-spin source strings.
/// @param lambda Coefficient of the overlap in `F + \lambda S`.
/// @param out Input for the second product, with second-spin strings contiguous.
extern "C" __global__ void transform_intermediate_device(
    const T *theta, Index nt, Index ns, R lambda, T *out
) {
    // The extra column shifts adjacent rows across shared-memory banks
    // when the warp reads the transposed tile.
    constexpr int WIDTH = 32;
    constexpr int AREA = WIDTH * (WIDTH + 1);
    __shared__ alignas(R) unsigned char storage[2 * AREA * sizeof(R)];
    R *s = reinterpret_cast<R *>(storage);
    R *f = s + AREA;

    const Index tiles = (nt + WIDTH - 1) / WIDTH;
    const Index row = (blockIdx.x / tiles) * WIDTH;
    const Index col = (blockIdx.x % tiles) * WIDTH;

    // A complex shift mixes the real and imaginary planes before the second GEMM.
    for (int k = threadIdx.y; k < WIDTH; k += blockDim.y) {
        if (row + k < ns && col + threadIdx.x < nt) {
            const Index j = k * (WIDTH + 1) + threadIdx.x;
            const T *x = theta + (row + k) * PLANES * 2 * nt + col + threadIdx.x;
            s[j] = coefficient(x, 2 * nt);
            f[j] = coefficient(x + nt, 2 * nt);

            // Restore the forward factors before applying the same shift in both directions.
#ifdef CHEMISTRY_COMPLEX
            s[j] = conjugate(s[j]);
            f[j] = conjugate(f[j]);
#endif
            f[j] += lambda * s[j];
        }
    }
    __syncthreads();

    // Swap the tile axes so the second product reads consecutive source strings.
    for (int k = threadIdx.y; k < WIDTH; k += blockDim.y) {
        if (col + k < nt && row + threadIdx.x < ns) {
            const Index j = threadIdx.x * (WIDTH + 1) + k;
            for (int p = 0; p < PLANES; ++p) {
                T *y = out + ((col + k) * PLANES + p) * 2 * ns + row + threadIdx.x;
                y[0] = plane(f[j], p);
                y[ns] = plane(s[j], p);
            }
        }
    }
}

/// @brief Accumulate the product only at actual target determinants on this rank.
/// @param entries Target string pairs and vector indices.
/// @param n Number of target entries.
/// @param first First spin in the contraction.
/// @param width Number of second-spin target strings.
/// @param product Dense product over both target strings.
/// @param y Result in the original determinant order.
extern "C" __global__ void unpack_coefficients_device(
    const DeviceFactorEntry *entries, Index n, Index first, Index width, const T *product, R *y
) {
    const Index k = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const auto &e = entries[k];
    const Index j = e.spin[first] * PLANES * width + e.spin[1 - first];
    y[e.det] += coefficient(product + j, width);
}

/// @brief Same-parent orthogonal one-body action, one thread per target determinant of this
/// worker's alpha strings.
///
/// Row `k` adds its single-excitation couplings `\sum_s F_{ts} x_s` and its identical-occupation
/// terms `\sum_s (F_{ts} + \lambda S_{ts}) x_s`, each held in compressed rows.
///
/// @param single_offsets Start of each row's single couplings, `ntarget + 1` entries.
/// @param single_source Source position of each single coupling.
/// @param single_f Fock element of each single coupling.
/// @param same_offsets Start of each row's identical-occupation terms, `ntarget + 1` entries.
/// @param same_source Source position of each identical-occupation term.
/// @param same_f Fock element of each identical-occupation term.
/// @param same_s Overlap element of each identical-occupation term.
/// @param targets Position of each target in `y`.
/// @param alphas Alpha string of each target.
/// @param ntarget Number of targets.
/// @param worker Index of this worker.
/// @param nworker Number of workers.
/// @param x Source determinant vector.
/// @param lambda Overlap shift `\lambda`.
/// @param y Target determinant vector to accumulate into.
extern "C" __global__ void apply_one_body_orthogonal(
    const unsigned long long *single_offsets,
    const unsigned long long *single_source,
    const T *single_f,
    const unsigned long long *same_offsets,
    const unsigned long long *same_source,
    const T *same_f,
    const T *same_s,
    const unsigned long long *targets,
    const unsigned long long *alphas,
    unsigned long long ntarget,
    unsigned long long worker,
    unsigned long long nworker,
    const R *x,
    R lambda,
    R *y
) {
    // One thread per target row `k`, skipping rows outside this worker's alpha strings.
    unsigned long long k = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (k >= ntarget || alphas[k] % nworker != worker) {
        return;
    }

    // Identical occupations, `(F_{ts} + \lambda S_{ts}) x_s`.
    R value = 0.0;
    for (unsigned long long j = same_offsets[k]; j < same_offsets[k + 1]; ++j) {
        value += (same_f[j] + lambda * same_s[j]) * x[same_source[j]];
    }

    // Single-excitation couplings, `F_{ts} x_s`.
    for (unsigned long long j = single_offsets[k]; j < single_offsets[k + 1]; ++j) {
        value += single_f[j] * x[single_source[j]];
    }

    // Each target appears once per pair, so the addition is race-free.
    y[targets[k]] += value;
}

/// One string in host packet order. Its original column locates it in the BLAS product.
struct FactorString {
    /// First (hole, particle) pair in the shared orbital array.
    unsigned long long offset;
    /// Number of substitutions relative to the parent.
    unsigned int rank;
    /// Original BLAS column before grouping the host packets.
    unsigned int column;
    /// Fermionic phase of the canonical excitation order.
    double phase;
};

/// A spin string with its first orbital pair resolved.
struct FactorStringView {
    /// First (hole, particle) pair of this string.
    const uchar2 *orbitals;
    /// Number of substitutions relative to the parent.
    int rank;
    /// Fermionic phase of the canonical excitation order.
    double phase;
};

/// @brief Resolve a string's orbital offset for the current row.
/// @param state Canonical string in packet order.
/// @param orbitals Contiguous orbital pairs for this parent and spin.
/// @return The string and its orbital labels.
__device__ FactorStringView factor_string(const FactorString &state, const uchar2 *orbitals) {
    return {orbitals + state.offset, (int)state.rank, state.phase};
}

/// Wick labels in the host packet's order, bra (a - nocc, i) followed by ket (nvirt + j, b).
/// @tparam Row Select the row label when true and the column label otherwise.
template <bool Row>
struct FactorLabels {
    /// Canonical substitutions of the bra.
    const uchar2 *bra;
    /// Canonical substitutions of the ket.
    const uchar2 *ket;
    /// Number of substitutions belonging to the bra.
    int rx;
    /// Occupied orbitals of this spin.
    int nocc;
    /// Virtual orbitals of this spin.
    int nvirt;
    __device__ int operator[](int i) const {
        // Bra virtuals precede ket occupied orbitals in the contraction row basis.
        if (i < rx) {
            const uchar2 p = bra[i];
            return Row ? p.y - nocc : p.x;
        }

        const uchar2 p = ket[i - rx];
        return Row ? nvirt + p.x : p.y;
    }
};

/// @brief The overlap is the rank-zero transition density. Use the original Wick contractions
/// with no external labels and zero screening tolerance. The caller supplies both phases.
/// @tparam L Fixed order for a single zero-nullity branch, negative for the general kernel.
/// @tparam Dynamic Whether the rank requires runtime LU workspace.
/// @param pair Branch counts and start of the ordered pair.
/// @param combinations Intermediates of every branch combination.
/// @param slab Original Wick contractions.
/// @param s Spin, zero for alpha and one for beta.
/// @param l Total contraction order.
/// @param rows Contraction row labels.
/// @param cols Contraction column labels.
/// @param w Per-thread Wick scratch.
/// @return Overlap summed over this spin's branches.
template <int L, bool Dynamic, typename Rows, typename Cols>
__device__ __forceinline__ T spin_overlap(
    const DeviceWicksPair &pair, const DeviceWicksCombination *combinations, const T *slab,
    int s, int l, Rows rows, Cols cols, WickScratch w
) {
    // The runtime determinant needs row and column labels but no cofactors. Each
    // unused cofactor entry has room for both integer labels of a contraction.
    if constexpr (Dynamic) {
        w.rows[s] = w.cof[s].reinterpret<int>();
        w.cols[s] = {w.rows[s].base + 1, w.rows[s].stride};
        for (int i = 0; i < l; ++i) {
            w.rows[s][i] = rows[i];
            w.cols[s][i] = cols[i];
        }
    }

    Index branches = s == 0 ? pair.na : pair.nb;
    Index step = s == 0 ? pair.nb : 1;
    T sum = 0.0;
    for (Index k = 0; k < branches; ++k) {
        const auto &spin = combinations[pair.start + k * step].spin[s];
        if (spin.m > l) continue;
        DeviceRdmFundamental f{{spin.x[0], spin.x[1]}, {spin.y[0], spin.y[1]}, spin.nmo};
        if constexpr (L > 0) {
            // A specialised rank pair has just one branch, with m = 0.
            return xw_rdmk_same_m0_const<L>(spin, f, slab, rows, cols, 0, 0, 0.0);
        } else if constexpr (Dynamic) {
            sum += spin.m == 0 ? xw_rdmk_same_m0_gen(spin, f, slab, s, l, 0, 0, w, 0.0)
                               : xw_rdmk_same_gen(spin, f, slab, s, l, 0, 0, w, 0.0);
        } else if (l == 0) {
            sum += spin.pref;
        } else {
            sum += dispatch_rdm_ranks<1>(l, spin, f, slab, rows, cols, 0, 0, 0.0);
        }
    }
    return sum;
}

/// Evaluate one pair of the host's same-rank packets. Fixed ranks with one `m = 0`
/// branch can call the specialised Wick evaluator without the dynamic LU workspace.
/// @tparam RX Bra excitation rank, or -1 for the general evaluator.
/// @tparam RW Ket excitation rank, or -1 for the general evaluator.
/// @tparam OverlapOnly Whether to omit the Fock action.
/// @param pair Locations of the ordered pair in the branch table.
/// @param combinations Wick metadata of each near-zero corner.
/// @param slab Resident Wick intermediates.
/// @param bra Bra orbital labels, rank and phase.
/// @param ket Ket orbital labels, rank and phase.
/// @param s Spin index, zero for alpha and one for beta.
/// @param w Per-thread workspace for runtime ranks.
/// @param overlap Overlap including both excitation phases.
/// @param fock Generalised Fock factor with the same phases.
template <int RX, int RW, bool OverlapOnly>
__device__ __forceinline__ void cached_spin_factor(
    const DeviceWicksPair &pair, const DeviceWicksCombination *combinations, const T *slab,
    const FactorStringView &bra, const FactorStringView &ket, int s, const WickScratch &w,
    T *overlap, T *fock
) {
    // All near-zero branches share the same occupied and virtual dimensions.
    const auto &first = combinations[pair.start].spin[s];
    int nocc = (int)first.nocc;
    int nvirt = (int)first.nmo - nocc;
    int rx = RX >= 0 ? RX : bra.rank;
    FactorLabels<true> rows{bra.orbitals, ket.orbitals, rx, nocc, nvirt};
    FactorLabels<false> cols{bra.orbitals, ket.orbitals, rx, nocc, nvirt};
    double phase = bra.phase * ket.phase;

    // A high-rank string needs all its labels, even when the combined order fits MAXL.
    int l = RX >= 0 ? RX + RW : bra.rank + ket.rank;
    if constexpr (RX < 0) {
        if (bra.rank > MAXEXCIT || ket.rank > MAXEXCIT) {
            if constexpr (OverlapOnly) {
                *overlap = phase * spin_overlap<-1, true>(
                    pair, combinations, slab, s, l, rows, cols, w);
            } else {
                xw_spin_factor_prepared<false>(pair, combinations, slab, s, l, rows, cols, w,
                                               phase, overlap, fock);
            }
            return;
        }
    }

    // Neighbouring sources of a packet share the hole labels, as in `OneBodyFactor::packed`.
    constexpr int size = RX >= 0 ? RX + RW : (MAXL > 0 ? MAXL : 1);
    int fixed_rows[size], fixed_cols[size];
    #pragma unroll
    for (int i = 0; i < l; ++i) {
        fixed_rows[i] = rows[i];
        fixed_cols[i] = cols[i];
    }

    // For one `m = 0` branch, restore the excitation phases after the same
    // fixed-order contraction. Other branches retain the full distribution sum.
    if constexpr (OverlapOnly) {
        *overlap = phase * spin_overlap<RX + RW, false>(
            pair, combinations, slab, s, l, fixed_rows, fixed_cols, w);
    } else if constexpr (RX >= 0) {
        xw_onebody_m0_const<RX + RW>(first, slab, fixed_rows, fixed_cols, overlap, fock);
        *overlap = phase * (*overlap);
        *fock = phase * (*fock);
    } else {
        xw_spin_factor_prepared<true>(pair, combinations, slab, s, l, fixed_rows, fixed_cols, w,
                                      phase, overlap, fock);
    }
}

/// @brief Same-spin overlap and optional generalised-Fock table of one transient parent pair, the
/// counterpart of `build_spin_one_body_factors` for all target spin strings.
/// `S_{ts}` and `F_{ts}` between target string `t` and source string `s`, summed over the
/// near-zero branches and carrying both excitation phases, row-major `[t, S/F, s]`. The Wick
/// intermediates are oriented by the ordered reference pair `(x, w)`, whose bra is the target when
/// `target_left` holds and the source otherwise; real factors are the same either way round.
/// Threads take table entries in a fixed stride of the grid, each with its own scratch slice.
/// @tparam RX Bra excitation rank, or -1 for the general evaluator.
/// @tparam RW Ket excitation rank, or -1 for the general evaluator.
/// @tparam OverlapOnly Whether to write only the row-major overlap table `[t, s]`.
///
/// @param pairs Location of each ordered reference pair's combinations.
/// @param combinations Wick intermediates of every combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param pair Ordered reference pair `x * nref + w` of the factors.
/// @param target_left Whether the target strings are the bra of the reference pair.
/// @param s `0` for alpha, `1` for beta.
/// @param targets All target spin strings in canonical parent order.
/// @param target_orbitals Cached orbital labels of the target strings.
/// @param ntarget Number of target spin strings in this rank group.
/// @param sources Source spin strings.
/// @param source_orbitals Cached orbital labels of the source strings.
/// @param nsource Number of source spin strings in this rank group.
/// @param stride Number of source spin strings across all groups.
/// @param scratch Wick scratch of every thread of the grid.
/// @param lmax Largest contraction order of the table.
/// @param factors Overlap and optional generalised-Fock rows of the factor table.
template <int RX, int RW, bool OverlapOnly>
__device__ __forceinline__ void build_spin_one_body_factors_device(
    const DeviceWicksPair *pairs,
    const DeviceWicksCombination *combinations,
    const T *slab,
    unsigned long long pair,
    int target_left,
    int s,
    const FactorString *targets,
    const uchar2 *target_orbitals,
    unsigned long long ntarget,
    const FactorString *sources,
    const uchar2 *source_orbitals,
    unsigned long long nsource,
    unsigned long long stride,
    T *scratch,
    unsigned long long lmax,
    T *factors
) {
    unsigned long long thread = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    unsigned long long nthread = (unsigned long long)gridDim.x * blockDim.x;

    WickScratch w{};
    if constexpr (RX < 0) {
        w = wick_scratch(scratch, thread, nthread, (int)lmax, s);
    }

    // Grid-stride loop over table entries `k = t \cdot nsource + s`.
    for (unsigned long long k = thread; k < ntarget * nsource; k += nthread) {
        unsigned long long row = k / nsource;
        unsigned long long column = k % nsource;
        FactorStringView target = factor_string(targets[row], target_orbitals);
        FactorStringView source = factor_string(sources[column], source_orbitals);

        // `S_{ts}` and `F_{ts}` with the bra of the ordered reference pair first.
        const auto &bra = target_left ? target : source;
        const auto &ket = target_left ? source : target;
        T overlap, fock;
        cached_spin_factor<RX, RW, OverlapOnly>(
            pairs[pair], combinations, slab, bra, ket, s, w, &overlap, &fock);

        // Restore the target bra before applying the shift, as on the host.
        Index index = (OverlapOnly ? 1 : 2) * stride * targets[row].column + sources[column].column;
        factors[index] = target_left ? overlap : conjugate(overlap);
        if constexpr (!OverlapOnly) {
            factors[index + stride] = target_left ? fock : conjugate(fock);
        }
    }
}

// Give each fixed pair a C entry point so the driver can launch one rank group
// without reserving registers for the other orders or the general evaluator.
#define FACTORROWS(NAME, RX, RW, OVERLAP)                                                         \
    extern "C" __global__ void NAME(                                                              \
        const DeviceWicksPair *pairs, const DeviceWicksCombination *combinations, const T *slab,  \
        Index pair, int target_left, int s, const FactorString *targets,                          \
        const uchar2 *target_orbitals, Index ntarget, const FactorString *sources,                \
        const uchar2 *source_orbitals, Index nsource, Index stride, T *scratch, Index lmax,       \
        T *factors                                                                                \
    ) {                                                                                           \
        build_spin_one_body_factors_device<RX, RW, OVERLAP>(                                      \
            pairs, combinations, slab, pair, target_left, s, targets, target_orbitals, ntarget,   \
            sources, source_orbitals, nsource, stride, scratch, lmax, factors);                   \
    }

FACTORROWS(build_spin_one_body_factor_rows, -1, -1, false)
FACTORROWS(build_spin_overlap_factor_rows, -1, -1, true)
#define SPINRANKS(RX, RW)                                                                        \
    FACTORROWS(build_spin_one_body_factor_rows_##RX##_##RW, RX, RW, false)                       \
    FACTORROWS(build_spin_overlap_factor_rows_##RX##_##RW, RX, RW, true)
#include "spin_ranks.cuh"
#undef SPINRANKS
#undef FACTORROWS

/// @brief Diagonals `F_{II}` and `S_{II}` of every determinant, the counterpart of
/// `OneBodyFactorisation::diagonals`. Each diagonal pair takes the engine
/// `route` chooses: the Slater-Condon integrals of `DeviceOrthogonal` for an orthonormal parent,
/// otherwise the Wick spin factors, `S = S_\alpha S_\beta` and `F = F_\alpha S_\beta + S_\alpha
/// F_\beta`. Threads take determinants in a fixed stride of the grid, each with its own scratch
/// slice.
///
/// @param pairs Location of each ordered reference pair's combinations, or null without the Wick
/// intermediates on the GPU.
/// @param combinations Wick intermediates of every combination, or null.
/// @param nref Number of references.
/// @param slab Device slab of `DeviceWicks`, or null.
/// @param parents Orthogonal integrals record of each parent.
/// @param integrals Device array of `DeviceOrthogonal`.
/// @param dets All `ndet` determinants in the order of the device records.
/// @param ndet Number of determinants.
/// @param scratch Wick scratch of every thread of the grid.
/// @param lmax Largest contraction order of either spin.
/// @param f_diag Diagonal of `F` in device record order.
/// @param s_diag Diagonal of `S` in the same order as `f_diag`.
extern "C" __global__ void diagonals(
    const DeviceWicksPair *pairs,
    const DeviceWicksCombination *combinations,
    unsigned long long nref,
    const T *slab,
    const DeviceOrthogonalParent *parents,
    const T *integrals,
    const DeviceDeterminant *dets,
    unsigned long long ndet,
    T *scratch,
    unsigned long long lmax,
    T *f_diag,
    T *s_diag
) {
    unsigned long long thread = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    unsigned long long nthread = (unsigned long long)gridDim.x * blockDim.x;

    // This thread's slice of the Wick scratch, `11 L^2 + 2 L` entries.
    WickScratch w = wick_scratch(scratch, thread, nthread, (int)lmax);

    // Grid-stride loop over determinants `I`.
    for (unsigned long long k = thread; k < ndet; k += nthread) {
        const DeviceDeterminant det = dets[k];
        T f = 0.0;
        T s = 0.0;

        // `F_{II}` and `S_{II}` by the engine the pair dispatch routes `(I, I)` to.
        switch (route(det, det, 1, parents[det.parent].fock)) {
            case RouteZero:
                break;
            case RouteOrthogonal:
                xw_fock_orthogonal(parents[det.parent], integrals, det, det, &f, &s);
                break;
            case RouteWicks: {
                // Spin factors `S_\sigma` and `F_\sigma` of each spin, from the diagonal
                // reference pair.
                const DeviceWicksPair &pair = pairs[det.parent * nref + det.parent];
                T factors[2][2];
                for (int spin = 0; spin < 2; ++spin) {
                    const DeviceSpinString string = spin_string(det, spin);
                    xw_spin_factor(
                        pair, combinations, slab, string, string, spin, w, &factors[spin][0],
                        &factors[spin][1]);
                }

                // `S = S_\alpha S_\beta` and `F = F_\alpha S_\beta + S_\alpha F_\beta`.
                s = factors[0][0] * factors[1][0];
                f = factors[0][1] * factors[1][0] + factors[0][0] * factors[1][1];
                break;
            }
        }

        // The host restores the determinant vector order for both diagonals together.
        f_diag[k] = f;
        s_diag[k] = s;
    }
}
