// noci/factorise/gpu/onebody.cu
// CUDA kernels of `DeviceOneBodyFactorisation` in `gpu/onebody.rs`, the counterpart of
// `OneBodyFactorisation` in `cpu/onebody.rs`. The host loads each kernel by its C name from
// the fatbin compiled by `build/build.rs`.
//
// The spin-factorised one-body operator acts on a determinant vector parent pair by parent pair.
// For a factorised pair, with the first spin's tables `F_1`, `S_1` and the second spin's `F_2`,
// `S_2` (alpha then beta for alpha-first pairs, the reverse for beta-first pairs),
//     T^F_{t_1 s_2} = \sum_{s_1} F_{1, t_1 s_1} D_{s_1 s_2},  T^S likewise with S_1,
//     y_{(t_1, t_2)} += \sum_{s_2} T^F_{t_1 s_2} S_{2, t_2 s_2}
//                       + T^S_{t_1 s_2} (F_{2, t_2 s_2} + \lambda S_{2, t_2 s_2}),
// where `D` holds the source amplitudes at their spin strings. A transient pair regenerates its
// factor rows in batches on every application with `build_spin_one_body_factor_rows`, from the
// Wick intermediates of `elements/nonorthogonalwicks/eval/gpu/mod.cuh`. Same-parent pairs of
// an orthonormal parent apply tabulated Slater-Condon couplings. `diagonals` evaluates the diagonal
// pairs `(I, I)` by the general pair dispatch, as the host's `diagonals` does.
//
// Factor tables and Slater-Condon couplings are in the chemistry scalar `T`; the vectors, the
// overlap shift `\lambda` and the first contractions are in the Krylov scalar `R`.
//
// Across MPI ranks each worker applies the target rows of its first-spin strings `t_1` with
// `t_1 mod nworker = worker`, and those of its alpha strings for an orthogonal pair, as the host
// does; the partial products are summed over ranks afterwards.

#include "elements/nonorthogonalwicks/eval/gpu/mod.cuh"
#include "elements/orthogonal/eval/gpu/mod.cuh"
#include "elements/gpu/pairs.cuh"

/// @brief First contraction of a factorised parent pair, `T^F = F_1 D` and `T^S = S_1 D`.
///
/// One thread forms one element `(t_1, s_2)`. The source determinants are grouped by their
/// second-spin string, so column `s_2` of `D` is the range `offsets[s_2]..offsets[s_2 + 1]` of
/// `first` (first-spin strings) and `sources` (positions in `x`).
///
/// @param f1 First-spin Fock factors, row-major `n_t1 x n_s1`.
/// @param s1 First-spin overlap factors, row-major `n_t1 x n_s1`.
/// @param n_s1 Number of source first-spin strings.
/// @param offsets Start of each second-spin string's sources, `n_s2 + 1` entries.
/// @param first First-spin string of each source.
/// @param sources Position of each source in `x`.
/// @param x Source determinant vector.
/// @param row_start First target string in this batch.
/// @param n_t1 Number of target first-spin strings in this batch.
/// @param n_s2 Number of source second-spin strings.
/// @param worker Index of this worker.
/// @param nworker Number of workers.
/// @param first_f Output `T^F` for all first-spin targets, row-major with `n_s2` columns.
/// @param first_s Output `T^S` in the same global order as `first_f`.
extern "C" __global__ void apply_one_body_factorised_first(
    const T *f1,
    const T *s1,
    unsigned long long n_s1,
    const unsigned long long *offsets,
    const unsigned long long *first,
    const unsigned long long *sources,
    const R *x,
    unsigned long long row_start,
    unsigned long long n_t1,
    unsigned long long n_s2,
    unsigned long long worker,
    unsigned long long nworker,
    R *first_f,
    R *first_s
) {
    // One thread per element `(t_1, s_2)` of `T^F` and `T^S`.
    unsigned long long idx = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (idx >= n_t1 * n_s2) {
        return;
    }

    // Only this worker's rows `t_1 mod nworker = worker` are formed.
    unsigned long long row = idx / n_s2;
    unsigned long long t1 = row_start + row;
    unsigned long long s2 = idx % n_s2;
    if (nworker > 1 && t1 % nworker != worker) {
        return;
    }

    // Rows `F_{1, t_1 \cdot}` and `S_{1, t_1 \cdot}` of the first-spin tables.
    const T *f1row = f1 + row * n_s1;
    const T *s1row = s1 + row * n_s1;

    // `T^F_{t_1 s_2} = \sum_{s_1} F_{1, t_1 s_1} D_{s_1 s_2}` and likewise `T^S`, summed over the
    // sources of second-spin string `s_2`.
    R af = 0.0;
    R as = 0.0;
    for (unsigned long long k = offsets[s2]; k < offsets[s2 + 1]; ++k) {
        R xe = x[sources[k]];
        af += f1row[first[k]] * xe;
        as += s1row[first[k]] * xe;
    }

    // The second contraction gathers arbitrary first-spin targets, so each batch
    // writes its global rows in `T^F` and `T^S`.
    unsigned long long out = row_start * n_s2 + idx;
    first_f[out] = af;
    first_s[out] = as;
}

/// @brief Second contraction of a factorised parent pair, accumulated into the target vector.
///
/// One warp forms one target determinant `(t_1, t_2)` of this worker's rows:
/// `y_{(t_1, t_2)} += \sum_{s_2} T^F_{t_1 s_2} S_{2, t_2 s_2}
///     + T^S_{t_1 s_2} (F_{2, t_2 s_2} + \lambda S_{2, t_2 s_2})`.
/// A warp gathers adjacent entries so the GPU can combine their loads. Each target
/// appears once per pair, so no two warps write the same element.
///
/// @param first_f First contraction `T^F`, row-major `n_t1 x n_s2`.
/// @param first_s First contraction `T^S`, row-major `n_t1 x n_s2`.
/// @param f2 Second-spin Fock factors of this batch, row-major with `n_s2` columns.
/// @param s2 Second-spin overlap factors in the same local order as `f2`.
/// @param n_s2 Number of source second-spin strings.
/// @param targets Position of each target in `y`.
/// @param t1 First-spin string of each target.
/// @param t2 Second-spin string of each target.
/// @param row_start First second-spin string in the factor batch.
/// @param ntarget Number of targets.
/// @param worker Index of this worker.
/// @param nworker Number of workers.
/// @param lambda Overlap shift `\lambda`.
/// @param y Target determinant vector to accumulate into.
extern "C" __global__ void apply_one_body_factorised_second(
    const R *first_f,
    const R *first_s,
    const T *f2,
    const T *s2,
    unsigned long long n_s2,
    const unsigned long long *targets,
    const unsigned long long *t1,
    const unsigned long long *t2,
    unsigned long long row_start,
    unsigned long long ntarget,
    unsigned long long worker,
    unsigned long long nworker,
    R lambda,
    R *y
) {
    // One warp per target, skipping targets outside this worker's rows.
    unsigned long long warp = (blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x) / WARP;
    unsigned int lane = threadIdx.x % WARP;
    if (warp >= ntarget || (nworker > 1 && t1[warp] % nworker != worker)) {
        return;
    }

    // First-spin products retain their global row indices across all batches.
    const R *first_frow = first_f + t1[warp] * n_s2;
    const R *first_srow = first_s + t1[warp] * n_s2;

    // The second-spin batch starts at `row_start` in the full factor tables.
    const T *f2row = f2 + (t2[warp] - row_start) * n_s2;
    const T *s2row = s2 + (t2[warp] - row_start) * n_s2;

    // Each lane sums a strided share of the second-spin strings.
    R value = 0.0;
    for (unsigned long long j = lane; j < n_s2; j += WARP) {
        value += first_frow[j] * s2row[j] + first_srow[j] * (f2row[j] + lambda * s2row[j]);
    }

    // Reduce the lanes' partial sums into lane zero.
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        value += shuffle_down(value, offset);
    }

    // Lane zero adds the target's element; each target appears once per pair.
    if (lane == 0) {
        y[targets[warp]] += value;
    }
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

/// One string in the host's canonical order. Each orbital pair is (hole, particle).
struct FactorString {
    /// First (hole, particle) pair in the shared orbital array.
    unsigned long long offset;
    /// Number of substitutions relative to the parent.
    unsigned long long rank;
    /// Fermionic phase of the canonical excitation order.
    double phase;
};

/// One spin string with its orbital offset resolved for the current row.
struct FactorStringView {
    /// First (hole, particle) pair of this string.
    const uchar2 *orbitals;
    /// Number of substitutions relative to the parent.
    int rank;
    /// Fermionic phase of the canonical excitation order.
    double phase;
};

/// @brief Resolve a canonical spin string in the shared orbital array.
/// @param state Offset, rank and excitation phase of the string.
/// @param orbitals Contiguous orbital pairs for this parent and spin.
/// @return The string with its first orbital pair accessible directly.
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

    /// @brief Map a substitution to a contraction row or column as in the CPU packet.
    /// @param i Bra-first substitution index.
    /// @return Orbital label in the contraction basis.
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

/// @brief Evaluate the overlap and Fock factors for one entry of a spin factor row.
/// @param pair Location of the ordered pair in the near-zero expansion.
/// @param combinations Branch metadata and contraction offsets.
/// @param slab Resident Wick matrices.
/// @param bra Bra substitutions in canonical order.
/// @param ket Ket substitutions in canonical order.
/// @param s Spin sector, zero for alpha and one for beta.
/// @param w Per-thread workspace for runtime ranks.
/// @param overlap Resulting overlap including both excitation phases.
/// @param fock Generalised Fock element with the same phases.
__device__ void cached_spin_factor(
    const DeviceWicksPair &pair,
    const DeviceWicksCombination *combinations,
    const T *slab,
    const FactorStringView &bra,
    const FactorStringView &ket,
    int s,
    const WickScratch &w,
    T *overlap,
    T *fock
) {
    // All near-zero branches share the same occupied and virtual dimensions.
    const auto &first = combinations[pair.start].spin[s];
    int nocc = (int)first.nocc;
    int nvirt = (int)first.nmo - nocc;

    // Both backends list the bra substitutions before the ket substitutions.
    FactorLabels<true> rows{bra.orbitals, ket.orbitals, bra.rank, nocc, nvirt};
    FactorLabels<false> cols{bra.orbitals, ket.orbitals, bra.rank, nocc, nvirt};
    int l = bra.rank + ket.rank;

    // Supply the excitation phases once. The evaluator includes the reduced
    // overlap of each near-zero branch in both factors.
    double phase = bra.phase * ket.phase;

    // Fixed ranks use local labels. Runtime ranks access the same labels lazily.
    if (bra.rank <= MAXEXCIT && ket.rank <= MAXEXCIT) {
        int fixed_rows[MAXL], fixed_cols[MAXL];
        for (int i = 0; i < l; ++i) {
            fixed_rows[i] = rows[i];
            fixed_cols[i] = cols[i];
        }

        xw_spin_factor_prepared<true>(pair, combinations, slab, s, l, fixed_rows, fixed_cols, w,
                                      phase, overlap, fock);
    } else {
        xw_spin_factor_prepared<false>(pair, combinations, slab, s, l, rows, cols, w, phase,
                                       overlap, fock);
    }
}

/// @brief Same-spin overlap and generalised-Fock factor table of one transient parent pair, the
/// counterpart of `build_spin_one_body_factor_row` applied to every target spin string:
/// `S_{ts}` and `F_{ts}` between target string `t` and source string `s`, summed over the
/// near-zero branches and carrying both excitation phases, row-major `ntarget x nsource`. The Wick
/// intermediates are oriented by the ordered reference pair `(x, w)`, whose bra is the target when
/// `target_left` holds. For the reverse orientation, conjugate both Hermitian factors.
/// Threads take table entries in a fixed stride of the grid, each with its own scratch slice, and
/// fill only the rows `t` with `t mod nworker = worker`.
///
/// @param pairs Location of each ordered reference pair's combinations.
/// @param combinations Wick intermediates of every combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param pair Ordered reference pair `x * nref + w` of the factors.
/// @param target_left Whether the target strings are the bra of the reference pair.
/// @param s `0` for alpha, `1` for beta.
/// @param targets All target spin strings in canonical parent order.
/// @param target_orbitals Cached orbital labels of the target strings.
/// @param row_start First global target row in this batch.
/// @param ntarget Number of target spin strings in this batch.
/// @param sources Source spin strings.
/// @param source_orbitals Cached orbital labels of the source strings.
/// @param nsource Number of source spin strings.
/// @param worker Index of this worker.
/// @param nworker Number of workers, `1` for every row.
/// @param scratch Interleaved workspace of `6 L^2` scalars per thread for runtime ranks.
/// @param lmax Maximum contraction order `L` of this spin, zero for fixed ranks.
/// @param overlap Batch of overlap factors in row-major order `[t - row_start, s]`.
/// @param fock Generalised-Fock factors in the same order as `overlap`.
extern "C" __global__ void build_spin_one_body_factor_rows(
    const DeviceWicksPair *pairs,
    const DeviceWicksCombination *combinations,
    const T *slab,
    unsigned long long pair,
    int target_left,
    int s,
    const FactorString *targets,
    const uchar2 *target_orbitals,
    unsigned long long row_start,
    unsigned long long ntarget,
    const FactorString *sources,
    const uchar2 *source_orbitals,
    unsigned long long nsource,
    unsigned long long worker,
    unsigned long long nworker,
    T *scratch,
    unsigned long long lmax,
    T *overlap,
    T *fock
) {
    unsigned long long thread = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    unsigned long long nthread = (unsigned long long)gridDim.x * blockDim.x;

    // Every entry assigned to this thread reuses its single-spin workspace.
    WickScratch w = wick_scratch(scratch, thread, nthread, (int)lmax, s);

    // The buffer index k is local to the batch. Worker ownership and string
    // descriptors use the global target row, including the batch offset.
    for (unsigned long long k = thread; k < ntarget * nsource; k += nthread) {
        unsigned long long row = row_start + k / nsource;
        if (nworker > 1 && row % nworker != worker) {
            continue;
        }

        // Resolve the orbital lists once for both overlap and Fock evaluation.
        unsigned long long column = k % nsource;
        FactorStringView target = factor_string(targets[row], target_orbitals);
        FactorStringView source = factor_string(sources[column], source_orbitals);

        // `S_{ts}` and `F_{ts}` with the bra of the ordered reference pair first.
        const auto &bra = target_left ? target : source;
        const auto &ket = target_left ? source : target;
        cached_spin_factor(pairs[pair], combinations, slab, bra, ket, s, w, &overlap[k], &fock[k]);

        // Restore the target-source order for both Hermitian factors, as in `SpinFactorLanes::write`.
        if (!target_left) {
            overlap[k] = conjugate(overlap[k]);
            fock[k] = conjugate(fock[k]);
        }
    }
}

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
