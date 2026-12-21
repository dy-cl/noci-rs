// noci/factorise/onebody/device.cu
// Kernels of DeviceOneBodyFactorisation. Each grouped cross-frame product uses
// two cuBLAS multiplications in the chemistry scalar T. For real chemistry and
// complex Krylov vectors, adjacent rows carry the real and imaginary parts.
// Each rank owns a contiguous range of first-spin target rows. Stored tables
// and those regenerated from Wick intermediates use the same [S, F] layout.

#include "elements/nonorthogonalwicks/eval/device.cuh"
#include "elements/orthogonal/eval/device.cuh"
#include "elements/pairs/device.cuh"

using Index = unsigned long long;

/// One parent-local pair of spin strings and its original vector index.
struct DeviceFactorEntry {
    Index spin[2], det;
};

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
    for (int p = 0; p < PLANES; ++p) {
        c[(PLANES * e.spin[1 - first] + p) * ns + e.spin[first]] = plane(value, p);
    }
}

/// @brief Transpose `(\Theta, \Theta^F)` to `(\Theta^F + \lambda\Theta, \Theta)`.
/// @param theta First product with interleaved overlap and Fock rows of the factors.
/// @param nt Number of owned first-spin target strings.
/// @param ns Number of second-spin source strings.
/// @param lambda Coefficient of the overlap in `F + \lambda S`.
/// @param out Input for the second product, with second-spin strings contiguous.
extern "C" __global__ void transform_intermediate_device(
    const T *theta, Index nt, Index ns, R lambda, T *out
) {
    // Transpose padded tiles so adjacent threads both read and write contiguous values.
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
            const T *x = theta + (row + k) * PLANES * 2 * nt + 2 * (col + threadIdx.x);
            s[j] = coefficient(x, 2 * nt);
            f[j] = coefficient(x + 1, 2 * nt) + lambda * s[j];
        }
    }
    __syncthreads();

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
/// @param start First owned target row.
/// @param nt Number of owned rows.
/// @param width Number of second-spin target strings.
/// @param product Dense product over both target strings.
/// @param y Result in the original determinant order.
extern "C" __global__ void unpack_coefficients_device(
    const DeviceFactorEntry *entries, Index n, Index first, Index start, Index nt,
    Index width, const T *product, R *y
) {
    const Index k = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const auto &e = entries[k];
    const Index t = e.spin[first];
    if (t >= start && t < start + nt) {
        const Index j = (t - start) * PLANES * width + e.spin[1 - first];
        y[e.det] += coefficient(product + j, width);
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

    // Single-excitation couplings, `F_{ts} x_s`.
    R value = 0.0;
    for (unsigned long long j = single_offsets[k]; j < single_offsets[k + 1]; ++j) {
        value += single_f[j] * x[single_source[j]];
    }

    // Identical occupations, `(F_{ts} + \lambda S_{ts}) x_s`.
    for (unsigned long long j = same_offsets[k]; j < same_offsets[k + 1]; ++j) {
        value += (same_f[j] + lambda * same_s[j]) * x[same_source[j]];
    }

    // Each target appears once per pair, so the addition is race-free.
    y[targets[k]] += value;
}

/// One spin uses four Wick matrices and two LU work matrices at runtime ranks.
/// Fixed ranks keep their matrices local.
__device__ WickScratch factor_row_scratch(
    T *scratch, unsigned long long thread, unsigned long long nthread, int lmax, int spin
) {
    WickScratch w{};
    if (lmax == 0) {
        return w;
    }
    unsigned long long area = (unsigned long long)lmax * lmax;
    Interleaved<T> base{scratch + thread, nthread};
    w.d0[spin] = base;
    w.d1[spin] = base + area;
    w.mixed[spin] = base + 2 * area;
    w.cof[spin] = base + 3 * area;
    w.work = base + 4 * area;
    return w;
}

/// One string in the host's canonical order. Each orbital pair is (hole, particle).
struct FactorString {
    unsigned long long offset;
    unsigned long long rank;
    double phase;
};

struct FactorStringView {
    const uchar2 *orbitals;
    int rank;
    double phase;
};

__device__ FactorStringView factor_string(const FactorString &state, const uchar2 *orbitals) {
    return {orbitals + state.offset, (int)state.rank, state.phase};
}

/// Wick labels in the host packet's order, bra (a - nocc, i) followed by ket (nvirt + j, b).
template <bool Row>
struct FactorLabels {
    const uchar2 *bra;
    const uchar2 *ket;
    int rx;
    int nocc;
    int nvirt;
    __device__ int operator[](int i) const {
        if (i < rx) {
            const uchar2 p = bra[i];
            return Row ? p.y - nocc : p.x;
        }
        const uchar2 p = ket[i - rx];
        return Row ? nvirt + p.x : p.y;
    }
};

__device__ void cached_spin_factor(
    const DeviceWicksPair &pair, const DeviceWicksCombination *combinations, const T *slab,
    const FactorStringView &bra, const FactorStringView &ket, int s, const WickScratch &w,
    T *overlap, T *fock
) {
    const auto &first = combinations[pair.start].spin[s];
    int nocc = (int)first.nocc;
    int nvirt = (int)first.nmo - nocc;
    FactorLabels<true> rows{bra.orbitals, ket.orbitals, bra.rank, nocc, nvirt};
    FactorLabels<false> cols{bra.orbitals, ket.orbitals, bra.rank, nocc, nvirt};
    int l = bra.rank + ket.rank;
    double phase = bra.phase * ket.phase;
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
/// near-zero branches and carrying both excitation phases, row-major `[t, S/F, s]`. The Wick
/// intermediates are oriented by the ordered reference pair `(x, w)`, whose bra is the target when
/// `target_left` holds and the source otherwise; real factors are the same either way round.
/// Threads take table entries in a fixed stride of the grid, each with its own scratch slice, and
/// fill only the contiguous range of owned rows.
///
/// @param pairs Location of each ordered reference pair's combinations.
/// @param combinations Wick intermediates of every combination.
/// @param slab Device slab of `DeviceWicks`.
/// @param pair Ordered reference pair `x * nref + w` of the factors.
/// @param target_left Whether the target strings are the bra of the reference pair.
/// @param s `0` for alpha, `1` for beta.
/// @param targets Target spin strings.
/// @param target_orbitals Cached orbital labels of the target strings.
/// @param ntarget Number of target spin strings in this batch.
/// @param sources Source spin strings.
/// @param source_orbitals Cached orbital labels of the source strings.
/// @param nsource Number of source spin strings.
/// @param scratch Wick scratch of every thread of the grid.
/// @param row_start First global target row in this batch.
/// @param lmax Largest contraction order of the table.
/// @param factors Overlap and generalised-Fock rows of the factor table.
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
    T *scratch,
    unsigned long long lmax,
    T *factors
) {
    unsigned long long thread = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    unsigned long long nthread = (unsigned long long)gridDim.x * blockDim.x;

    WickScratch w = factor_row_scratch(scratch, thread, nthread, (int)lmax, s);

    // Grid-stride loop over table entries `k = t \cdot nsource + s` of this worker's rows.
    for (unsigned long long k = thread; k < ntarget * nsource; k += nthread) {
        unsigned long long row = row_start + k / nsource;
        unsigned long long column = k % nsource;
        FactorStringView target = factor_string(targets[row], target_orbitals);
        FactorStringView source = factor_string(sources[column], source_orbitals);

        // `S_{ts}` and `F_{ts}` with the bra of the ordered reference pair first.
        const auto &bra = target_left ? target : source;
        const auto &ket = target_left ? source : target;
        T *overlap = factors + 2 * (k - column) + column;
        cached_spin_factor(pairs[pair], combinations, slab, bra, ket, s, w, overlap, overlap + nsource);

        // Restore the target bra before applying the shift, as on the host.
        if (!target_left) {
            overlap[0] = conjugate(overlap[0]);
            overlap[nsource] = conjugate(overlap[nsource]);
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
/// @param dets Every determinant, in vector order.
/// @param ndet Number of determinants.
/// @param scratch Wick scratch of every thread of the grid.
/// @param lmax Largest contraction order of either spin.
/// @param f_diag Diagonal of `F` to write.
/// @param s_diag Diagonal of `S` to write.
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
    WickScratch w = wick_scratch(
        scratch, thread, nthread, (int)lmax);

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

        f_diag[k] = f;
        s_diag[k] = s;
    }
}
