// noci/factorise/gpu/contracted.cu
// CUDA kernels of `DeviceContractedPair` in `gpu/contracted.rs`, the GPU counterpart of `ContractedPair` in
// `contracted.rs`. `build/build.rs` compiles this file to a fatbin, and every kernel has C linkage
// so the host looks it up by name. Parameters carry the names of the `contracted.rs` values passed to
// them.
//
// The matrix products of `ContractionPoint::apply` run in cuBLAS; these kernels carry its
// elementwise stages and the moves between determinant vectors and string amplitudes. Amplitudes
// follow `StringAmplitudes`: `c0[n]`, `c1[i, n, a]` row-major `o x nb x v`, and the doubles of a
// single vector stored by hole pair, `c2[p, a, b]` row-major `npair x v x v`, so each pair's
// virtual tile is contiguous. A string slot is `(rank, i, j, a, b, phase)` as `StringSlot` holds
// it, with hole positions `i < j` among the occupied orbitals and particle positions `a < b`
// among the virtual ones. Every sum runs in a fixed order.
//
// The pipeline runs in the chemistry scalar `T` and is linear in the source vector, so a complex
// Krylov vector over real chemistry passes through it as its real and imaginary planes in turn:
// `gather_string_amplitudes` reads one plane, and `apply_contracted_targets` adds that plane's
// result in the Krylov scalar `R` with its phase, one or `i`.

#include "gpu/scalar.cuh"

using Index = unsigned long long;

/// @brief A string slot, laid out as `DeviceStringSlot` in `contracted.rs`.
struct DeviceStringSlot {
    /// Excitation rank.
    unsigned long long rank;
    /// Positions of the replaced orbitals among the occupied orbitals.
    unsigned long long holes[2];
    /// Positions of the replacing orbitals among the virtual orbitals.
    unsigned long long particles[2];
    /// Fermionic phase relative to the reference string.
    double phase;
};

/// Linear thread index in one contraction.
__device__ inline Index item() {
    return (Index)blockIdx.x * blockDim.x + threadIdx.x;
}

/// Occupied pair `i < j` in the packed order of `StringAmplitudes::gather`.
/// @param i Smaller orbital index.
/// @param j Larger orbital index.
/// @return Packed pair index.
__device__ inline Index hole_pair(Index i, Index j) {
    return j * (j - 1) / 2 + i;
}

/// Recover `i < j` from `p = j(j-1)/2 + i` for either orbital space.
/// @param p Packed index of the ordered orbital pair.
/// @param i Smaller orbital index.
/// @param j Larger orbital index.
__device__ inline void unpack_pair(Index p, Index &i, Index &j) {
    j = (Index)((1.0 + sqrt(1.0 + 8.0 * p)) * 0.5);
    i = p - hole_pair(0, j);
}

/// @brief Add source amplitudes into string amplitudes, the counterpart of
/// `StringAmplitudes::gather`: entry `e` adds plane `p` of `x[det_e]` times its slot's phase into
/// vector `batch_e` at its string `id_e`, antisymmetrically for doubles. Every entry reaches a
/// distinct element, so the additions never collide.
/// @param x Determinant vector.
/// @param p Plane of `x` to read.
/// @param det Vector position of each entry.
/// @param batch Vector of each entry within the batch.
/// @param id String of each entry.
/// @param nentry Number of entries.
/// @param slots String slot of each string.
/// @param nb Number of vectors in the batch.
/// @param v Number of virtual orbitals.
/// @param c0 Reference amplitudes to add into.
/// @param c1 Single amplitudes to add into.
/// @param c2 Double amplitudes to add into, or null when the batch keeps no doubles.
extern "C" __global__ void gather_string_amplitudes(
    const R *x,
    int p,
    const unsigned long long *det,
    const unsigned long long *batch,
    const unsigned long long *id,
    unsigned long long nentry,
    const DeviceStringSlot *slots,
    unsigned long long nb,
    unsigned long long v,
    T *c0,
    T *c1,
    T *c2
) {
    unsigned long long e = item();
    if (e >= nentry) {
        return;
    }

    // Value `x_{det_e} \phi` of the entry and its vector `n` in the batch.
    const DeviceStringSlot &slot = slots[id[e]];
    T value = plane(x[det[e]], p) * slot.phase;
    unsigned long long n = batch[e];

    // Holes `i < j` and particles `a < b` of the string.
    unsigned long long i = slot.holes[0];
    unsigned long long j = slot.holes[1];
    unsigned long long a = slot.particles[0];
    unsigned long long b = slot.particles[1];

    // `c_0[n]`, `c_{ina}`, or `c_{pab} = -c_{pba}` of pair `p = j(j-1)/2 + i` by rank.
    if (slot.rank == 0) {
        c0[n] += value;
    } else if (slot.rank == 1) {
        c1[(i * nb + n) * v + a] += value;
    } else if (c2 != nullptr) {
        unsigned long long pair = hole_pair(i, j);
        c2[(pair * v + a) * v + b] += value;
        c2[(pair * v + b) * v + a] -= value;
    }
}

/// @brief Expand `C_{ij}^{ab} = -C_{ji}^{ab}` for a block of virtual pairs `a < b`.
/// @param c2 Doubles in packed occupied order `[p, a, b]`.
/// @param o Number of occupied orbitals.
/// @param v Number of virtual orbitals.
/// @param first First virtual pair in the block.
/// @param n Number of virtual pairs in the block.
/// @param c Expanded amplitudes `[i, u, j]`, where `first + u` labels `(a,b)`.
extern "C" __global__ void expand_occupied_doubles(
    const T *c2, Index o, Index v, Index first, Index n, T *c
) {
    const Index k = item();
    if (k >= o * n * o) return;
    const Index i = k / (n * o), u = (k / o) % n, j = k % o;
    if (i == j) {
        c[k] = T(0.0);
        return;
    }
    Index a, b;
    unpack_pair(first + u, a, b);
    const Index p = i < j ? hole_pair(i, j) : hole_pair(j, i);
    const T value = c2[(p * v + a) * v + b];
    c[k] = i < j ? value : -value;
}

/// @brief Pack `(C')_{ij}^{ab}` and the occupied terms of `\bar\sigma_{ij}^{ab}`.
/// @param prime Transformed doubles `G^T C^{ab} G`.
/// @param work First occupied term `W^{ab} = \bar f_{oo}^T (C')^{ab}`.
/// @param e0 Occupied trace `\bar e_0`.
/// @param o Number of occupied orbitals.
/// @param v Number of virtual orbitals.
/// @param first First virtual pair in the block.
/// @param n Number of virtual pairs in the block.
/// @param c2_prime Transformed doubles in packed occupied order.
/// @param m2 Occupied Fock contribution, null for an overlap product.
extern "C" __global__ void pack_occupied_doubles(
    const T *prime, const T *work, T e0, Index o, Index v, Index first, Index n,
    T *c2_prime, T *m2
) {
    const Index k = item(), pairs = hole_pair(0, o);
    if (k >= pairs * n) return;
    const Index p = k / n, u = k % n;
    Index i, j, a, b;
    unpack_pair(p, i, j);
    unpack_pair(first + u, a, b);
    const Index ij = (i * n + u) * o + j;
    const Index ji = (j * n + u) * o + i;
    const Index offset = p * v * v;
    const T value = prime[ij];
    c2_prime[offset + a * v + b] = value;
    c2_prime[offset + b * v + a] = -value;
    if (m2) {
        const T occupied = e0 * value - work[ij] + work[ji];
        m2[offset + a * v + b] = occupied;
        m2[offset + b * v + a] = -occupied;
    }

    // Pair `(0,b)` owns diagonal `(b,b)` and `(0,1)` also owns `(0,0)`.
    if (a == 0) {
        c2_prime[offset + b * v + b] = T(0.0);
        if (m2) m2[offset + b * v + b] = T(0.0);
        if (b == 1) {
            c2_prime[offset] = T(0.0);
            if (m2) m2[offset] = T(0.0);
        }
    }
}

/// @brief Traced contraction `out[n] = factor add[n] + \sum_{kb} x[k, n, b] m[k, b]`, the
/// counterpart of `traced` in `ContractionPoint::apply`, one thread per vector.
/// @param x Batch `o x nb x v`.
/// @param m Matrix `o x v`.
/// @param add Values added to the trace, or null.
/// @param factor Factor of the added values.
/// @param o Number of occupied orbitals.
/// @param nb Number of vectors.
/// @param v Number of virtual orbitals.
/// @param out Traces to write.
extern "C" __global__ void traced(
    const T *x,
    const T *m,
    const T *add,
    T factor,
    unsigned long long o,
    unsigned long long nb,
    unsigned long long v,
    T *out
) {
    unsigned long long n = item();
    if (n >= nb) {
        return;
    }

    // `factor add[n] + \sum_{kb} x[k, n, b] m[k, b]` in fixed order.
    T sum = add != nullptr ? factor * add[n] : 0.0;

    for (unsigned long long k = 0; k < o; ++k) {
        for (unsigned long long b = 0; b < v; ++b) {
            sum = multiply_add(x[(k * nb + n) * v + b], m[k * v + b], sum);
        }
    }

    out[n] = sum;
}

/// @brief Fold the single-vector doubles contraction `z = zy[:, :o]^T` into the singles and the
/// reference of vector zero: `r_0[0] += \frac12 \sum_{kb} z_{kb} \alpha_{kb}` and
/// `t_{k0b} += z_{kb}`, as `ContractionPoint::apply` does. One block shares the trace.
/// @param zy Doubles contraction `v x width`.
/// @param width Columns of `zy`.
/// @param alpha Matrix `\alpha`, `o x v`.
/// @param o Number of occupied orbitals.
/// @param nb Number of vectors.
/// @param v Number of virtual orbitals.
/// @param r0 Reference amplitudes to update.
/// @param t1 Singles `o x nb x v` to update.
extern "C" __global__ void fold_doubles(
    const T *zy,
    unsigned long long width,
    const T *alpha,
    unsigned long long o,
    unsigned long long nb,
    unsigned long long v,
    T *r0,
    T *t1
) {
    // Each thread updates distinct singles and accumulates its share of the trace.
    __shared__ alignas(T) unsigned char storage[THREADS / WARP * sizeof(T)];
    T sum = 0.0;
    for (Index i = threadIdx.x; i < o * v; i += THREADS) {
        Index k = i / v;
        Index b = i % v;
        T z = zy[b * width + k];
        sum = multiply_add(z, alpha[i], sum);
        t1[k * nb * v + b] += z;
    }

    // All threads participate in the reduction. Only one updates the reference.
    T total = block_sum(sum, reinterpret_cast<T *>(storage));
    if (threadIdx.x == 0) {
        r0[0] += 0.5 * total;
    }
}

/// @brief One-body sigma of the orthogonal rules on the lowered amplitudes, the counterpart of
/// `sigma` in `ContractionPoint::apply`, with the products already formed by cuBLAS:
/// `s_0[n] = \bar e_0 r_0[n] + traced(r_1, \bar f_{ov})` comes in through `s0`, and here
/// `s_{ina} = \bar f_{ai} r_0[n] + \bar e_0 r_{ina} + vv_{ina} - oo_{ina} + [n = 0] y_{ia}`, one thread per
/// element.
/// @param r0 Reference amplitudes.
/// @param r1 Singles `o x nb x v`.
/// @param fvo Block `\bar f_{vo}`, `v x o`.
/// @param e0 Trace of `\bar f_{oo}`.
/// @param vv Product `r_1 \bar f_{vv}^T`, `o x nb x v`.
/// @param oo Product `\bar f_{oo}^T r_1`, `o x nb x v`.
/// @param y Doubles contribution to vector zero, `o x v`, or null.
/// @param o Number of occupied orbitals.
/// @param nb Number of vectors.
/// @param v Number of virtual orbitals.
/// @param s1 Sigma singles to write.
extern "C" __global__ void bar_sigma(
    const T *r0,
    const T *r1,
    const T *fvo,
    T e0,
    const T *vv,
    const T *oo,
    const T *y,
    unsigned long long o,
    unsigned long long nb,
    unsigned long long v,
    T *s1
) {
    unsigned long long k = item();
    if (k >= o * nb * v) {
        return;
    }

    // Element `k = (i, n, a)` of the singles.
    unsigned long long i = k / (nb * v);
    unsigned long long n = (k / v) % nb;
    unsigned long long a = k % v;

    // `s_{ina} = \bar f_{ai} r_0[n] + \bar e_0 r_{ina} + vv_{ina} - oo_{ina} + [n = 0] y_{ia}`.
    T value = fvo[a * o + i] * r0[n] + e0 * r1[k] + vv[k] - oo[k];

    if (y != nullptr && n == 0) {
        value += y[i * v + a];
    }
    s1[k] = value;
}

/// @brief Raise lowered amplitudes into an output through `\beta`, weighted by a point's scale, the
/// counterpart of `raise` in `ContractionPoint::apply`: `w_0[n] += s x_0[n]` and
/// `w_{ina} += s (x_{ina} + \beta_{ai} x_0[n])`, one thread per element of the singles and the
/// first `nb` threads also for the references.
/// @param x0 Lowered reference amplitudes.
/// @param x1 Lowered singles `o x nb x v`.
/// @param beta Matrix `\beta`, `v x o`.
/// @param scale Lagrange weight of the point times `{}^{xw}S`.
/// @param o Number of occupied orbitals.
/// @param nb Number of vectors.
/// @param v Number of virtual orbitals.
/// @param w0 Output references to add into.
/// @param w1 Output singles to add into.
extern "C" __global__ void raise_amplitudes(
    const T *x0,
    const T *x1,
    const T *beta,
    T scale,
    unsigned long long o,
    unsigned long long nb,
    unsigned long long v,
    T *w0,
    T *w1
) {
    unsigned long long k = item();

    // `w_0[n] += s x_0[n]` on the first `nb` threads.
    if (k < nb) {
        w0[k] += scale * x0[k];
    }

    if (k >= o * nb * v) {
        return;
    }

    // `w_{ina} += s (x_{ina} + \beta_{ai} x_0[n])` at element `k = (i, n, a)`.
    unsigned long long i = k / (nb * v);
    unsigned long long n = (k / v) % nb;
    unsigned long long a = k % v;

    w1[k] += scale * (x1[k] + beta[a * o + i] * x0[n]);
}

/// @brief Pass B of `ContractionPoint::apply` at the target strings: the raised doubles of each
/// target `(k, a, b)` of hole pair `p = (i, j)`. Here `r` denotes `\bar C` and `s`
/// denotes `\bar\sigma` before restoring the bra.
/// `w^S = r_{ab} + P(ij)P(ab) r_{ia} \beta_{bj}
///       + r_0 (\beta_{ai}\beta_{bj} - \beta_{aj}\beta_{bi})`
/// and, for `F c`,
/// `w^F = qm_{ab} + vv_{ab} - vv_{ba} + P(ij)P(ab) r_{ia} \bar f_{bj} + P(ij)P(ab) s_{ia} \beta_{bj}
///       + s_0 (\beta_{ai}\beta_{bj} - \beta_{aj}\beta_{bi})`, added into `d2` weighted by the
/// point's scale. Tiles of the pairs are `v x v` at stride `v^2`. One thread per target; each
/// target string appears once, so the additions never collide.
/// @param targets Target strings of every pair, as `(k, a, b)` triples.
/// @param pair Hole pair of each target.
/// @param ntarget Number of targets.
/// @param holes Hole positions `(i, j)` of each pair.
/// @param r Tiles `Q (C')_p Q^T`, or null when the source has no doubles.
/// @param qm Tiles `Q m_p Q^T`, or null.
/// @param vv Tiles `r_p \bar f_{vv}^T`, or null.
/// @param r0 Lowered reference amplitude of vector zero.
/// @param r1 Lowered singles of vector zero, `o x v` within the batch at stride `nb v`.
/// @param s0 Sigma reference of vector zero, or null without `F c`.
/// @param s1 Sigma singles of vector zero, or null without `F c`.
/// @param beta Matrix `\beta`, `v x o`.
/// @param fvo Block `\bar f_{vo}`, `v x o`, or null without `F c`.
/// @param o Number of occupied orbitals.
/// @param v Number of virtual orbitals.
/// @param nb Number of vectors of `r1` and `s1`.
/// @param scale Lagrange weight of the point times `{}^{xw}S`.
/// @param ds Overlap doubles to add into, by target string.
/// @param df Fock doubles to add into, by target string, or null without `F c`.
extern "C" __global__ void raise_doubles(
    const unsigned long long *targets,
    const unsigned long long *pair,
    unsigned long long ntarget,
    const unsigned long long *holes,
    const T *r,
    const T *qm,
    const T *vv,
    const T *r0,
    const T *r1,
    const T *s0,
    const T *s1,
    const T *beta,
    const T *fvo,
    unsigned long long o,
    unsigned long long v,
    unsigned long long nb,
    T scale,
    T *ds,
    T *df
) {
    unsigned long long t = item();
    if (t >= ntarget) {
        return;
    }

    // Hole pair `p = (i, j)` of the target.
    unsigned long long p = pair[t];
    int i = (int)holes[2 * p];
    int j = (int)holes[2 * p + 1];

    // Target string `k` and its particles `(a, b)`.
    unsigned long long k = targets[3 * t];
    int a = (int)targets[3 * t + 1];
    int b = (int)targets[3 * t + 2];

    // Orbital counts as signed strides.
    int io = (int)o;
    int iv = (int)v;

    // `P(ij)P(ab) x_{ia} y_{bj}` for singles `x` of vector zero, rows at stride `nb v`, and a
    // `v x o` matrix `y`.
    auto single = [&](const T *x, int row, int col) { return x[(row * nb) * v + col]; };
    auto outer = [&](const T *x, const T *y) {
        return single(x, i, a) * y[b * io + j] - single(x, j, a) * y[b * io + i]
            - single(x, i, b) * y[a * io + j] + single(x, j, b) * y[a * io + i];
    };

    // `\beta_{ai}\beta_{bj} - \beta_{aj}\beta_{bi}`, shared by `w^S` and `w^F`.
    T pairing = beta[a * io + i] * beta[b * io + j] - beta[a * io + j] * beta[b * io + i];

    // `w^S = r_{ab} + P(ij)P(ab) r_{ia} \beta_{bj} + r_0 pairing`, from tile `r_p` when present.
    const T *rp = r != nullptr ? r + p * v * v : nullptr;
    T ws = (rp != nullptr ? rp[a * iv + b] : 0.0) + outer(r1, beta) + r0[0] * pairing;
    ds[k] += scale * ws;

    // `w^F` for `F c`, from tiles `qm_p` and `vv_p` when present.
    if (df != nullptr) {
        const T *qp = qm != nullptr ? qm + p * v * v : nullptr;
        const T *vp = vv != nullptr ? vv + p * v * v : nullptr;

        T wf = (qp != nullptr ? qp[a * iv + b] : 0.0)
            + (vp != nullptr ? vp[a * iv + b] - vp[b * iv + a] : 0.0) + outer(r1, fvo)
            + outer(s1, beta) + s0[0] * pairing;
        df[k] += scale * wf;
    }
}

/// @brief Lower `(C')_{ij}^{ab}` with `\alpha` and, for `F C`, `\bar f_{ov} Q`, the
/// counterpart of `contracted` in `ContractionPoint::apply`:
/// `zy_{aw} = \sum_{pb} (C')_{pab} e_{pbw}`, where row `(p, b)` of `e` holds `E_p x_b`. One thread per
/// element.
/// @param t2 Transformed doubles `(C')_{ij}^{ab}` in packed order `npair x v x v`.
/// @param alpha Occupied-virtual matrix `\alpha`.
/// @param f_ov_q Occupied-virtual matrix `\bar f_{ov} Q`.
/// @param o Number of occupied orbitals.
/// @param v Number of virtual orbitals.
/// @param zy Contraction to write, `v x 2o`.
extern "C" __global__ void contracted(
    const T *t2, const T *alpha, const T *f_ov_q, Index o, Index v, T *zy
) {
    Index k = item();
    if (k >= v * 2 * o) {
        return;
    }

    // Column `i` of `E_p x` receives terms only from pairs containing `i`.
    // Visit the other occupied orbital in increasing order to preserve packed-pair order.
    Index a = k / (2 * o);
    Index i = k % o;
    const T *x = k % (2 * o) < o ? alpha : f_ov_q;
    T sum = 0.0;
    for (Index j = 0; j < o; ++j) {
        if (i == j) {
            continue;
        }
        Index p = i < j ? hole_pair(i, j) : hole_pair(j, i);
        for (Index b = 0; b < v; ++b) {
            T value = x[j * v + b];
            sum = multiply_add(t2[(p * v + a) * v + b], i < j ? value : -value, sum);
        }
    }

    zy[k] = sum;
}

/// @brief Weighted sum of a batch into a single vector, `x_{i0a} = \sum_c c_{ica} w_c`, the singles
/// of `weighted` in `ContractedPair::apply_pair`. One thread per element.
/// @param c Batch of singles `o x ncol x v`.
/// @param w Weight of each vector.
/// @param o Number of occupied orbitals.
/// @param ncol Number of vectors in the batch.
/// @param v Number of virtual orbitals.
/// @param x Singles of one vector to write, `o x v`.
extern "C" __global__ void weighted(
    const T *c,
    const T *w,
    unsigned long long o,
    unsigned long long ncol,
    unsigned long long v,
    T *x
) {
    unsigned long long k = item();
    if (k >= o * v) {
        return;
    }

    // `x_{i0a} = \sum_c c_{ica} w_c` at element `k = (i, a)`.
    unsigned long long i = k / v;
    unsigned long long a = k % v;
    T sum = 0.0;

    for (unsigned long long n = 0; n < ncol; ++n) {
        sum = multiply_add(c[(i * ncol + n) * v + a], w[n], sum);
    }

    x[k] = sum;
}

/// @brief Place one value per column at the column's beta single, `x_{i0a} = pick_c \phi_c`, the
/// singles of `reference_row` in `ContractedPair::apply_pair`. Columns name distinct beta
/// singles, so the writes never collide. One thread per column.
/// @param pick Value of each column.
/// @param id Beta string of each column.
/// @param ncol Number of columns.
/// @param slots String slot of each beta string.
/// @param v Number of virtual orbitals.
/// @param x Singles of one vector to write into, `o x v`, zeroed beforehand.
extern "C" __global__ void scatter_reference_row(
    const T *pick,
    const unsigned long long *id,
    unsigned long long ncol,
    const DeviceStringSlot *slots,
    unsigned long long v,
    T *x
) {
    unsigned long long c = item();
    if (c >= ncol) {
        return;
    }

    // `x_{i0a} = pick_c \phi_c` at the column's single `(i, a)`.
    const DeviceStringSlot &slot = slots[id[c]];
    x[slot.holes[0] * v + slot.particles[0]] = pick[c] * slot.phase;
}

/// @brief Read string amplitudes of vector `n` at every string, the counterpart of
/// `StringAmplitudes::read`: `c_0`, `c_{ia}` or the applied double `d_2` of the string, times its
/// phase, written into field `field` of a record of `stride` entries per string. One thread per
/// string.
/// @param slots String slot of each string.
/// @param nstring Number of strings.
/// @param c0 Reference amplitudes.
/// @param c1 Singles `o x nb x v`.
/// @param d2 Applied doubles by string, or null.
/// @param n Vector to read.
/// @param nb Number of vectors.
/// @param v Number of virtual orbitals.
/// @param stride Entries per record.
/// @param field Field of the record to write.
/// @param records Records to write into.
extern "C" __global__ void read_string_amplitudes(
    const DeviceStringSlot *slots,
    unsigned long long nstring,
    const T *c0,
    const T *c1,
    const T *d2,
    unsigned long long n,
    unsigned long long nb,
    unsigned long long v,
    unsigned long long stride,
    unsigned long long field,
    T *records
) {
    unsigned long long k = item();
    if (k >= nstring) {
        return;
    }

    // `c_0[n]`, `c_{ina}` or `d_2` of the string by rank, times its phase.
    const DeviceStringSlot &slot = slots[k];
    T value;

    if (slot.rank == 0) {
        value = c0[n];
    } else if (slot.rank == 1) {
        value = c1[(slot.holes[0] * nb + n) * v + slot.particles[0]];
    } else {
        value = d2 != nullptr ? d2[k] : 0.0;
    }

    records[k * stride + field] = value * slot.phase;
}

/// @brief The single rows of a batch, `m_{cr} = c_{i_r c a_r} \phi_r` for every vector `c` and
/// every target single `r`, the matrices of `singles` in `ContractedPair::apply_pair`. One thread
/// per element.
/// @param c Batch of singles `o x ncol x v`.
/// @param ids Target string of each single row.
/// @param nsingle Number of target singles.
/// @param slots String slot of each target string.
/// @param ncol Number of vectors in the batch.
/// @param v Number of virtual orbitals.
/// @param m Matrix to write, `ncol x nsingle`.
extern "C" __global__ void read_single_rows(
    const T *c,
    const unsigned long long *ids,
    unsigned long long nsingle,
    const DeviceStringSlot *slots,
    unsigned long long ncol,
    unsigned long long v,
    T *m
) {
    unsigned long long k = item();
    if (k >= ncol * nsingle) {
        return;
    }

    // `m_{nr} = c_{i_r n a_r} \phi_r` at element `k = (n, r)`.
    unsigned long long n = k / nsingle;
    unsigned long long r = k % nsingle;
    const DeviceStringSlot &slot = slots[ids[r]];

    m[k] = c[(slot.holes[0] * ncol + n) * v + slot.particles[0]] * slot.phase;
}

/// @brief Every class of `ContractedPair::apply_pair` at its target determinants,
/// `y_{det} += \phi (F + \lambda S)` for the plane of phase `\phi` the records came from, with
/// `F = F^\alpha_1 S^\beta_0 + S^\alpha_1 F^\beta_0 + F^\alpha_0 S^\beta_2 + S^\alpha_0 F^\beta_2`
/// and `S = S^\alpha_1 S^\beta_0 + S^\alpha_0 S^\beta_2` for classes 1 and 2, plus class 3 by the
/// target's class: the weighted alpha applies at a beta reference, the reference rows at an alpha
/// reference, and the single-single products otherwise. Alpha records are
/// `[F_1, S_1, F_0, S_0, F_{ws}, S_{ws}, S_{wf}]` and beta records
/// `[F_0, S_0, F_2, S_2, S_{uf}, F_{us}, S_{us}]`. Each target appears once per pair, so the
/// additions never collide. One thread per target.
/// @param targets `(det, a, b)` of each target determinant.
/// @param ntarget Number of targets.
/// @param alpha Alpha records, seven entries per alpha string.
/// @param beta Beta records, seven entries per beta string.
/// @param aslots Slot of each target alpha string.
/// @param bslots Slot of each target beta string.
/// @param arows Single row of each target alpha string, or `~0` when it is not a single.
/// @param brows Single row of each target beta string, or `~0` when it is not a single.
/// @param yf Single-single Fock products, `nsa x nsb`.
/// @param ys Single-single overlap products, `nsa x nsb`.
/// @param nsb Number of target beta singles.
/// @param lambda Overlap shift `\lambda`.
/// @param phase Phase `\phi` of the plane, one or `i`.
/// @param y Determinant vector to add into.
extern "C" __global__ void apply_contracted_targets(
    const unsigned long long *targets,
    unsigned long long ntarget,
    const T *alpha,
    const T *beta,
    const DeviceStringSlot *aslots,
    const DeviceStringSlot *bslots,
    const unsigned long long *arows,
    const unsigned long long *brows,
    const T *yf,
    const T *ys,
    unsigned long long nsb,
    R lambda,
    R phase,
    R *y
) {
    unsigned long long t = item();
    if (t >= ntarget) {
        return;
    }

    // Target determinant and the records of its alpha string `i` and beta string `j`.
    unsigned long long det = targets[3 * t];
    unsigned long long i = targets[3 * t + 1];
    unsigned long long j = targets[3 * t + 2];
    const T *ar = alpha + 7 * i;
    const T *br = beta + 7 * j;

    // The seven entries of each spin follow `ContractedPair::apply_pair`.
    T fa1 = ar[0], sa1 = ar[1], fa0 = ar[2], sa0 = ar[3];
    T fws = ar[4], sws = ar[5], swf = ar[6];
    T fb0 = br[0], sb0 = br[1], fb2 = br[2], sb2 = br[3];
    T suf = br[4], fus = br[5], sus = br[6];

    // Classes 1 and 2, `F = F^\alpha_1 S^\beta_0 + S^\alpha_1 F^\beta_0 + F^\alpha_0 S^\beta_2
    // + S^\alpha_0 F^\beta_2` and `S = S^\alpha_1 S^\beta_0 + S^\alpha_0 S^\beta_2`.
    T f = fa1 * sb0 + sa1 * fb0 + fa0 * sb2 + sa0 * fb2;
    T s = sa1 * sb0 + sa0 * sb2;

    // Class 3 by target class: weighted alpha applies at a beta reference, reference rows at an
    // alpha reference, and the single-single products otherwise.
    unsigned long long ra = aslots[i].rank;
    unsigned long long rb = bslots[j].rank;

    if (rb == 0) {
        f += fws + swf;
        s += sws;
    } else if (ra == 0) {
        f += suf + fus;
        s += sus;
    } else if (ra == 1 && rb == 1) {
        unsigned long long at = arows[i] * nsb + brows[j];
        f += yf[at];
        s += ys[at];
    }

    // `y_{det} += \phi (F + \lambda S)`.
    y[det] += phase * (f + lambda * s);
}
