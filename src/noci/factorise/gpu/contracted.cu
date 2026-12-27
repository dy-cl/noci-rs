// noci/factorise/gpu/contracted.cu
// The ordered products of `ContractedPair::apply_pair`. A batch shares one source.
// `blockIdx.y` selects the target, so additions to the candidate vector never race.
// The original reference pairs use the same kernels with a batch size of one.

#include "gpu/scalar.cuh"

using Index = unsigned long long;

/// String and determinant layouts mirror the records in `gpu/contracted.rs`.
struct DeviceStringSlot {
    /// Excitation rank measured from the parent.
    Index rank;
    /// First occupied substitution label.
    Index i;
    /// Second occupied substitution label for a double.
    Index j;
    /// First virtual substitution label.
    Index a;
    /// Second virtual substitution label for a double.
    Index b;
    /// Fermionic sign of the ordered substitutions.
    double phase;
    /// Row of a single excitation in the packed singles list.
    Index row;
};

struct DeviceContractionLayout {
    /// First determinant record in the shared entry array.
    Index entries;
    /// Number of determinants in this parent frame.
    Index size;
    /// First string descriptor for each spin.
    Index slots[2];
    /// Number of distinct strings of each spin.
    Index strings[2];
    /// First single-excitation string index of each spin.
    Index singles[2];
    /// Number of single-excitation rows of each spin.
    Index rows[2];
    /// Beta singles participating in mixed-spin doubles.
    Index columns;
};

struct DeviceContractedPair {
    /// String and determinant offsets of the target frame.
    DeviceContractionLayout target;
    /// First orbital interpolation point of each spin in the scalar slab.
    Index points[2];
    /// Offset of the reference overlap and Fock factors of both spins.
    Index reference;
};

/// One spin, with nb vectors of singles and optional applied doubles per target.
struct DeviceContractionSpin {
    /// Number of occupied orbitals.
    Index o;
    /// Number of virtual orbitals.
    Index v;
    /// Amplitude vectors contracted together at this point.
    Index nb;
    /// Requested target string slots in the applied vector.
    Index ns;
    /// Spin index, zero for alpha and one for beta.
    Index spin;

    __device__ Index holes() const { return o * (o - 1) / 2; }
    __device__ Index singles() const { return o * nb * v; }
    __device__ Index width() const { return nb + singles() + ns; }
    __device__ Index stride() const { return 2 * (o + v) * (o + v) + o * v + 2; }
};

/// View of one packed ContractionPoint. The last two entries are the determinant
/// with its interpolation weight and the trace of the occupied Fock block.
struct DeviceContractionPoint {
    /// Inverse occupied overlap at this node.
    const T *g;
    /// Occupied-virtual lowering coefficients.
    const T *alpha;
    /// Virtual-occupied raising coefficients.
    const T *beta;
    /// Virtual transformation.
    const T *q;
    /// Occupied-occupied Fock block.
    const T *oo;
    /// Occupied-virtual Fock block.
    const T *ov;
    /// Virtual-occupied Fock block.
    const T *vo;
    /// Virtual-virtual Fock block.
    const T *vv;
    /// Occupied-virtual block multiplied by Q.
    const T *ovq;
    /// Determinant times the interpolation weight.
    T scale;
    /// Occupied Fock trace.
    T e0;

    __device__ DeviceContractionPoint(const T *data, DeviceContractionSpin s) {
        const Index o = s.o, v = s.v;
        g = data + blockIdx.y * s.stride();
        alpha = g + o * o;
        beta = alpha + o * v;
        q = beta + v * o;
        oo = q + v * v;
        ov = oo + o * o;
        vo = ov + o * v;
        vv = vo + v * o;
        ovq = vv + v * v;
        scale = ovq[o * v];
        e0 = ovq[o * v + 1];
    }
};

/// @brief Identify the element of this target assigned to the thread.
/// @return Linear index within the target slice.
__device__ inline Index item() {
    return (Index)blockIdx.x * blockDim.x + threadIdx.x;
}

/// @brief Pair `i < j` in the packed order of `StringAmplitudes::gather`.
/// @param i Smaller orbital index.
/// @param j Larger orbital index.
/// @return Packed pair index.
__device__ inline Index hole_pair(Index i, Index j) {
    return j * (j - 1) / 2 + i;
}

/// @brief Gather all three source classes once per plane. Column labels of the mixed
/// class name the beta singles in their original order. Each entry is unique.
/// @param source Determinants and string offsets of the source parent.
/// @param entries Triples of determinant index and two spin-string slots.
/// @param slots Excitation descriptors of the spin strings.
/// @param singles Indices of single substitutions in row order.
/// @param x Input Krylov vector in determinant order.
/// @param part Real or imaginary plane used for this application.
/// @param oa Number of occupied alpha orbitals.
/// @param va Number of virtual alpha orbitals.
/// @param ob Number of occupied beta orbitals.
/// @param vb Number of virtual beta orbitals.
/// @param column Reference and alpha-only amplitudes.
/// @param row Beta-only amplitudes.
/// @param ca Mixed alpha singles grouped by beta column.
/// @param cb Signed beta singles of those columns.
extern "C" __global__ void gather_string_amplitudes(
    DeviceContractionLayout source, const Index *entries, const DeviceStringSlot *slots,
    const Index *singles, const R *x, int part, Index oa, Index va, Index ob, Index vb,
    T *column, T *row, T *ca, T *cb
) {
    const Index k = item(), nc = source.columns;
    if (k < nc) {
        const auto &b = slots[source.slots[1] + singles[source.singles[1] + k]];
        cb[(b.i * nc + k) * vb + b.a] = b.phase;
    }
    if (k >= source.size) return;
    const Index *entry = entries + 3 * (source.entries + k);
    const auto &a = slots[source.slots[0] + entry[1]];
    const auto &b = slots[source.slots[1] + entry[2]];
    const T value = plane(x[entry[0]], part);
    if (a.rank && b.rank) {
        ca[(a.i * nc + b.row) * va + a.a] = value * a.phase;
        return;
    }

    const auto &slot = b.rank ? b : a;
    T *c = b.rank ? row : column;
    const Index o = b.rank ? ob : oa, v = b.rank ? vb : va;
    const T amplitude = value * slot.phase;
    if (slot.rank == 0) {
        c[o * v] = amplitude;
    } else if (slot.rank == 1) {
        c[slot.i * v + slot.a] = amplitude;
    } else {
        T *tile = c + o * v + 1 + hole_pair(slot.i, slot.j) * v * v;
        tile[slot.a * v + slot.b] = amplitude;
        tile[slot.b * v + slot.a] = -amplitude;
    }
}

/// Gather the distinct spin points into a strided batch.
/// @param pairs Target records of this batch.
/// @param slab Reference factors and interpolation data of all targets.
/// @param s Orbital and batch dimensions of this spin.
/// @param node Interpolation node within each spin point sequence.
/// @param points Packed orbital transformations and Fock blocks of each target.
extern "C" __global__ void prepare_contraction_point(
    const DeviceContractedPair *pairs, const T *slab, DeviceContractionSpin s,
    Index node, T *points
) {
    const Index k = item(), stride = s.stride();
    const T *g = slab + pairs[blockIdx.y].points[s.spin] + node * stride;
    if (k < stride) points[blockIdx.y * stride + k] = g[k];
}

/// Recover `i < j` from `p = j(j-1)/2 + i` for either orbital space.
/// @param p Packed index of the ordered orbital pair.
/// @param i Smaller orbital index.
/// @param j Larger orbital index.
__device__ inline void unpack_pair(Index p, Index &i, Index &j) {
    j = (Index)((1.0 + sqrt(1.0 + 8.0 * p)) * 0.5);
    i = p - hole_pair(0, j);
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
/// @param points Spin points supplying the occupied trace `\bar e_0` for each target.
/// @param s Spin dimensions of the batch.
/// @param first First virtual pair in the block.
/// @param n Number of virtual pairs in the block.
/// @param c2_prime Transformed doubles in packed occupied order.
/// @param m2 Occupied Fock contribution.
extern "C" __global__ void pack_occupied_doubles(
    const T *prime, const T *work, const T *points, DeviceContractionSpin s,
    Index first, Index n,
    T *c2_prime, T *m2
) {
    const Index k = item(), pairs = s.holes(), o = s.o, v = s.v;
    if (k >= pairs * n) return;
    const Index p = k / n, u = k % n;
    Index i, j, a, b;
    unpack_pair(p, i, j);
    unpack_pair(first + u, a, b);
    prime += blockIdx.y * o * n * o;
    work += blockIdx.y * o * n * o;
    const T e0 = DeviceContractionPoint(points, s).e0;
    const Index ij = (i * n + u) * o + j;
    const Index ji = (j * n + u) * o + i;
    const Index offset = (blockIdx.y * pairs + p) * v * v;
    const T value = prime[ij];
    c2_prime[offset + a * v + b] = value;
    c2_prime[offset + b * v + a] = -value;
    const T occupied = e0 * value - work[ij] + work[ji];
    m2[offset + a * v + b] = occupied;
    m2[offset + b * v + a] = -occupied;

    // Pair `(0,b)` owns diagonal `(b,b)` and `(0,1)` also owns `(0,0)`.
    if (a == 0) {
        c2_prime[offset + b * v + b] = T(0.0);
        m2[offset + b * v + b] = T(0.0);
        if (b == 1) {
            c2_prime[offset] = T(0.0);
            m2[offset] = T(0.0);
        }
    }
}

/// Contract C'_{ijab} against alpha and bar_f_ov Q. For a given i, only
/// occupied pairs containing i contribute. Visit them in packed order.
/// @param s Orbital and batch dimensions of this spin.
/// @param points Packed orbital transformations and Fock blocks of each target.
/// @param prime Occupied-transformed doubles in packed hole-pair order.
/// @param zy Two singles contractions obtained by lowering doubles.
extern "C" __global__ void contracted(
    DeviceContractionSpin s, const T *points, const T *prime, T *zy
) {
    const Index k = item(), o = s.o, v = s.v;
    if (k >= o * v) return;
    const Index i = k / v, a = k % v;
    const DeviceContractionPoint point(points, s);
    prime += blockIdx.y * s.holes() * v * v;
    T z = 0.0, y = 0.0;
    for (Index j = 0; j < o; ++j) {
        if (i == j) continue;
        const Index p = i < j ? hole_pair(i, j) : hole_pair(j, i);
        for (Index b = 0; b < v; ++b) {
            const T c = prime[(p * v + a) * v + b];
            const T w = i < j ? c : -c;
            z = multiply_add(w, point.alpha[j * v + b], z);
            y = multiply_add(w, point.ovq[j * v + b], y);
        }
    }
    zy[(2 * blockIdx.y) * o * v + k] = z;
    zy[(2 * blockIdx.y + 1) * o * v + k] = y;
}

/// One warp per column. Lower the reference with alpha before applying Q,
/// then take the Fock trace of bar_C_1 on the second pass.
/// @param s Orbital and batch dimensions of this spin.
/// @param points Packed orbital transformations and Fock blocks of each target.
/// @param input Input reference components of the amplitude vectors.
/// @param stride Stride between successive targets in the input.
/// @param fock Whether to include the Fock action.
/// @param doubles Whether doubles contribute to the singles transformation.
/// @param zy Two singles contractions obtained by lowering doubles.
/// @param singles Transformed singles updated by the doubles contraction.
/// @param out Output amplitudes in target order.
extern "C" __global__ void traced(
    DeviceContractionSpin s, const T *points, const T *input, Index stride,
    int fock, int doubles, const T *zy, T *singles, T *out
) {
    const Index n = item() / WARP, lane = threadIdx.x % WARP;
    if (n >= s.nb) return;
    const DeviceContractionPoint point(points, s);
    const T *m = fock ? point.ov : point.alpha;
    const Index size = s.o * s.v;
    singles += blockIdx.y * s.singles();
    T sum = 0.0;
    for (Index k = lane; k < size; k += WARP) {
        const Index idx = (k / s.v * s.nb + n) * s.v + k % s.v;
        T value = singles[idx];
        if (doubles) {
            const T z = zy[2 * blockIdx.y * size + k];
            singles[idx] = value + z;
            value += 0.5 * z;
        }
        sum = multiply_add(value, m[k], sum);
    }
    for (int j = WARP / 2; j > 0; j /= 2) sum += shuffle_down(sum, j);
    if (!lane) {
        const T base = input[blockIdx.y * stride + n];
        out[blockIdx.y * s.nb + n] = sum + (fock ? point.e0 * base : base);
    }
}

/// Apply the one-body operator to barred singles and transform the bra back.
/// Keep bar_sigma_1 for the subsequent doubles transformation.
/// @param s Orbital and batch dimensions of this spin.
/// @param points Packed orbital transformations and Fock blocks of each target.
/// @param fock Whether to include the Fock action.
/// @param doubles Whether doubles contribute to the singles transformation.
/// @param c0 Reference coefficients in the transformed frame.
/// @param c1 Single substitutions in the transformed frame.
/// @param sigma0 Reference component of the one-body action.
/// @param vv Virtual Fock contribution.
/// @param oo Occupied Fock contribution.
/// @param zy Two singles contractions obtained by lowering doubles.
/// @param sigma1 Single-excitation component of the one-body action.
/// @param out Output amplitudes in target order.
extern "C" __global__ void raise_amplitudes(
    DeviceContractionSpin s, const T *points, int fock, int doubles,
    const T *c0, const T *c1, const T *sigma0, const T *vv, const T *oo,
    const T *zy, T *sigma1, T *out
) {
    const Index k = item(), b = blockIdx.y, size = s.singles();
    if (k >= size) return;
    const Index i = k / (s.nb * s.v), n = (k / s.v) % s.nb, a = k % s.v;
    const DeviceContractionPoint point(points, s);
    const T beta = point.beta[a * s.o + i];
    const Index t = b * size + k, r = b * s.nb + n;
    T *f = out + 2 * b * s.width(), *overlap = f + s.width();
    if (k < s.nb) overlap[size + k] += point.scale * c0[b * s.nb + k];
    overlap[k] += point.scale * (c1[t] + beta * c0[r]);

    if (fock) {
        T value = point.vo[a * s.o + i] * c0[r] + point.e0 * c1[t] + vv[t] - oo[t];
        if (doubles) {
            const T *y = zy + ((2 * b + 1) * s.o + i) * s.v;
            for (Index j = 0; j < s.v; ++j)
                value = multiply_add(y[j], point.q[a * s.v + j], value);
        }
        sigma1[t] = value;
        if (k < s.nb) f[size + k] += point.scale * sigma0[b * s.nb + k];
        f[k] += point.scale * (value + beta * sigma0[r]);
    }
}

/// Left product Q X_p for X = C' and m. The right products use one strided
/// GEMM per tensor over the stacked virtual tiles of every target.
/// @param s Orbital and batch dimensions of this spin.
/// @param points Packed orbital transformations and Fock blocks of each target.
/// @param x Packed doubles before the left virtual transformation.
/// @param half_tile Doubles after the first virtual transformation.
extern "C" __global__ void contraction_virtual(
    DeviceContractionSpin s, const T *points, const T *x, T *half_tile
) {
    const Index k = item(), v = s.v, size = s.holes() * v * v;
    if (k >= size) return;
    const DeviceContractionPoint point(points, s);
    const Index a = (k / v) % v, b = k % v;
    const T *tile = x + blockIdx.y * size + (k / (v * v)) * v * v;
    T sum = 0.0;
    for (Index j = 0; j < v; ++j)
        sum = multiply_add(point.q[a * v + j], tile[j * v + b], sum);
    half_tile[blockIdx.y * size + k] = sum;
}

/// Pass B. Read each target double directly from the shared string layout.
/// @param pairs Target records of this batch.
/// @param slots Excitation descriptors of the spin strings.
/// @param s Orbital and batch dimensions of this spin.
/// @param points Packed orbital transformations and Fock blocks of each target.
/// @param fock Whether to include the Fock action.
/// @param doubles Whether doubles contribute to the singles transformation.
/// @param c0 Reference coefficients in the transformed frame.
/// @param c1 Single substitutions in the transformed frame.
/// @param sigma0 Reference component of the one-body action.
/// @param sigma1 Single-excitation component of the one-body action.
/// @param c2 Transformed double substitutions.
/// @param qm Occupied Fock contribution after virtual transformation.
/// @param vv Virtual Fock contribution.
/// @param out Output amplitudes in target order.
extern "C" __global__ void raise_doubles(
    const DeviceContractedPair *pairs, const DeviceStringSlot *slots,
    DeviceContractionSpin s, const T *points, int fock, int doubles,
    const T *c0, const T *c1, const T *sigma0, const T *sigma1,
    const T *c2, const T *qm, const T *vv, T *out
) {
    const Index k = item(), t = blockIdx.y, o = s.o, v = s.v;
    const auto &target = pairs[t].target;
    if (k >= target.strings[s.spin]) return;
    const auto &slot = slots[target.slots[s.spin] + k];
    if (slot.rank != 2) return;
    const Index i = slot.i, j = slot.j, a = slot.a, b = slot.b;
    const DeviceContractionPoint point(points, s);
    const T *beta = point.beta;
    auto outer = [&](const T *x, const T *y) {
        x += t * o * v;
        return x[i*v+a]*y[b*o+j] - x[j*v+a]*y[b*o+i]
             - x[i*v+b]*y[a*o+j] + x[j*v+b]*y[a*o+i];
    };
    const T pairing = beta[a*o+i]*beta[b*o+j] - beta[a*o+j]*beta[b*o+i];
    const Index base = (t * s.holes() + hole_pair(i, j)) * v * v;
    const Index ab = base + a * v + b, ba = base + b * v + a;
    T *f = out + 2 * t * s.width() + o * v + 1;
    T ws = outer(c1, beta) + c0[t] * pairing;
    if (doubles) ws += c2[ab];
    f[s.width() + k] += point.scale * ws;
    if (fock) {
        T wf = outer(c1, point.vo) + outer(sigma1, beta) + sigma0[t] * pairing;
        if (doubles) wf += qm[ab] + vv[ab] - vv[ba];
        f[k] += point.scale * wf;
    }
}

/// Class 3 at reference targets. Form both D^{11} w rows for alpha and
/// scatter the reference components of the alpha columns into beta singles.
/// Each row has o v singles followed by a zero reference coefficient.
/// @param source Determinants and string offsets of the source parent.
/// @param slots Excitation descriptors of the spin strings.
/// @param singles Indices of single substitutions in row order.
/// @param oa Number of occupied alpha orbitals.
/// @param va Number of virtual alpha orbitals.
/// @param ob Number of occupied beta orbitals.
/// @param vb Number of virtual beta orbitals.
/// @param ca Mixed alpha singles grouped by beta column.
/// @param fa Alpha one-body and overlap columns.
/// @param fb Beta one-body and overlap columns.
/// @param ws Alpha amplitudes weighted by beta overlaps.
/// @param wf Alpha amplitudes weighted by beta Fock factors.
/// @param uf Beta amplitudes weighted by alpha Fock factors.
/// @param us Beta amplitudes weighted by alpha overlaps.
extern "C" __global__ void weighted(
    DeviceContractionLayout source, const DeviceStringSlot *slots, const Index *singles,
    Index oa, Index va, Index ob, Index vb, const T *ca, const T *fa, const T *fb,
    T *ws, T *wf, T *uf, T *us
) {
    const Index k = item(), t = blockIdx.y, nc = source.columns;
    const Index na = oa * va, nb = ob * vb;
    const Index a_width = (na + 1) * nc, b_width = (nb + 1) * nc;
    if (k < na) {
        const T *w = fb + 2 * t * b_width + nb * nc;
        T f = 0.0, s = 0.0;
        for (Index c = 0; c < nc; ++c) {
            const T value = ca[(k / va * nc + c) * va + k % va];
            f = multiply_add(value, w[c], f);
            s = multiply_add(value, w[b_width + c], s);
        }
        wf[t * (na + 1) + k] = f;
        ws[t * (na + 1) + k] = s;
    }
    if (k < nc) {
        const auto &slot = slots[source.slots[1] + singles[source.singles[1] + k]];
        const Index at = t * (nb + 1) + slot.i * vb + slot.a;
        const T *u = fa + 2 * t * a_width + na * nc;
        uf[at] = u[k] * slot.phase;
        us[at] = u[a_width + k] * slot.phase;
    }
}

/// The Fock and overlap singles of each column, padded only to this batch's
/// widest target for the three mixed-spin products.
/// @param pairs Target records of this batch.
/// @param slots Excitation descriptors of the spin strings.
/// @param singles Indices of single substitutions in row order.
/// @param s Orbital and batch dimensions of this spin.
/// @param width Largest single-excitation row count of the batch.
/// @param c Applied amplitudes in column order.
/// @param f Fock factors packed by single-excitation row.
/// @param overlap Overlap factors in the same row order.
extern "C" __global__ void read_single_rows(
    const DeviceContractedPair *pairs, const DeviceStringSlot *slots,
    const Index *singles, DeviceContractionSpin s, Index width, const T *c, T *f, T *overlap
) {
    const Index k = item(), t = blockIdx.y;
    if (k >= width * s.nb) return;
    const auto &target = pairs[t].target;
    const Index r = k % width, col = k / width, at = t * width * s.nb + k;
    T fv = 0.0, sv = 0.0;
    if (r < target.rows[s.spin]) {
        const Index id = singles[target.singles[s.spin] + r];
        const auto &slot = slots[target.slots[s.spin] + id];
        const T *row = c + 2 * t * s.width() + (slot.i * s.nb + col) * s.v + slot.a;
        fv = row[0] * slot.phase;
        sv = row[s.width()] * slot.phase;
    }
    f[at] = fv;
    overlap[at] = sv;
}

/// StringAmplitudes::read at a target string, including its original phase.
/// @param values Fock and overlap components in target order.
/// @param s Orbital and batch dimensions of this spin.
/// @param slot Canonical excitation descriptor including the determinant sign.
/// @param k String index used to locate a double substitution.
/// @param field Zero for the Fock contribution and one for overlap.
/// @return Signed component of the requested spin string.
__device__ inline T read_string_amplitudes(
    const T *values, DeviceContractionSpin s, const DeviceStringSlot &slot, Index k, Index field
) {
    const Index pos = slot.rank == 0 ? s.singles()
                    : slot.rank == 1 ? slot.i * s.v + slot.a : s.singles() + 1 + k;
    return values[(2 * blockIdx.y + field) * s.width() + pos] * slot.phase;
}

/// Combine all three classes directly at the original target indices.
/// Only the two constant reference fields per spin string live in the slab.
/// @param pairs Target records of this batch.
/// @param slab Reference factors and interpolation data of all targets.
/// @param entries Triples of determinant index and two spin-string slots.
/// @param slots Excitation descriptors of the spin strings.
/// @param sa Alpha orbital dimensions and column counts.
/// @param sb Beta orbital dimensions and column counts.
/// @param a1 Applied amplitudes of the alpha-only source class.
/// @param b2 Applied amplitudes of the beta-only source class.
/// @param ws Alpha amplitudes weighted by beta overlaps.
/// @param wf Alpha amplitudes weighted by beta Fock factors.
/// @param uf Beta amplitudes weighted by alpha Fock factors.
/// @param us Beta amplitudes weighted by alpha overlaps.
/// @param yf Mixed-spin Fock products at target singles.
/// @param ys Mixed-spin overlap products at target singles.
/// @param na Padded alpha row count.
/// @param nb Padded beta row count.
/// @param ncol Mixed-spin source columns.
/// @param lambda Coefficient multiplying the overlap.
/// @param phase Krylov multiplier of the current scalar plane.
/// @param y Krylov vector receiving the accumulated products.
extern "C" __global__ void apply_contracted_targets(
    const DeviceContractedPair *pairs, const T *slab, const Index *entries,
    const DeviceStringSlot *slots, DeviceContractionSpin sa, DeviceContractionSpin sb,
    const T *a1, const T *b2, const T *ws, const T *wf, const T *uf, const T *us,
    const T *yf, const T *ys, Index na, Index nb, Index ncol, R lambda, R phase, R *y
) {
    const Index k = item(), t = blockIdx.y;
    const auto &pair = pairs[t];
    const auto &target = pair.target;
    if (k >= target.size) return;
    const Index *entry = entries + 3 * (target.entries + k);
    const Index i = entry[1], j = entry[2];
    const auto &a = slots[target.slots[0] + i];
    const auto &b = slots[target.slots[1] + j];
    const T *a0 = slab + pair.reference + 2 * i;
    const T *b0 = slab + pair.reference + 2 * (target.strings[0] + j);
    auto alpha = [&](const T *c, Index field) { return read_string_amplitudes(c,sa,a,i,field); };
    auto beta = [&](const T *c, Index field) { return read_string_amplitudes(c,sb,b,j,field); };

    const T fa1 = alpha(a1, 0), sa1 = alpha(a1, 1);
    const T fb2 = beta(b2, 0), sb2 = beta(b2, 1);
    const T fa0 = a0[0], sa0 = a0[1];
    const T fb0 = b0[0], sb0 = b0[1];
    T f = fa1 * sb0 + sa1 * fb0 + fa0 * sb2 + sa0 * fb2;
    T s = sa1 * sb0 + sa0 * sb2;
    if (ncol) {
        if (b.rank == 0) {
            f += alpha(ws, 0) + alpha(wf, 1);
            s += alpha(ws, 1);
        } else if (a.rank == 0) {
            f += beta(uf, 1) + beta(us, 0);
            s += beta(us, 1);
        } else {
            const Index at = (t * na + a.row) * nb + b.row;
            f += yf[at];
            s += ys[at];
        }
    }
    y[entry[0]] += phase * (f + lambda * s);
}
