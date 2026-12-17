// noci/factorise/contracted/device.cu
// The ordered products of ContractedPair::apply_pair. A batch shares one source.
// blockIdx.y selects the target, so additions to the candidate vector never race.
// The original reference pairs use the same kernels with a batch size of one.

#include "gpu/scalar.cuh"

using Index = unsigned long long;

/// String and determinant layouts mirror the records in device.rs.
struct DeviceStringSlot {
    Index rank, i, j, a, b;
    double phase;
    Index row;
};

struct DeviceContractionLayout {
    Index entries, size, slots[2], strings[2], singles[2], rows[2], columns;
};

struct DeviceContractedPair {
    DeviceContractionLayout target;
    Index points[2], reference;
};

/// One spin, with nb vectors of singles and optional applied doubles per target.
struct DeviceContractionSpin {
    Index o, v, nb, ns, spin;

    __device__ Index holes() const { return o * (o - 1) / 2; }
    __device__ Index singles() const { return o * nb * v; }
    __device__ Index width() const { return nb + singles() + ns; }
    __device__ Index stride() const { return 2 * (o + v) * (o + v) + o * v + 2; }
};

/// View of one packed ContractionPoint. The last two entries are the determinant
/// with its interpolation weight and the trace of the occupied Fock block.
struct DeviceContractionPoint {
    const T *g, *alpha, *beta, *q, *oo, *ov, *vo, *vv, *ovq;
    T scale, e0;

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

/// Linear index within a target's slice of the batch.
__device__ inline Index item() {
    return (Index)blockIdx.x * blockDim.x + threadIdx.x;
}

/// Occupied pair i < j in the packed order of StringAmplitudes::gather.
__device__ inline Index hole_pair(Index i, Index j) {
    return j * (j - 1) / 2 + i;
}

/// Gather all three source classes once per plane. Column labels of the mixed
/// class name the beta singles in their original order. Each entry is unique.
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
extern "C" __global__ void prepare_contraction_point(
    const DeviceContractedPair *pairs, const T *slab, DeviceContractionSpin s,
    Index node, T *points
) {
    const Index k = item(), stride = s.stride();
    const T *g = slab + pairs[blockIdx.y].points[s.spin] + node * stride;
    if (k < stride) points[blockIdx.y * stride + k] = g[k];
}

/// Recover `i < j` from `p = j(j-1)/2 + i` for either orbital space.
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
/// @param fock Whether to form the occupied Fock contribution.
/// @param c2_prime Transformed doubles in packed occupied order.
/// @param m2 Occupied Fock contribution.
extern "C" __global__ void pack_occupied_doubles(
    const T *prime, const T *work, const T *points, DeviceContractionSpin s,
    Index first, Index n, int fock,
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
    if (fock) {
        const T occupied = e0 * value - work[ij] + work[ji];
        m2[offset + a * v + b] = occupied;
        m2[offset + b * v + a] = -occupied;
    }

    // Pair `(0,b)` owns diagonal `(b,b)` and `(0,1)` also owns `(0,0)`.
    if (a == 0) {
        c2_prime[offset + b * v + b] = T(0.0);
        if (fock) m2[offset + b * v + b] = T(0.0);
        if (b == 1) {
            c2_prime[offset] = T(0.0);
            if (fock) m2[offset] = T(0.0);
        }
    }
}

/// Contract C'_{ijab} against alpha and bar_f_ov Q. For a given i, only
/// occupied pairs containing i contribute. Visit them in packed order.
extern "C" __global__ void contraction_lowered(
    DeviceContractionSpin s, const T *points, const T *prime, int fock, T *zy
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
            if (fock) y = multiply_add(w, point.ovq[j * v + b], y);
        }
    }
    zy[(2 * blockIdx.y) * o * v + k] = z;
    zy[(2 * blockIdx.y + 1) * o * v + k] = y;
}

/// One warp per column. Lower the reference with alpha before applying Q,
/// then take the Fock trace of bar_C_1 on the second pass.
extern "C" __global__ void contraction_traced(
    DeviceContractionSpin s, const T *points, const T *input, Index stride,
    int fock, int doubles, const T *zy, T *singles, T *out
) {
    const Index n = item() / 32, lane = threadIdx.x % 32;
    if (n >= s.nb) return;
    const DeviceContractionPoint point(points, s);
    const T *m = fock ? point.ov : point.alpha;
    const Index size = s.o * s.v;
    singles += blockIdx.y * s.singles();
    T sum = 0.0;
    for (Index k = lane; k < size; k += 32) {
        const Index idx = (k / s.v * s.nb + n) * s.v + k % s.v;
        T value = singles[idx];
        if (doubles) {
            const T z = zy[2 * blockIdx.y * size + k];
            singles[idx] = value + z;
            value += 0.5 * z;
        }
        sum = multiply_add(value, m[k], sum);
    }
    for (int j = 16; j > 0; j /= 2) sum += shuffle_down(sum, j);
    if (!lane) {
        const T base = input[blockIdx.y * stride + n];
        out[blockIdx.y * s.nb + n] = sum + (fock ? point.e0 * base : base);
    }
}

/// Apply the one-body operator to barred singles and transform the bra back.
/// Keep bar_sigma_1 for the subsequent doubles transformation.
extern "C" __global__ void contraction_raise(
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
extern "C" __global__ void contraction_doubles(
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
extern "C" __global__ void weighted_string_amplitudes(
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
__device__ inline T read_string_amplitudes(
    const T *values, DeviceContractionSpin s, const DeviceStringSlot &slot, Index k, Index field
) {
    const Index pos = slot.rank == 0 ? s.singles()
                    : slot.rank == 1 ? slot.i * s.v + slot.a : s.singles() + 1 + k;
    return values[(2 * blockIdx.y + field) * s.width() + pos] * slot.phase;
}

/// Combine all three classes directly at the original target indices.
/// Only the two constant reference fields per spin string live in the slab.
extern "C" __global__ void apply_contracted_targets(
    const DeviceContractedPair *pairs, const T *slab, const Index *entries,
    const DeviceStringSlot *slots, DeviceContractionSpin sa, DeviceContractionSpin sb,
    const T *a1, const T *b2, const T *ws, const T *wf, const T *uf, const T *us,
    const T *yf, const T *ys, Index na, Index nb, Index ncol, int overlap_only, R lambda, R phase, R *y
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

    if (overlap_only) {
        T s = alpha(a1, 1) * b0[1] + a0[1] * beta(b2, 1);
        if (ncol) {
            if (b.rank == 0) s += alpha(ws, 1);
            else if (a.rank == 0) s += beta(us, 1);
            else s += ys[(t * na + a.row) * nb + b.row];
        }
        y[entry[0]] += phase * s;
        return;
    }
    const T fa1 = alpha(a1, 0), sa1 = alpha(a1, 1);
    const T fb2 = beta(b2, 0), sb2 = beta(b2, 1);
    T f = fa1 * b0[1] + sa1 * b0[0] + a0[0] * sb2 + a0[1] * fb2;
    T s = sa1 * b0[1] + a0[1] * sb2;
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
