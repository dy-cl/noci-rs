// noci/gpu/matrix.cu
// NOCI matrix blocks and row products `y_l = \sum_r O_{lr} c_r` for `gpu/matrix.rs`.
// As in `cpu/matrix.rs`, `route` selects the Slater-Condon rules for pairs from one
// orthonormal parent and the Wick intermediates for the remaining nonzero pairs.
//
// Fock and candidate overlap kernels assign one bra to a block so its threads can
// share factors for repeated ket spin strings. Hamiltonian products use one warp
// per bra to isolate the cost of high-rank pairs. Each thread has its own Wick
// workspace and reductions use a fixed tree. Matrix elements use the chemistry
// scalar `T`. The candidate overlap product accumulates in the Krylov scalar `R`.

#include "gpu/reduction.cuh"
#include "elements/nonorthogonalwicks/eval/gpu/mod.cuh"
#include "elements/orthogonal/eval/gpu/mod.cuh"
#include "elements/gpu/pairs.cuh"

/// @brief Evaluate shifted Fock rows by reusing factors over distinct ket spin strings, as
/// `calculate_fs_pairs_wicks` does. Each bra row either contributes to a contraction or writes
/// its upper-triangular elements into a packed band.
/// @tparam Packed Write a band of `F - shift S` if true, otherwise contract with `c`.
///
/// @param pairs Combination ranges in `[bra parent, ket parent]` order.
/// @param combinations Wick intermediates of every combination.
/// @param nref Number of references.
/// @param slab Device slab of `DeviceWicks`.
/// @param parents Orthogonal integrals record of each parent.
/// @param integrals Device array of `DeviceOrthogonal`.
/// @param scratch Interleaved workspace of `11 L^2 + 2 L` scalars per thread, `L = lmax`.
/// @param lmax Largest contraction order of either spin over the call.
/// @param left Bra determinants, one row each.
/// @param nleft Exclusive end of the bra rows to evaluate.
/// @param right Ket determinants, the order of `c`.
/// @param c Coefficients in ket order, null for a packed band.
/// @param nright Number of ket determinants.
/// @param strings Distinct ket spin strings, the alpha ones first.
/// @param nalpha Number of distinct ket alpha spin strings.
/// @param nstring Number of distinct ket spin strings.
/// @param slots String positions in `[ket, spin]` order, alpha first.
/// @param factors Overlap and Fock factors in `[block, string, component]` order.
/// @param shift Overlap shift of the Fock operator.
/// @param first First bra row to evaluate.
/// @param y Contracted rows or packed upper-triangular elements.
template <bool Packed>
__device__ __forceinline__ void fock_rows(
    const DeviceWicksPair *pairs,
    const DeviceWicksCombination *combinations,
    unsigned long long nref,
    const T *slab,
    const DeviceOrthogonalParent *parents,
    const T *integrals,
    T *scratch,
    unsigned long long lmax,
    const DeviceDeterminant *left,
    unsigned long long nleft,
    const DeviceDeterminant *right,
    const T *c,
    unsigned long long nright,
    const DeviceSpinString *strings,
    unsigned long long nalpha,
    unsigned long long nstring,
    const unsigned long long *slots,
    T *factors,
    double shift,
    unsigned long long first,
    T *y
) {
    // Shared memory holds no type with a constructor, so the buffer is raw storage for `T`.
    __shared__ alignas(T) unsigned char storage[THREADS / WARP * sizeof(T)];
    T *shared = reinterpret_cast<T *>(storage);

    // This thread's slice of the Wick scratch, `11 L^2 + 2 L` entries.
    unsigned long long thread = blockIdx.x * (unsigned long long)THREADS + threadIdx.x;
    WickScratch w = wick_scratch(
        scratch, thread, (unsigned long long)gridDim.x * blockDim.x, (int)lmax);

    // This block's factor row, `(S_\sigma, F_\sigma)` of every distinct ket spin string.
    T *row = factors + blockIdx.x * 2 * nstring;

    // Each block takes bra rows `l` in a fixed stride of the grid.
    for (unsigned long long l = first + blockIdx.x; l < nleft; l += gridDim.x) {
        const DeviceDeterminant bra = left[l];

        // Evaluate each distinct Wick factor once for this bra. Pairs from the
        // same orthonormal parent use Slater-Condon rules in the ket loop.
        bool orthonormal = parents[bra.parent].fock;
        const DeviceSpinString bras[2] = {spin_string(bra, 0), spin_string(bra, 1)};

        for (unsigned long long j = threadIdx.x; j < nstring; j += THREADS) {
            const DeviceSpinString &string = strings[j];
            if (string.parent == bra.parent && orthonormal) {
                continue;
            }

            // Alpha strings come first, then beta.
            const DeviceWicksPair &pair = pairs[bra.parent * nref + string.parent];
            int s = j < nalpha ? 0 : 1;
            xw_spin_factor(
                pair, combinations, slab, bras[s], string, s, w, &row[2 * j], &row[2 * j + 1]);
        }
        __syncthreads();

        // Packed rows start on the diagonal. Summing the preceding row lengths
        // gives the start of row `l` relative to the first row in the band.
        T sum = 0.0;
        const unsigned long long column = Packed ? l : 0;
        const unsigned long long offset =
            Packed ? (l - first) * (2 * nright - l - first + 1) / 2 : 0;

        for (unsigned long long r = column + threadIdx.x; r < nright; r += THREADS) {
            const DeviceDeterminant ket = right[r];

            // `F_{lr}` and `S_{lr}` by the engine `route` chooses.
            T f, s;
            switch (route(bra, ket, 1, orthonormal)) {
                case RouteZero:
                    // The packed buffer may still contain values from a previous band.
                    if constexpr (Packed) {
                        y[offset + r - l] = 0.0;
                    }
                    continue;
                case RouteOrthogonal:
                    xw_fock_orthogonal(parents[bra.parent], integrals, bra, ket, &f, &s);
                    break;
                case RouteWicks: {
                    // `S = S_\alpha S_\beta` and `F = F_\alpha S_\beta + S_\alpha F_\beta`.
                    const T *alpha = &row[2 * slots[2 * r]];
                    const T *beta = &row[2 * slots[2 * r + 1]];
                    s = alpha[0] * beta[0];
                    f = alpha[1] * beta[0] + alpha[0] * beta[1];
                    break;
                }
            }

            // Apply the same overlap shift before storing or contracting the element.
            const T element = f - shift * s;
            if constexpr (Packed) {
                y[offset + r - l] = element;
            } else {
                sum = multiply_add(element, c[r], sum);
            }
        }

        // `y_l` as the block sum of the threads' shares, written by thread zero.
        if constexpr (!Packed) {
            T total = block_sum(sum, shared);
            if (threadIdx.x == 0) {
                y[l] = total;
            }
        }

        // Every thread is done with this bra's factor row and `shared` before the next bra.
        __syncthreads();
    }
}

/// @brief Contract generalised-Fock rows, `y_l = \sum_r (F_{lr} - shift S_{lr}) c_r`.
/// @param pairs Combination ranges in `[bra parent, ket parent]` order.
/// @param combinations Wick metadata of each near-zero corner.
/// @param nref Number of reference determinants.
/// @param slab Resident Wick matrices and tensors.
/// @param parents Orthogonal integral offsets by parent.
/// @param integrals Packed one- and two-body parent integrals.
/// @param scratch Interleaved workspace of `11 L^2 + 2 L` scalars per thread, `L = lmax`.
/// @param lmax Maximum contraction order of either spin.
/// @param left Bra determinants in output row order.
/// @param nleft Number of bra determinants.
/// @param right Ket determinants in coefficient order.
/// @param c Ket coefficients being contracted.
/// @param nright Number of ket determinants.
/// @param strings Distinct ket spin strings with alpha strings first.
/// @param nalpha Number of distinct alpha strings.
/// @param nstring Total number of distinct spin strings.
/// @param slots String positions in `[ket, spin]` order, alpha first.
/// @param factors Overlap and Fock factors in `[block, string, component]` order.
/// @param shift Coefficient subtracted from the Fock operator in units of the overlap.
/// @param y Shifted Fock product in bra order.
extern "C" __global__ void contract_fock_rows(
    const DeviceWicksPair *pairs,
    const DeviceWicksCombination *combinations,
    unsigned long long nref,
    const T *slab,
    const DeviceOrthogonalParent *parents,
    const T *integrals,
    T *scratch,
    unsigned long long lmax,
    const DeviceDeterminant *left,
    unsigned long long nleft,
    const DeviceDeterminant *right,
    const T *c,
    unsigned long long nright,
    const DeviceSpinString *strings,
    unsigned long long nalpha,
    unsigned long long nstring,
    const unsigned long long *slots,
    T *factors,
    double shift,
    T *y
) {
    fock_rows<false>(pairs, combinations, nref, slab, parents, integrals, scratch, lmax,
        left, nleft, right, c, nright, strings, nalpha, nstring, slots, factors, shift, 0, y);
}

/// @brief Build a band of the row-major packed upper triangle of `F - shift S`.
/// The candidates stay in caller order. The destination begins at the diagonal of row `first`,
/// and the band ends before row `end`. Each thread writes its own elements, including zeros.
/// @param pairs Combination ranges in `[bra parent, ket parent]` order.
/// @param combinations Wick metadata of each near-zero corner.
/// @param nref Number of reference determinants.
/// @param slab Resident Wick matrices and tensors.
/// @param parents Orthogonal integral offsets by parent.
/// @param integrals Packed one- and two-body parent integrals.
/// @param scratch Interleaved workspace of `11 L^2 + 2 L` scalars per thread, `L = lmax`.
/// @param lmax Maximum contraction order of either spin.
/// @param candidates Candidate determinants in Krylov vector order.
/// @param n Number of candidates.
/// @param first First owned candidate row.
/// @param end Exclusive end of the packed row band.
/// @param strings Distinct ket spin strings with alpha strings first.
/// @param nalpha Number of distinct alpha strings.
/// @param nstring Total number of distinct spin strings.
/// @param slots String positions in `[ket, spin]` order, alpha first.
/// @param factors Overlap and Fock factors in `[block, string, component]` order.
/// @param shift Coefficient subtracted from the Fock operator in units of the overlap.
/// @param y Packed band beginning at the diagonal of the first owned row.
extern "C" __global__ void build_packed_fock_rows(
    const DeviceWicksPair *pairs,
    const DeviceWicksCombination *combinations,
    unsigned long long nref,
    const T *slab,
    const DeviceOrthogonalParent *parents,
    const T *integrals,
    T *scratch,
    unsigned long long lmax,
    const DeviceDeterminant *candidates,
    unsigned long long n,
    unsigned long long first,
    unsigned long long end,
    const DeviceSpinString *strings,
    unsigned long long nalpha,
    unsigned long long nstring,
    const unsigned long long *slots,
    T *factors,
    double shift,
    T *y
) {
    fock_rows<true>(pairs, combinations, nref, slab, parents, integrals, scratch, lmax,
        candidates, end, candidates, nullptr, n, strings, nalpha, nstring, slots, factors,
        shift, first, y);
}

/// @brief Form this rank's contribution to `y = S x` from the owned upper triangle.
/// For `a < b`, the same element gives `S_{ab} x_b` and `S_{ab}^* x_a`. Each block
/// keeps its own vector until `sum_partial_vectors` combines the contributions.
/// The Wick factors include the excitation phases of both spin strings.
/// @param pairs Combination ranges in `[bra parent, ket parent]` order.
/// @param combinations Wick metadata of each near-zero corner.
/// @param nref Number of reference determinants.
/// @param slab Resident Wick matrices and tensors.
/// @param orthogonal Flags for orthonormal parent frames.
/// @param scratch Interleaved workspace of `11 L^2 + 2 L` scalars per thread, `L = lmax`.
/// @param lmax Maximum contraction order of either spin.
/// @param candidates Candidate determinants in Krylov vector order.
/// @param n Number of candidates.
/// @param first First owned candidate row.
/// @param stride Row stride between candidates owned by this rank.
/// @param strings Distinct ket spin strings with alpha strings first.
/// @param nalpha Number of distinct alpha strings.
/// @param nstring Total number of distinct spin strings.
/// @param slots String positions in `[ket, spin]` order, alpha first.
/// @param factors Overlap factors in `[block, string]` order.
/// @param x Input Krylov vector in candidate order.
/// @param partial Private products in `[block, candidate]` order.
extern "C" __global__ void contract_symmetric_overlap_rows(
    const DeviceWicksPair *pairs,
    const DeviceWicksCombination *combinations,
    unsigned long long nref,
    const T *slab,
    const unsigned char *orthogonal,
    T *scratch,
    unsigned long long lmax,
    const DeviceDeterminant *candidates,
    unsigned long long n,
    unsigned long long first,
    unsigned long long stride,
    const DeviceSpinString *strings,
    unsigned long long nalpha,
    unsigned long long nstring,
    const unsigned long long *slots,
    T *factors,
    const R *x,
    R *partial
) {
    __shared__ alignas(R) unsigned char storage[THREADS / WARP * sizeof(R)];
    R *shared = reinterpret_cast<R *>(storage);

    // Spin factors are shared within a block. Each thread needs its own Wick scratch.
    unsigned long long thread = blockIdx.x * (unsigned long long)THREADS + threadIdx.x;
    WickScratch w = wick_scratch(scratch, thread, (unsigned long long)gridDim.x * THREADS, lmax);
    T *row = factors + blockIdx.x * nstring;

    // Clear this block's vector once per application. Different bra rows may
    // contribute to the same position through their conjugate partners.
    R *y = partial + blockIdx.x * n;
    for (unsigned long long b = threadIdx.x; b < n; b += THREADS) {
        y[b] = 0.0;
    }
    __syncthreads();

    // Distribute this rank's cyclic sequence of candidate rows across blocks.
    for (unsigned long long a = first + blockIdx.x * stride; a < n; a += gridDim.x * stride) {
        const DeviceDeterminant bra = candidates[a];
        const bool ortho = orthogonal[bra.parent];
        const DeviceSpinString bras[2] = {spin_string(bra, 0), spin_string(bra, 1)};

        // Evaluate the Wick overlap once per distinct ket string. Orthogonal
        // pairs use the identity directly in the contraction below.
        for (unsigned long long j = threadIdx.x; j < nstring; j += THREADS) {
            const DeviceSpinString ket = strings[j];
            if (ortho && bra.parent == ket.parent) {
                continue;
            }

            const int spin = j < nalpha ? 0 : 1;
            T overlap, fock;
            xw_spin_factor(pairs[bra.parent * nref + ket.parent], combinations, slab,
                bras[spin], ket, spin, w, &overlap, &fock);
            row[j] = overlap;
        }
        __syncthreads();

        // Each thread owns distinct upper-triangle columns for this bra.
        // Only the direct terms in row `a` require a block reduction.
        R sum = 0.0;
        const R xa = x[a];
        for (unsigned long long b = a + threadIdx.x; b < n; b += THREADS) {
            const R xb = x[b];
            if (xa == R(0.0) && xb == R(0.0)) {
                continue;
            }

            T element;
            switch (route(bra, candidates[b], 0, ortho)) {
                case RouteZero:
                    continue;
                case RouteOrthogonal:
                    element = 1.0;
                    break;
                case RouteWicks:
                    element = row[slots[2 * b]] * row[slots[2 * b + 1]];
                    break;
            }

            // Accumulate `S_{ab} x_b` locally and add `S_{ab}^* x_a` directly
            // to the partner row. The diagonal contributes only once.
            if (xb != R(0.0)) {
                sum = multiply_add(element, xb, sum);
            }
            if (a != b && xa != R(0.0)) {
                y[b] = multiply_add(conjugate(element), xa, y[b]);
            }
        }

        // Earlier rows may already have contributed to `y[a]` by conjugation.
        const R total = block_sum(sum, shared);
        if (threadIdx.x == 0) {
            y[a] += total;
        }

        // All readers must finish before the next bra overwrites the factor row.
        __syncthreads();
    }
}

/// @brief Contract Hamiltonian and overlap rows, `v_l = \sum_r H_{lr} c_r` and
/// `s_l = \sum_r S_{lr} c_r`, over the GPU-evaluated reference pairs. Each warp contracts bra rows
/// in a fixed stride of the grid, its lanes taking the kets in a fixed stride.
///
/// @param pairs Combination ranges in `[bra parent, ket parent]` order.
/// @param combinations Wick intermediates of every combination.
/// @param nref Number of references.
/// @param slab Device slab of `DeviceWicks`.
/// @param parents Orthogonal integrals record of each parent.
/// @param integrals Device array of `DeviceOrthogonal`.
/// @param scratch Interleaved workspace of `11 L^2 + 2 L` scalars per thread, `L = lmax`.
/// @param lmax Largest contraction order of either spin over the call.
/// @param left Bra determinants, one row each.
/// @param nleft Number of bra determinants.
/// @param right Ket determinants, the order of `c`.
/// @param c Coefficients of the ket determinants.
/// @param nright Number of ket determinants.
/// @param enuc Nuclear repulsion energy.
/// @param v Contracted Hamiltonian rows to write, one per bra.
/// @param s Contracted overlap rows to write, one per bra.
extern "C" __global__ void contract_hamiltonian_overlap_rows(
    const DeviceWicksPair *pairs,
    const DeviceWicksCombination *combinations,
    unsigned long long nref,
    const T *slab,
    const DeviceOrthogonalParent *parents,
    const T *integrals,
    T *scratch,
    unsigned long long lmax,
    const DeviceDeterminant *left,
    unsigned long long nleft,
    const DeviceDeterminant *right,
    const T *c,
    unsigned long long nright,
    double enuc,
    T *v,
    T *s
) {
    // This thread's slice of the Wick scratch, `11 L^2 + 2 L` entries.
    unsigned long long thread = blockIdx.x * (unsigned long long)THREADS + threadIdx.x;
    WickScratch w = wick_scratch(
        scratch, thread, (unsigned long long)gridDim.x * blockDim.x, (int)lmax);

    // Each warp takes bra rows `l` in a fixed stride of the grid.
    unsigned long long warp = thread / WARP;
    unsigned long long nwarp = (unsigned long long)gridDim.x * THREADS / WARP;
    unsigned int lane = threadIdx.x % WARP;

    for (unsigned long long l = warp; l < nleft; l += nwarp) {
        const DeviceDeterminant bra = left[l];

        // This lane's share of the row, kets in a fixed stride.
        bool orthonormal = parents[bra.parent].hamiltonian;
        T hsum = 0.0;
        T ssum = 0.0;
        for (unsigned long long r = lane; r < nright; r += WARP) {
            const DeviceDeterminant ket = right[r];

            // `H_{lr}` and `S_{lr}` by the engine `route` chooses.
            T h, o;
            switch (route(bra, ket, 2, orthonormal)) {
                case RouteZero:
                    continue;
                case RouteOrthogonal:
                    xw_hamiltonian_orthogonal(
                        parents[bra.parent], integrals, bra, ket, enuc, &h, &o);
                    break;
                case RouteWicks: {
                    const DeviceWicksPair &pair = pairs[bra.parent * nref + ket.parent];
                    xw_hamiltonian_overlap(pair, combinations, slab, bra, ket, enuc, w, &h, &o);
                    break;
                }
            }

            // `H_{lr} c_r` and `S_{lr} c_r`.
            hsum = multiply_add(h, c[r], hsum);
            ssum = multiply_add(o, c[r], ssum);
        }

        // Sum the lanes' shares into lane zero in a fixed tree.
        for (int offset = WARP / 2; offset > 0; offset /= 2) {
            hsum += shuffle_down(hsum, offset);
            ssum += shuffle_down(ssum, offset);
        }

        // Lane zero writes `v_l` and `s_l`.
        if (lane == 0) {
            v[l] = hsum;
            s[l] = ssum;
        }
    }
}

/// @brief Hamiltonian and overlap elements `H_{lr}` and `S_{lr}` of a block of determinant pairs,
/// the counterpart of `calculate_matrix_elements_dense` in `build_noci_hs`: every pair of a bra
/// row and a ket column, or for a symmetric block only those on and above the diagonal, the rest
/// left zero for the host to fill. Bras and kets come sorted, each with its position in the
/// caller's order, where its elements are written and which decides the diagonal. Each pair takes
/// the engine `route` chooses. Threads take pairs in a fixed stride of the grid, each with its own
/// scratch slice.
///
/// @param pairs Combination ranges in `[bra parent, ket parent]` order.
/// @param combinations Wick intermediates of every combination.
/// @param nref Number of references.
/// @param slab Device slab of `DeviceWicks`.
/// @param parents Orthogonal integrals record of each parent.
/// @param integrals Device array of `DeviceOrthogonal`.
/// @param scratch Interleaved workspace of `11 L^2 + 2 L` scalars per thread, `L = lmax`.
/// @param lmax Largest contraction order of either spin over the block.
/// @param left Bra determinants, sorted.
/// @param rows Row of each bra in the caller's order.
/// @param nleft Number of bra determinants.
/// @param right Ket determinants, sorted.
/// @param columns Column of each ket in the caller's order.
/// @param nright Number of ket determinants.
/// @param symmetric Whether only the pairs on and above the diagonal are evaluated.
/// @param enuc Nuclear repulsion energy.
/// @param h Hamiltonian block to write, row-major `nleft x nright`.
/// @param s Overlap block to write, row-major `nleft x nright`.
extern "C" __global__ void build_hamiltonian_overlap_block(
    const DeviceWicksPair *pairs,
    const DeviceWicksCombination *combinations,
    unsigned long long nref,
    const T *slab,
    const DeviceOrthogonalParent *parents,
    const T *integrals,
    T *scratch,
    unsigned long long lmax,
    const DeviceDeterminant *left,
    const unsigned long long *rows,
    unsigned long long nleft,
    const DeviceDeterminant *right,
    const unsigned long long *columns,
    unsigned long long nright,
    int symmetric,
    double enuc,
    T *h,
    T *s
) {
    unsigned long long thread = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    unsigned long long nthread = (unsigned long long)gridDim.x * blockDim.x;

    // This thread's slice of the Wick scratch, `11 L^2 + 2 L` entries.
    WickScratch w = wick_scratch(
        scratch, thread, nthread, (int)lmax);

    // Grid-stride loop over pairs `k = l \cdot nright + r`, written at the caller's position and
    // skipping those below the diagonal of a symmetric block.
    for (unsigned long long k = thread; k < nleft * nright; k += nthread) {
        unsigned long long l = k / nright;
        unsigned long long r = k % nright;
        unsigned long long at = rows[l] * nright + columns[r];
        if (symmetric && columns[r] < rows[l]) {
            continue;
        }

        const DeviceDeterminant bra = left[l];
        const DeviceDeterminant ket = right[r];

        // `H_{lr}` and `S_{lr}` by the engine `route` chooses, zero when it rules the pair out.
        T hk = 0.0;
        T sk = 0.0;
        switch (route(bra, ket, 2, parents[bra.parent].hamiltonian)) {
            case RouteZero:
                break;
            case RouteOrthogonal:
                xw_hamiltonian_orthogonal(parents[bra.parent], integrals, bra, ket, enuc, &hk, &sk);
                break;
            case RouteWicks: {
                const DeviceWicksPair &pair = pairs[bra.parent * nref + ket.parent];
                xw_hamiltonian_overlap(pair, combinations, slab, bra, ket, enuc, w, &hk, &sk);
                break;
            }
        }

        h[at] = hk;
        s[at] = sk;
    }
}
