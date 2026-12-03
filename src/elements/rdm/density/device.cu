// elements/rdm/density/device.cu
// CUDA kernels of `noci_density_device` in `device.rs`, the GPU counterpart of `noci_density` in
// `density.rs`: `\tilde D^\alpha = \sum_{ij} c_i^* c_j \tilde\Gamma^\alpha_{ij} S^\beta_{ij}` and
// likewise `\tilde D^\beta`, the covariant densities the host raises with `\mathbf S^{-1}`.
// `spin_transition_overlaps` forms the spin overlaps `S^\sigma_{ij}` of every pair, the `s` of
// `SpinTransition`, from which the host weighs the pairs whose density it would form;
// `noci_density` sums the weighted transition densities of one spin, one AO element per block.
// Each pair takes the rules `SpinTransition::new` chooses: the Slater-Condon rules for two
// determinants of one parent, and the extended Wick theorem otherwise. `build/build.rs` compiles
// this file to fatbins, and every kernel has C linkage so the host looks it up by name.

#include "elements/nonorthogonalwicks/eval/device.cuh"

/// Threads per block of `noci_density`, matching `THREADS` in `device.rs`.
#define THREADS 128

/// @brief Offsets of one parent's lowered orbitals `\tilde C = \mathbf S C` in the device slab,
/// laid out as `DeviceLoweredOrbitals` in `device.rs`; each matrix is row-major `nao x nmo`.
struct DeviceLoweredOrbitals {
    /// Number of molecular orbitals.
    unsigned long long nmo;
    /// Offset of the alpha orbitals.
    unsigned long long alpha;
    /// Offset of the beta orbitals.
    unsigned long long beta;
};

/// @brief One element `\tilde\Gamma^\sigma_{\mu\nu}` of the covariant transition density of two
/// determinants of one parent, the counterpart of one spin of
/// `calculate_spin_transition_pair_orthogonal`. With the bra measured from the ket, identical
/// strings give `\sum_i \tilde C_{\mu i}\tilde C^*_{\nu i}` over the ket's occupied orbitals, a
/// single replacement of the ket's `q` by the bra's `p` gives
/// `\pm\tilde C_{\mu q}\tilde C^*_{\nu p}`, and any larger difference zero.
///
/// @param parent Lowered orbitals of the shared parent.
/// @param lowered Slab of the lowered orbitals.
/// @param bra Bra determinant.
/// @param ket Ket determinant of the same parent.
/// @param s `0` for alpha, `1` for beta.
/// @param mu Row AO index.
/// @param nu Column AO index.
/// @return The element.
__device__ T calculate_spin_transition_pair_orthogonal(
    const DeviceLoweredOrbitals &parent,
    const T *lowered,
    const DeviceDeterminant &bra,
    const DeviceDeterminant &ket,
    int s,
    int mu,
    int nu
) {
    // This spin's lowered orbitals `\tilde C`, row-major `nao x nmo`.
    unsigned long long nmo = parent.nmo;
    const T *c = lowered + (s == 0 ? parent.alpha : parent.beta);

    // Holes, occupied in the ket but not the bra, and particles, occupied in the bra but not the
    // ket, of which at most two of each are listed.
    unsigned long long hole[WORDS];
    unsigned long long particle[WORDS];
    for (int k = 0; k < WORDS; ++k) {
        hole[k] = ket.occupation[s][k] & ~bra.occupation[s][k];
        particle[k] = bra.occupation[s][k] & ~ket.occupation[s][k];
    }

    int holes[2];
    int particles[2];
    int nhole = ones(hole, holes, 2);
    int nparticle = ones(particle, particles, 2);

    // Identical strings, `\sum_i \tilde C_{\mu i} \tilde C^*_{\nu i}` over occupied `i`.
    if (nhole == 0) {
        T value = 0.0;
        for (int k = 0; k < WORDS; ++k) {
            unsigned long long word = ket.occupation[s][k];
            while (word != 0) {
                int i = 64 * k + __ffsll(word) - 1;
                value += c[mu * nmo + i] * conjugate(c[nu * nmo + i]);
                word &= word - 1;
            }
        }
        return value;
    }

    // A single replacement `q \to p`, `\pm \tilde C_{\mu q} \tilde C^*_{\nu p}`.
    if (nhole == 1 && nparticle == 1) {
        double phase =
            excitation_phase_bits(ket.occupation[s], holes, nhole, particles, nparticle);
        return phase * c[mu * nmo + holes[0]] * conjugate(c[nu * nmo + particles[0]]);
    }

    // Two or more replacements give zero.
    return 0.0;
}

/// @brief Contraction labels of an augmented transition-density determinant in operator order,
/// the bra pairs, the external pair `(n_{\text{mo}} + \mu, n_{\text{mo}} + \nu)` and the ket pairs,
/// as `xw_rdmk_same_m0_gen_prepared` places them: the ket labels move up to make room.
///
/// @tparam Labels Label array: registers for the fixed ranks, interleaved scratch otherwise.
/// @param spin Same-spin intermediates of the combination.
/// @param bra Bra spin-string occupation.
/// @param ket Ket spin-string occupation.
/// @param external External pair `(\mu, \nu)`.
/// @param rx Number of bra pairs.
/// @param rows Row labels to write.
/// @param cols Column labels to write.
/// @return The augmented order `L + 1`.
template <typename Labels>
__device__ int construct_rdm_indices(
    const DeviceWicksSpin &spin,
    const unsigned long long *bra,
    const unsigned long long *ket,
    const int (&external)[2],
    int rx,
    Labels rows,
    Labels cols
) {
    // The `L` labels of the determinant, bra pairs first.
    int l = construct_determinant_indices(spin, bra, ket, rows, cols);

    // Shift the ket pairs up by one and insert the external pair after the bra pairs.
    for (int i = l - 1; i >= rx; --i) {
        rows[i + 1] = rows[i];
        cols[i + 1] = cols[i];
    }
    rows[rx] = (int)spin.nmo + external[0];
    cols[rx] = (int)spin.nmo + external[1];

    return l + 1;
}

/// @brief One element `\tilde\Gamma^\sigma_{\mu\nu}` of the covariant transition density of two
/// determinants of different parents, the counterpart of one spin of
/// `calculate_spin_transition_pair_wicks`: the rank-one transition densities of the spin's
/// near-zero branches, summed and carrying both excitation phases. The external pair
/// `(n_{\text{mo}} + \mu, n_{\text{mo}} + \nu)` stands between the bra and ket labels. Ranks within
/// `MAXEXCIT` take the fixed-order kernels and larger ones the generic evaluators.
///
/// @param pair Location of the reference pair's combinations.
/// @param combinations Intermediates of every combination.
/// @param fundamentals Extended contractions of every combination, alpha then beta.
/// @param rdm Slab of the extended contractions.
/// @param bra Bra determinant, excited from reference `x`.
/// @param ket Ket determinant, excited from reference `w`.
/// @param s `0` for alpha, `1` for beta.
/// @param mu Row AO index.
/// @param nu Column AO index.
/// @param w Scratch of this thread.
/// @param tol Threshold of the evaluators.
/// @return The element.
__device__ T calculate_spin_transition_pair_wicks(
    const DeviceWicksPair &pair,
    const DeviceWicksCombination *combinations,
    const DeviceRdmFundamental *fundamentals,
    const T *rdm,
    const DeviceDeterminant &bra,
    const DeviceDeterminant &ket,
    int s,
    int mu,
    int nu,
    const WickScratch &w,
    double tol
) {
    // Branch `b` of this spin is combination `(b, 0)` for alpha and `(0, b)` for beta; every
    // branch shares the orbital spaces and so the labels.
    const int k = 1;
    unsigned long long branches = s == 0 ? pair.na : pair.nb;
    unsigned long long step = s == 0 ? pair.nb : 1;

    // A one-body density needs at least one occupied orbital.
    const DeviceWicksSpin &first = combinations[pair.start].spin[s];
    int nocc = (int)first.nocc;
    if (k > nocc) {
        return 0.0;
    }

    const int external[2] = {mu, nu};

    // The bra's excitation rank, the reference orbitals it leaves empty, counts its label pairs.
    int rx = nocc - count_below(bra.occupation[s], nocc);
    bool fixed = rx <= MAXEXCIT && nocc - count_below(ket.occupation[s], nocc) <= MAXEXCIT;

    // `\sum_b \tilde\Gamma^\sigma_{b, \mu\nu}` over the branches whose zero count `m` the
    // augmented order `L + 1` can hold.
    T sum = 0.0;
    if (fixed) {
        // Labels in registers and the fixed-order kernels.
        int rows[MAXL + 1], cols[MAXL + 1];
        int d = construct_rdm_indices(
            first, bra.occupation[s], ket.occupation[s], external, rx, rows, cols);
        for (unsigned long long b = 0; b < branches; ++b) {
            unsigned long long c = pair.start + b * step;
            const DeviceWicksSpin &spin = combinations[c].spin[s];
            if ((int)spin.m <= d) {
                const DeviceRdmFundamental &f = fundamentals[2 * c + s];
                sum += dispatch_rdm_ranks<1>(d, spin, f, rdm, rows, cols, rx, k, tol);
            }
        }
    } else {
        // Labels in this thread's scratch and the generic evaluators.
        int d = construct_rdm_indices(
            first, bra.occupation[s], ket.occupation[s], external, rx, w.rows[s], w.cols[s]);
        for (unsigned long long b = 0; b < branches; ++b) {
            unsigned long long c = pair.start + b * step;
            const DeviceWicksSpin &spin = combinations[c].spin[s];
            if ((int)spin.m <= d) {
                const DeviceRdmFundamental &f = fundamentals[2 * c + s];
                sum += spin.m == 0 ? xw_rdmk_same_m0_gen(spin, f, rdm, s, d, rx, k, w, tol)
                                   : xw_rdmk_same_gen(spin, f, rdm, s, d, rx, k, w, tol);
            }
        }
    }

    // Both excitation phases.
    return bra.phase[s] * ket.phase[s] * sum;
}

/// @brief Spin overlaps `S^\alpha_{ij}` and `S^\beta_{ij}` of every pair of states, the `s` of
/// `SpinTransition`: one or zero by the Slater-Condon rules for one parent, and the Wick spin
/// factors otherwise. Threads take pairs in a fixed stride of the grid.
///
/// @param pairs Location of each ordered reference pair's combinations.
/// @param combinations Wick intermediates of every combination.
/// @param nref Number of references.
/// @param slab Device slab of `DeviceWicks`.
/// @param states Determinants of the state.
/// @param nstate Number of determinants.
/// @param scratch Wick scratch of every thread of the grid.
/// @param lmax Largest contraction order of either spin.
/// @param overlaps Overlaps to write, `S^\alpha` then `S^\beta` for pair `i n + j`.
extern "C" __global__ void spin_transition_overlaps(
    const DeviceWicksPair *pairs,
    const DeviceWicksCombination *combinations,
    unsigned long long nref,
    const T *slab,
    const DeviceDeterminant *states,
    unsigned long long nstate,
    T *scratch,
    unsigned long long lmax,
    T *overlaps
) {
    unsigned long long thread = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    unsigned long long nthread = (unsigned long long)gridDim.x * blockDim.x;

    // This thread's slice of the Wick scratch, `11 L^2 + 2 L` entries.
    WickScratch w = wick_scratch(
        scratch, thread, nthread, (int)lmax);

    // Grid-stride loop over pairs `k = i n + j`.
    for (unsigned long long k = thread; k < nstate * nstate; k += nthread) {
        const DeviceDeterminant bra = states[k / nstate];
        const DeviceDeterminant ket = states[k % nstate];

        for (int s = 0; s < 2; ++s) {
            T overlap = 0.0;

            // One parent: `S^\sigma_{ij} = \delta` of the two occupations. Otherwise the Wick
            // spin factor, discarding its Fock part.
            if (bra.parent == ket.parent) {
                int differing = 0;
                for (int word = 0; word < WORDS; ++word) {
                    differing += __popcll(bra.occupation[s][word] ^ ket.occupation[s][word]);
                }
                overlap = differing == 0 ? 1.0 : 0.0;
            } else {
                T fock;
                xw_spin_factor(
                    pairs[bra.parent * nref + ket.parent], combinations, slab,
                    spin_string(bra, s), spin_string(ket, s), s, w, &overlap, &fock);
            }

            overlaps[2 * k + s] = overlap;
        }
    }
}

/// @brief Covariant density of one spin, `\tilde D^\sigma_{\mu\nu} = \sum_t w_t
/// \tilde\Gamma^\sigma_{\mu\nu}(i_t, j_t)` over the weighted pairs `t`, the accumulation of
/// `noci_density`. Each block takes AO elements in a fixed stride of the grid; its threads take
/// the pairs in a fixed stride and sum their shares in a fixed tree.
///
/// @param pairs Location of each ordered reference pair's combinations.
/// @param combinations Wick intermediates of every combination.
/// @param nref Number of references.
/// @param fundamentals Extended contractions of every combination, alpha then beta.
/// @param rdm Slab of the extended contractions.
/// @param orbitals Lowered orbitals of each parent.
/// @param lowered Slab of the lowered orbitals.
/// @param states Determinants of the state.
/// @param transitions Bra and ket state of each weighted pair.
/// @param weights Weight `w_t` of each pair.
/// @param ntransition Number of weighted pairs.
/// @param s `0` for alpha, `1` for beta.
/// @param nao Number of AO basis functions.
/// @param scratch Wick scratch of every thread of the grid.
/// @param lmax Largest augmented order of either spin.
/// @param tol Threshold of the evaluators.
/// @param density Covariant density to write, row-major `nao x nao`.
extern "C" __global__ void noci_density(
    const DeviceWicksPair *pairs,
    const DeviceWicksCombination *combinations,
    unsigned long long nref,
    const DeviceRdmFundamental *fundamentals,
    const T *rdm,
    const DeviceLoweredOrbitals *orbitals,
    const T *lowered,
    const DeviceDeterminant *states,
    const unsigned long long *transitions,
    const T *weights,
    unsigned long long ntransition,
    int s,
    unsigned long long nao,
    T *scratch,
    unsigned long long lmax,
    double tol,
    T *density
) {
    // Shared memory holds no type with a constructor, so the buffer is raw storage for `T`.
    __shared__ alignas(T) unsigned char storage[THREADS * sizeof(T)];
    T *shared = reinterpret_cast<T *>(storage);

    // This thread's slice of the Wick scratch, `11 L^2 + 2 L` entries.
    unsigned long long thread = blockIdx.x * (unsigned long long)THREADS + threadIdx.x;
    WickScratch w = wick_scratch(
        scratch, thread, (unsigned long long)gridDim.x * blockDim.x, (int)lmax);

    // Each block takes AO elements `(\mu, \nu)` in a fixed stride of the grid.
    for (unsigned long long e = blockIdx.x; e < nao * nao; e += gridDim.x) {
        int mu = (int)(e / nao);
        int nu = (int)(e % nao);

        // This thread's share of the pairs, `\sum_t w_t \tilde\Gamma^\sigma_{\mu\nu}(i_t, j_t)`,
        // by the Slater-Condon rules within one parent and the Wick theorem otherwise.
        T sum = 0.0;
        for (unsigned long long t = threadIdx.x; t < ntransition; t += THREADS) {
            const DeviceDeterminant bra = states[transitions[2 * t]];
            const DeviceDeterminant ket = states[transitions[2 * t + 1]];
            T gamma = bra.parent == ket.parent
                ? calculate_spin_transition_pair_orthogonal(
                      orbitals[bra.parent], lowered, bra, ket, s, mu, nu)
                : calculate_spin_transition_pair_wicks(
                      pairs[bra.parent * nref + ket.parent], combinations, fundamentals, rdm,
                      bra, ket, s, mu, nu, w, tol);
            sum += weights[t] * gamma;
        }

        // Sum the shares in a fixed tree.
        shared[threadIdx.x] = sum;
        __syncthreads();
        for (int stride = THREADS / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) {
                shared[threadIdx.x] += shared[threadIdx.x + stride];
            }
            __syncthreads();
        }

        // Thread zero writes the element; every thread waits before `shared` is reused.
        if (threadIdx.x == 0) {
            density[e] = shared[0];
        }
        __syncthreads();
    }
}
