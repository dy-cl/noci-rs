// elements/orthogonal/eval/device.cuh
// Device counterparts of the orthogonal Slater-Condon evaluators in `fock.rs` and `hamiltonian.rs`
// with the connection of `connection_data` in `pairs.rs`, one same-parent determinant pair per
// thread in an orthonormal frame. They read the integrals that `DeviceOrthogonal` in
// `orthogonal/device.rs` copies. The bra is measured from the ket, so the ket occupations are the
// source of every sum over occupied orbitals. Integrals and elements are in the chemistry scalar
// `T`; phases are real.

#pragma once

#include "determinant/state/device.cuh"
#include "maths/wick/device.cuh"

/// @brief Offsets of one parent's integrals, laid out as `DeviceOrthogonalParent` in
/// `orthogonal/device.rs`.
struct DeviceOrthogonalParent {
    /// One when the Fock matrices are in an orthonormal frame and copied.
    unsigned long long fock;
    /// One when the Hamiltonian integrals are in an orthonormal frame and copied.
    unsigned long long hamiltonian;
    /// Number of alpha molecular orbitals.
    unsigned long long na;
    /// Number of beta molecular orbitals.
    unsigned long long nb;
    /// Offset of the alpha Fock matrix, row-major `na x na`.
    unsigned long long fa;
    /// Offset of the beta Fock matrix, row-major `nb x nb`.
    unsigned long long fb;
    /// Offset of the alpha one-electron matrix, row-major `na x na`.
    unsigned long long ha;
    /// Offset of the beta one-electron matrix, row-major `nb x nb`.
    unsigned long long hb;
    /// Offset of the antisymmetrised alpha-alpha tensor `\langle pq||rs\rangle`, row-major `na^4`.
    unsigned long long aa;
    /// Offset of the antisymmetrised beta-beta tensor, row-major `nb^4`.
    unsigned long long bb;
    /// Offset of the alpha-beta Coulomb tensor `(pq|rs)`, row-major `na x na x nb x nb`.
    unsigned long long ab;
};

/// @brief Excitation of the bra measured from the ket, the counterpart of `connection_data`.
/// @param bra Bra determinant.
/// @param ket Ket determinant of the same parent.
/// @param rank Largest total excitation rank the operator couples, at most two.
/// @param holes Hole orbitals of each spin to write, ascending.
/// @param particles Particle orbitals of each spin to write, ascending.
/// @param ranks Excitation rank of each spin to write.
/// @param phase Fermionic phase of the excitation to write.
/// @return The total rank, or `-1` when the operator cannot couple the pair.
__device__ int connection_data(
    const DeviceDeterminant &bra,
    const DeviceDeterminant &ket,
    int rank,
    int holes[2][2],
    int particles[2][2],
    int ranks[2],
    double *phase
) {
    // Accumulate the total rank and phase over the two spins.
    int total = 0;
    *phase = 1.0;
    for (int spin = 0; spin < 2; ++spin) {
        // Holes are occupied in the ket only, particles in the bra only.
        unsigned long long hole[WORDS];
        unsigned long long particle[WORDS];

        for (int k = 0; k < WORDS; ++k) {
            hole[k] = ket.occupation[spin][k] & ~bra.occupation[spin][k];
            particle[k] = bra.occupation[spin][k] & ~ket.occupation[spin][k];
        }

        // List them; unequal counts or too high a total rank cannot couple.
        int nhole = ones(hole, holes[spin], 2);
        int nparticle = ones(particle, particles[spin], 2);
        total += nhole;

        if (nhole != nparticle || total > rank) {
            return -1;
        }

        // Record this spin's rank and its phase `a^\dagger_{parts} a_{holes}` on the ket.
        ranks[spin] = nhole;
        *phase *= excitation_phase_bits(
            ket.occupation[spin], holes[spin], nhole, particles[spin], nparticle);
    }

    return total;
}

/// @brief Generalised-Fock and overlap elements of one same-parent pair, the counterpart of
/// `xw_fock_orthogonal_const`: the diagonal `\sum_{i\sigma} F^\sigma_{ii}` over the ket
/// occupations, or `p F^\sigma_{ai}` for a single.
/// @param parent Integrals of the shared parent.
/// @param integrals Device array of `DeviceOrthogonal`.
/// @param bra Bra determinant.
/// @param ket Ket determinant of the same parent.
/// @param f Generalised-Fock element to write.
/// @param s Overlap element to write.
__device__ void xw_fock_orthogonal(
    const DeviceOrthogonalParent &parent,
    const T *integrals,
    const DeviceDeterminant &bra,
    const DeviceDeterminant &ket,
    T *f,
    T *s
) {
    // Excitation of the bra from the ket; pairs beyond a single have zero elements.
    int holes[2][2], particles[2][2], ranks[2];
    double phase;
    int total = connection_data(bra, ket, 1, holes, particles, ranks, &phase);
    *f = 0.0;
    *s = 0.0;

    if (total < 0) {
        return;
    }

    // Alpha and beta Fock matrices `F^\sigma` of the parent.
    const unsigned long long n[2] = {parent.na, parent.nb};
    const T *fock[2] = {integrals + parent.fa, integrals + parent.fb};

    if (total == 0) {
        // `F_xx = \sum_{i \in O_\alpha} F^\alpha_{ii} + \sum_{i \in O_\beta} F^\beta_{ii}`.
        T value = 0.0;
        for (int spin = 0; spin < 2; ++spin) {
            for_each_orbital(ket.occupation[spin], [&](int i) { value += fock[spin][i * n[spin] + i]; });
        }
        *f = value;
        *s = 1.0;
        return;
    }

    // `F_{a \leftarrow i} = p F^\sigma_{ai}` for the excited spin.
    int spin = ranks[0] == 1 ? 0 : 1;
    *f = phase * fock[spin][particles[spin][0] * n[spin] + holes[spin][0]];
}

/// @brief Hamiltonian and overlap elements of one same-parent pair, the counterpart of
/// `xw_hamiltonian_orthogonal_const`.
/// @param parent Integrals of the shared parent.
/// @param integrals Device array of `DeviceOrthogonal`.
/// @param bra Bra determinant.
/// @param ket Ket determinant of the same parent.
/// @param enuc Nuclear repulsion energy.
/// @param h Hamiltonian element to write.
/// @param s Overlap element to write.
__device__ void xw_hamiltonian_orthogonal(
    const DeviceOrthogonalParent &parent,
    const T *integrals,
    const DeviceDeterminant &bra,
    const DeviceDeterminant &ket,
    double enuc,
    T *h,
    T *s
) {
    // Excitation of the bra from the ket; pairs beyond a double have zero elements.
    int holes[2][2], particles[2][2], ranks[2];
    double phase;
    int total = connection_data(bra, ket, 2, holes, particles, ranks, &phase);
    *h = 0.0;
    *s = 0.0;

    if (total < 0) {
        return;
    }

    // One-electron `h^\sigma`, same-spin `\langle pq||rs\rangle` and alpha-beta `(pq|rs)`.
    const unsigned long long n[2] = {parent.na, parent.nb};
    const T *one[2] = {integrals + parent.ha, integrals + parent.hb};
    const T *same[2] = {integrals + parent.aa, integrals + parent.bb};
    const T *ab = integrals + parent.ab;

    // The mixed tensor has shape `na x na x nb x nb`, as in `hamiltonian.rs`.
    auto opposite = [&](int p, int q, int r, int t) {
        return ((p * parent.na + q) * parent.nb + r) * parent.nb + t;
    };

    if (total == 0) {
        // `H_xx = E_nuc + \sum_{i\sigma} h^\sigma_{ii}
        //        + \frac12 \sum_{ij\sigma} \langle ii||jj\rangle
        //        + \sum_{i \in O_\alpha, j \in O_\beta} (ii|jj)`.
        // Start from the nuclear repulsion and one-electron part.
        T value = enuc;
        for (int spin = 0; spin < 2; ++spin) {
            for_each_orbital(ket.occupation[spin], [&](int i) { value += one[spin][i * n[spin] + i]; });
        }

        // Same-spin part `\frac12 \sum_{ij\sigma} \langle ii||jj\rangle`.
        for (int spin = 0; spin < 2; ++spin) {
            for_each_orbital(ket.occupation[spin], [&](int i) {
                for_each_orbital(ket.occupation[spin], [&](int j) {
                    value += 0.5 * same[spin][idx4(n[spin], i, i, j, j)];
                });
            });
        }

        // Alpha-beta part `\sum_{i \in O_\alpha, j \in O_\beta} (ii|jj)`.
        for_each_orbital(ket.occupation[0], [&](int i) {
            for_each_orbital(ket.occupation[1], [&](int j) { value += ab[opposite(i, i, j, j)]; });
        });

        *h = value;
        *s = 1.0;
        return;
    }

    if (total == 1) {
        // `H_{a \leftarrow i} = p [h^\sigma_{ai} + \sum_{j \in O_\sigma \setminus i} (ai||jj)
        //                          + \sum_{j \in O_{\bar\sigma}} (ai|jj)]`, with the alpha-beta
        // tensor indexed alpha first.
        int spin = ranks[0] == 1 ? 0 : 1;
        int other = 1 - spin;
        int i = holes[spin][0];
        int a = particles[spin][0];

        // One-electron term and the same-spin sum over `j \neq i`.
        T value = one[spin][a * n[spin] + i];
        for_each_orbital(ket.occupation[spin], [&](int j) {
            if (j != i) {
                value += same[spin][idx4(n[spin], a, i, j, j)];
            }
        });

        // As in `hamiltonian.rs`, the stored Coulomb block orders a mixed double as
        // `(ai|jb)`. For a beta single the alpha spectator supplies `jj` and the beta
        // hole precedes the particle, giving `(jj|ia)` even for complex orbitals.
        for_each_orbital(ket.occupation[other], [&](int j) {
            value += spin == 0 ? ab[opposite(a, i, j, j)] : ab[opposite(j, j, i, a)];
        });

        *h = phase * value;
        return;
    }

    // Doubles: `p \langle ai||jb\rangle` within one spin, `p (ai|jb)` across the spins.
    if (ranks[0] == 2 || ranks[1] == 2) {
        int spin = ranks[0] == 2 ? 0 : 1;
        int i = holes[spin][0];
        int j = holes[spin][1];
        int a = particles[spin][0];
        int b = particles[spin][1];

        *h = phase * same[spin][idx4(n[spin], a, i, j, b)];
    } else {
        *h = phase * ab[opposite(particles[0][0], holes[0][0], holes[1][0], particles[1][0])];
    }
}
