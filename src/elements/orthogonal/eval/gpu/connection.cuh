// elements/orthogonal/eval/gpu/connection.cuh

#pragma once

#include "determinant/gpu/state.cuh"
#include "maths/gpu/wick.cuh"

/// @brief Offsets of one parent's integrals, laid out as `DeviceOrthogonalParent` in
/// `orthogonal/gpu/integrals.rs`.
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
/// @param holes Ascending hole labels in `[spin, excitation]` order, at most two per spin.
/// @param particles Ascending particle labels in the same order as `holes`.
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

        // A nonzero element conserves each spin count and lies within the operator rank.
        int nhole = ones(hole, holes[spin], 2);
        int nparticle = ones(particle, particles[spin], 2);
        total += nhole;

        if (nhole != nparticle || total > rank) {
            return -1;
        }

        // Record this spin's rank and its phase `a^\dagger_{\text{particles}} a_{\text{holes}}` on the ket.
        ranks[spin] = nhole;
        *phase *= excitation_phase_bits(
            ket.occupation[spin], holes[spin], nhole, particles[spin], nparticle);
    }

    return total;
}
