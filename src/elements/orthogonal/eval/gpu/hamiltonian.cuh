// elements/orthogonal/eval/gpu/hamiltonian.cuh

#pragma once

#include "elements/orthogonal/eval/gpu/connection.cuh"

/// @brief Hamiltonian and overlap elements of one same-parent pair, the counterpart of
/// `xw_hamiltonian_orthogonal_const`.
/// @param parent Integrals of the shared parent.
/// @param integrals Row-major parent blocks at the scalar offsets in `parent`.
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
    // Measure the bra excitation from the ket. Pairs beyond a double have zero elements.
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
        // `H_{xx} = E_{\text{nuc}} + \sum_{i\sigma} h^\sigma_{ii}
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

    // Double excitations give `p \langle ai||jb\rangle` within one spin, `p (ai|jb)` across the spins.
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
