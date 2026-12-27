// elements/orthogonal/eval/gpu/fock.cuh

#pragma once

#include "elements/orthogonal/eval/gpu/connection.cuh"

/// @brief Generalised-Fock and overlap elements of one same-parent pair, the counterpart of
/// `xw_fock_orthogonal_const`: the diagonal `\sum_{i\sigma} F^\sigma_{ii}` over the ket
/// occupations, or `p F^\sigma_{ai}` for a single.
/// @param parent Integrals of the shared parent.
/// @param integrals Row-major parent blocks at the scalar offsets in `parent`.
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
    // Measure the bra excitation from the ket. Pairs beyond a single have zero elements.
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
        // `F_{xx} = \sum_{i \in O_\alpha} F^\alpha_{ii} + \sum_{i \in O_\beta} F^\beta_{ii}`.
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
