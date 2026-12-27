// elements/nonorthogonalwicks/eval/gpu/prepare.cuh

#pragma once

#include "determinant/gpu/state.cuh"
#include "elements/nonorthogonalwicks/gpu/types.cuh"

/// @brief Contraction labels of one spin, the counterpart of `construct_determinant_indices`.
/// Holes are the reference orbitals below `N_occ` a spin string leaves empty and particles the
/// orbitals from `N_occ` it fills, both ascending.
/// @tparam Labels Label array: registers for the fixed ranks, interleaved scratch otherwise.
/// @param spin Same-spin intermediates of the combination.
/// @param bra Bra spin-string occupation, excited from reference `x`.
/// @param ket Ket spin-string occupation, excited from reference `w`.
/// @param rows Row labels `r_\eta` to write.
/// @param cols Column labels `c_z` to write.
/// @return The order `L = R_x + R_w`.
template <typename Labels>
__device__ int construct_determinant_indices(
    const DeviceWicksSpin &spin,
    const unsigned long long *bra,
    const unsigned long long *ket,
    Labels rows,
    Labels cols
) {
    // Orbital spaces of the frame; ket rows follow the `N_virt` bra virtual rows.
    int nmo = (int)spin.nmo;
    int nocc = (int)spin.nocc;
    int nvirt = nmo - nocc;

    // Bra pairs `(r_k, c_k) = (a_k - N_occ, i_k)`.
    int rx = 0;
    int ax = 0;
    for (int p = 0; p < nmo; ++p) {
        bool filled = (bra[p >> 6] >> (p & 63)) & 1;
        if (p < nocc && !filled) {
            cols[rx++] = p;
        } else if (p >= nocc && filled) {
            rows[ax++] = p - nocc;
        }
    }

    // Ket pairs `(r_{R_x + k}, c_{R_x + k}) = (N_virt + j_k, b_k)`.
    int rw = 0;
    int bw = 0;
    for (int p = 0; p < nmo; ++p) {
        bool filled = (ket[p >> 6] >> (p & 63)) & 1;
        if (p < nocc && !filled) {
            rows[rx + rw++] = nvirt + p;
        } else if (p >= nocc && filled) {
            cols[rx + bw++] = p;
        }
    }

    return rx + rw;
}
