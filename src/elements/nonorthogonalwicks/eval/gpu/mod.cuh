// elements/nonorthogonalwicks/eval/gpu/mod.cuh
// Device counterparts of the Wick evaluators of `onebody.rs`, `hamiltonian.rs`, `rdm.rs`,
// `batch.rs` and `helpers.rs`, one determinant pair or spin-string pair per thread, with the same
// two tiers as the host:
//
// - fixed-rank templates on the contraction orders, their matrices in registers:
//   `xw_onebody_m0_const` and `xw_onebody_m_const` for `OneBodyFactor::packed` and `packed_m`, and
//   `xw_hamiltonian_overlap_m0_const` and `xw_hamiltonian_overlap_m_const`, chosen by
//   `dispatch_spin_ranks` and `dispatch_hamiltonian_ranks` within the ranks the host compiles,
//   `R_x, R_w \le` `MAXEXCIT` per spin and `R_{x\alpha} + R_{x\beta}, R_{w\alpha} + R_{w\beta} \le`
//   `MAXEXCIT` for the Hamiltonian, and `xw_rdmk_same_m0_const` and `xw_rdmk_same_m_const` for
//   the transition densities, chosen by `dispatch_rdm_ranks`;
// - generic evaluators of run-time order beyond those ranks, `xw_onebody_m0_gen`, `xw_onebody_gen`,
//   `xw_hamiltonian_overlap_m0_gen`, `xw_hamiltonian_overlap_gen`, `xw_rdmk_same_m0_gen` and
//   `xw_rdmk_same_gen`, their matrices in the per-thread `WickScratch`.
//
// `xw_spin_factor` and `xw_hamiltonian_overlap` are the entry points. They read the intermediates
// that `DeviceWicks` in `gpu/view.rs` copies, the determinants and spin strings of
// `determinant/gpu/state.cuh`, and the determinants and cofactors of `maths/gpu/wick.cuh`.
//
// For bra and ket excitations of one spin with ranks `R_x` and `R_w`, `L = R_x + R_w` contraction
// labels are `(r_k, c_k) = (a_k - N_occ, i_k)` for the bra and `(N_virt + j_k, b_k)` for the ket,
// read from the occupations. The contraction matrix of a distribution `\{m_z\}` has
// `D_{\eta z} = X^{(m_z)}_{r_\eta c_z}` for `\eta \ge z` and `Y^{(m_z)}_{r_\eta c_z}` otherwise;
// its distributions put the `m` zero-overlap orbital pairs on the operator contractions and
// columns, `m_i \in \{0, 1\}`.

#pragma once

#include "elements/nonorthogonalwicks/eval/gpu/batch.cuh"
#include "elements/nonorthogonalwicks/eval/gpu/hamiltonian.cuh"
#include "elements/nonorthogonalwicks/eval/gpu/overlap.cuh"
#include "elements/nonorthogonalwicks/eval/gpu/rdm.cuh"
