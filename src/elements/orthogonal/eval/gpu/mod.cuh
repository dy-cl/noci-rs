// elements/orthogonal/eval/gpu/mod.cuh
// Each thread evaluates one same-parent determinant pair in an orthonormal frame.
// As in `eval/cpu/fock.rs` and `eval/cpu/hamiltonian.rs`, measure the bra from the ket
// and sum over occupied orbitals of the ket. The connection follows `cpu/pairs.rs`.
//
// `DeviceOrthogonal` in `orthogonal/gpu/integrals.rs` supplies the parent integrals.
// Integrals and matrix elements use the chemistry scalar `T`. Fermionic phases are real.

#pragma once

#include "elements/orthogonal/eval/gpu/fock.cuh"
#include "elements/orthogonal/eval/gpu/hamiltonian.cuh"
