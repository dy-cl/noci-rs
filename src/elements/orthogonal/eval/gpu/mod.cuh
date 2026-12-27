// elements/orthogonal/eval/gpu/mod.cuh
// Device counterparts of the orthogonal Slater-Condon evaluators in `fock.rs` and `hamiltonian.rs`
// with the connection of `connection_data` in `pairs.rs`, one same-parent determinant pair per
// thread in an orthonormal frame. They read the integrals that `DeviceOrthogonal` in
// `orthogonal/gpu/integrals.rs` copies. The bra is measured from the ket, so the ket occupations are the
// source of every sum over occupied orbitals. Integrals and elements are in the chemistry scalar
// `T`; phases are real.

#pragma once

#include "elements/orthogonal/eval/gpu/fock.cuh"
#include "elements/orthogonal/eval/gpu/hamiltonian.cuh"
