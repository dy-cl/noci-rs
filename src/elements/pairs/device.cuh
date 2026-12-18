// elements/pairs/device.cuh
// Device counterpart of `route` in `pairs.rs`: the engine that evaluates one determinant pair.
// The GPU has no generalised Slater-Condon engine, so a pair is zero, orthogonal or Wick, exactly
// as the host routes it when Wick intermediates are available.

#pragma once

#include "determinant/state/device.cuh"

/// @brief Engine for one determinant pair, the counterpart of `Route`.
enum Route {
    /// Pair with a zero element.
    RouteZero,
    /// Same-parent pair of an orthonormal parent, evaluated by the orthogonal rules.
    RouteOrthogonal,
    /// Pair evaluated by the extended nonorthogonal Wick theorem.
    RouteWicks,
};

/// @brief Choose the engine of one determinant pair, the counterpart of `route`. An operator of
/// rank `R` cannot connect determinants of one frame that differ by more than `R` excitations,
/// `2R` occupation bits.
/// @param bra Bra determinant.
/// @param ket Ket determinant.
/// @param rank Operator rank, one for the Fock operator and two for the Hamiltonian.
/// @param orthonormal Whether the bra's parent is orthonormal for the operator.
/// @return The engine.
__device__ Route route(
    const DeviceDeterminant &bra, const DeviceDeterminant &ket, int rank, bool orthonormal
) {
    // Determinants of different parents share no orthonormal frame.
    if (bra.parent != ket.parent) {
        return RouteWicks;
    }

    // Count the occupation bits in which bra and ket differ, over both spins.
    int differing = 0;
    for (int s = 0; s < 2; ++s) {
        for (int k = 0; k < WORDS; ++k) {
            differing += __popcll(bra.occupation[s][k] ^ ket.occupation[s][k]);
        }
    }

    // More than `2R` differing bits is beyond the reach of a rank-`R` operator.
    if (differing > 2 * rank) {
        return RouteZero;
    }

    return orthonormal ? RouteOrthogonal : RouteWicks;
}
