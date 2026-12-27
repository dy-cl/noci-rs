// gpu/reduction.cuh

#pragma once

#include "gpu/scalar.cuh"

/// @brief Sum the private vectors of a Hermitian matrix-vector product in a fixed order.
/// @param partial Block or tile contributions in `[part,candidate]` order.
/// @param n Number of candidates.
/// @param count Number of independent vectors owned by this MPI rank.
/// @param y Rank-local product before the MPI reduction.
extern "C" __global__ void sum_partial_vectors(
    const R *partial, unsigned long long n, unsigned int count, R *y
) {
    const auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // One writer per candidate keeps the addition order independent of scheduling.
    R sum = 0.0;
    for (unsigned int k = 0; k < count; ++k) {
        sum += partial[k * n + i];
    }

    y[i] = sum;
}
