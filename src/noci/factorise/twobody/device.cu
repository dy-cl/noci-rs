// noci/factorise/twobody/device.cu
// Pack and gather the three matrices of one cross-parent coupling projection.

#include "gpu/scalar.cuh"
#include "noci/factorise/onebody/device.cuh"

/// @brief Pack the same-parent actions into successive zero-padded `W_{s_1 s_2}` matrices.
/// The source action has already checked uniqueness of each spin-string pair.
/// @param entries Source entries sorted by spin labels and determinant.
/// @param n Number of source entries.
/// @param first First spin, zero for alpha and one for beta.
/// @param s1 Number of first-spin source strings.
/// @param s2 Number of second-spin source strings.
/// @param h Hamiltonian action in the source frame.
/// @param c Coefficients in the source frame.
/// @param f Fock action in the source frame.
/// @param w Zeroed batch of three row-major source matrices.
extern "C" __global__ void pack_couplings_device(
    const DeviceFactorEntry *entries, Index n, Index first, Index s1, Index s2,
    const T *h, const T *c, const T *f, T *w
) {
    const Index k = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const auto &e = entries[k];
    const Index pos = e.spin[first] * s2 + e.spin[1 - first];
    w[pos] = h[e.det];
    w[pos + s1 * s2] = c[e.det];
    w[pos + 2 * s1 * s2] = f[e.det];
}

/// @brief Gather `A W B^T` only at requested determinants, accumulating in global vector order.
/// @param entries Requested target spin labels and determinant indices.
/// @param n Number of target entries.
/// @param first First spin, zero for alpha and one for beta.
/// @param t1 Number of first-spin target strings.
/// @param t2 Number of second-spin target strings.
/// @param y Batch of three row-major target matrices.
/// @param h Accumulated Hamiltonian action.
/// @param c Accumulated overlap action.
/// @param f Accumulated Fock action.
extern "C" __global__ void unpack_couplings_device(
    const DeviceFactorEntry *entries, Index n, Index first, Index t1, Index t2,
    const T *y, T *h, T *c, T *f
) {
    const Index k = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const auto &e = entries[k];
    const Index pos = e.spin[first] * t2 + e.spin[1 - first];
    h[e.det] += y[pos];
    c[e.det] += y[pos + t1 * t2];
    f[e.det] += y[pos + 2 * t1 * t2];
}
