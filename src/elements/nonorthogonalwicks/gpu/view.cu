// elements/nonorthogonalwicks/gpu/view.cu
#include "gpu/scalar.cuh"

/// @brief Extend a contraction matrix into the AO basis as in `extend_rdm_d`.
/// A single launch writes the diagonal blocks and forms both cross terms directly in their
/// final positions. All four input matrices use row-major storage.
/// @param d Compact contraction `D` of shape `[nmo,nmo]` in contraction determinant order.
/// @param ao AO contraction `D_{\text{AO}}` of shape `[nao,nao]`.
/// @param row Row coefficients `C_{\text{row}} = (V_x,O_w)` of shape `[nao,nmo]`.
/// @param col Column coefficients `C_{\text{col}} = (O_x,V_w)` of shape `[nao,nmo]`.
/// @param nmo Dimension of the compact block.
/// @param nao Number of AOs.
/// @param out Row-major square matrix of dimension `nmo + nao`, with the compact basis first.
extern "C" __global__ void extend_rdm_d_device(
    const T *d, const T *ao, const T *row, const T *col, unsigned nmo, unsigned nao, T *out
) {
    const unsigned n = nmo + nao;
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * n) return;

    // The original contractions occupy the two diagonal blocks.
    const unsigned i = t / n, j = t % n;
    if (i < nmo && j < nmo) {
        out[t] = d[i * nmo + j];
    } else if (i >= nmo && j >= nmo) {
        out[t] = ao[(i - nmo) * nao + (j - nmo)];
    } else {
        // The lower left block is `D_{\text{AO}} C_{\text{col}}`. Only the upper right
        // block `C_{\text{row}}^\dagger D_{\text{AO}}` conjugates an orbital coefficient.
        T value = T(0.);

        if (i >= nmo) {
            for (unsigned k = 0; k < nao; ++k)
                value = multiply_add(ao[(i - nmo) * nao + k], col[k * nmo + j], value);
        } else {
            for (unsigned k = 0; k < nao; ++k)
                value = multiply_add(conjugate(row[k * nmo + i]), ao[k * nao + (j - nmo)], value);
        }

        out[t] = value;
    }
}
