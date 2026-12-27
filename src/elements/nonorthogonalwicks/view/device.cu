// elements/nonorthogonalwicks/view/device.cu
#include "gpu/scalar.cuh"

/// @brief Extend a contraction matrix into the AO basis as in `extend_rdm_d`.
/// @param d Compact contraction in the occupied/virtual ordering.
/// @param ao Contraction in the AO basis.
/// @param row Orbital coefficients of the compact rows.
/// @param col Orbital coefficients of the compact columns.
/// @param nmo Dimension of the compact block.
/// @param nao Number of AOs.
/// @param out Extended contraction, row-major.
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
        // Assemble the two cross blocks in place, without allocating or copying
        // the individual products `D_AO C_col` and `C_row^\dagger D_AO`.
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
