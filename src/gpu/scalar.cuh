// gpu/scalar.cuh
// The scalars of the device code, the counterparts of the host's chemistry scalar `T` and Krylov
// scalar `R`, as `gpu/mod.rs` describes them. `build/build.rs` compiles every `.cu` file once per
// pairing: `dd` with both real, `dz` with `-DKRYLOV_COMPLEX`, and `zz` with `-DCHEMISTRY_COMPLEX`
// as well. A complex number is `cuda::std::complex<double>`, laid out as `DeviceComplex`. The
// helpers below give the two scalars one spelling for the operations that differ between them.

#pragma once

#include <cuda/std/complex>

/// A complex number, laid out as `DeviceComplex` in `gpu/mod.rs`.
using complex = cuda::std::complex<double>;

/// Chemistry scalar of the integrals, intermediates, factor tables and couplings.
#ifdef CHEMISTRY_COMPLEX
using T = complex;
#else
using T = double;
#endif

/// Krylov scalar of the vectors an operator acts on.
#ifdef KRYLOV_COMPLEX
using R = complex;
#else
using R = double;
#endif

/// @brief `a b + c`, fused for real scalars.
/// @param a First factor.
/// @param b Second factor.
/// @param c Addend.
/// @return The sum.
__device__ inline double multiply_add(double a, double b, double c) {
    return fma(a, b, c);
}

/// @brief `a b + c` with complex factors.
/// @param a First factor.
/// @param b Second factor.
/// @param c Addend.
/// @return The sum.
__device__ inline complex multiply_add(complex a, complex b, complex c) {
    return a * b + c;
}

/// @brief `a b + c` with a real first factor.
/// @param a First factor.
/// @param b Second factor.
/// @param c Addend.
/// @return The sum.
__device__ inline complex multiply_add(double a, complex b, complex c) {
    return a * b + c;
}

/// @brief `a b + c` with a real second factor.
/// @param a First factor.
/// @param b Second factor.
/// @param c Addend.
/// @return The sum.
__device__ inline complex multiply_add(complex a, double b, complex c) {
    return a * b + c;
}

/// @brief Complex conjugate of a real number, the number itself.
/// @param x Number.
/// @return `x`.
__device__ inline double conjugate(double x) {
    return x;
}

/// @brief Complex conjugate.
/// @param x Number.
/// @return `x^*`.
__device__ inline complex conjugate(complex x) {
    return cuda::std::conj(x);
}

/// @brief Magnitude of a real number, the counterpart of `abs` on the host.
/// @param x Number.
/// @return `|x|`.
__device__ inline double magnitude(double x) {
    return fabs(x);
}

/// @brief Magnitude of a complex number, the counterpart of `abs` on the host.
/// @param x Number.
/// @return `|x|`.
__device__ inline double magnitude(complex x) {
    return cuda::std::abs(x);
}

/// @brief The value of a lane `offset` lanes further along the warp, for every lane of the warp.
/// @param value This lane's value.
/// @param offset Lanes to look ahead.
/// @return The value of lane `lane + offset`.
__device__ inline double shuffle_down(double value, int offset) {
    // The full mask synchronises all 32 lanes. Each reads its neighbour's register directly,
    // keeping its own value when the requested neighbour lies outside the warp.
    return __shfl_down_sync(0xffffffff, value, offset);
}

/// @brief The complex value of a lane `offset` lanes further along the warp, one part at a time.
/// @param value This lane's value.
/// @param offset Lanes to look ahead.
/// @return The value of lane `lane + offset`.
__device__ inline complex shuffle_down(complex value, int offset) {
    // Shuffle both components from the same lane using the full-warp exchange above.
    return complex(shuffle_down(value.real(), offset), shuffle_down(value.imag(), offset));
}

/// @brief Sum a block's values in a fixed order. All threads must participate.
/// @tparam Scalar Chemistry scalar `T` for matrix rows or Krylov scalar `R` for products.
/// @param value This thread's value.
/// @param shared One shared entry per warp.
/// @return The sum in thread zero.
template <typename Scalar>
__device__ inline Scalar block_sum(Scalar value, Scalar *shared) {
    // Lane zero in each warp writes its partial sum.
    int lane = threadIdx.x % WARP;
    int warp = threadIdx.x / WARP;
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        value += shuffle_down(value, offset);
    }
    if (lane == 0) {
        shared[warp] = value;
    }
    __syncthreads();

    // Warp zero reduces the partial sums. Every lane participates in each shuffle.
    if (warp == 0) {
        value = lane < THREADS / WARP ? shared[lane] : Scalar(0.0);
        for (int offset = WARP / 2; offset > 0; offset /= 2) {
            value += shuffle_down(value, offset);
        }
    }

    // A grid-stride loop may reuse the same shared entries on the next iteration.
    __syncthreads();
    return value;
}

/// Number of chemistry-scalar planes of a Krylov vector. A pipeline in the chemistry scalar that
/// is linear in its input takes a complex vector over real chemistry as its real and imaginary
/// parts in turn.
#if defined(KRYLOV_COMPLEX) && !defined(CHEMISTRY_COMPLEX)
#define PLANES 2
#else
#define PLANES 1
#endif

/// @brief Plane `p` of a Krylov scalar in the chemistry scalar: its real or imaginary part over
/// real chemistry, and the scalar itself when the two scalars agree.
/// @param x Krylov scalar.
/// @param p Plane, below `PLANES`.
/// @return The plane.
__device__ inline T plane(R x, int p) {
#if PLANES == 2
    return p == 0 ? x.real() : x.imag();
#else
    return x;
#endif
}
