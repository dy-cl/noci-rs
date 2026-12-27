// gpu/blas.rs
//! `Blas` binds a cuBLAS handle to one stream. Each routine uses `NOCIScalar::LANES` to select
//! the `D` routine for `f64` or the `Z` routine for `Complex64` and passes its scalars in their GPU
//! layout `NOCIScalar::Device`. Matrices are column-major, as cuBLAS reads them, except in
//! `product` and `gemm`, which take row-major matrices as the host's products do. Inner products
//! and norms return their result to the host, so those calls wait for the stream. Every routine
//! panics with the cuBLAS error if cuBLAS fails.

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use cudarc::cublas::CudaBlas;
use cudarc::cublas::sys::{self, cublasOperation_t, cublasSideMode_t};
use cudarc::driver::{CudaStream, DevicePtr, DevicePtrMut};

// Crate-root imports.
use crate::NOCIScalar;

/// A cuBLAS handle bound to one stream.
pub(crate) struct Blas {
    /// Handle bound to `stream`.
    blas: CudaBlas,
    /// Stream every routine is issued on.
    stream: Arc<CudaStream>,
}

impl Blas {
    /// Bind a cuBLAS handle to a stream.
    /// # Arguments:
    /// - `stream`: Stream to issue the routines on.
    /// # Returns:
    /// - `Blas`: The handle.
    /// # Panics
    /// - If cuBLAS cannot start.
    pub(crate) fn new(stream: &Arc<CudaStream>) -> Self {
        Self {
            blas: CudaBlas::new(stream.clone())
                .unwrap_or_else(|e| panic!("failed to start cuBLAS: {e}")),
            stream: stream.clone(),
        }
    }

    /// Inner product `x^T y`, or `x^\dagger y` when `conjugate` holds, of two vectors of length
    /// `n`.
    /// # Arguments:
    /// - `self`: cuBLAS handle.
    /// - `x`: First vector.
    /// - `y`: Second vector.
    /// - `n`: Vector length.
    /// - `conjugate`: Whether `x` is conjugated.
    /// # Returns:
    /// - `S`: The inner product.
    /// # Panics
    /// - If cuBLAS fails.
    pub(crate) fn dot<S: NOCIScalar>(
        &self,
        x: &impl DevicePtr<S::Device>,
        y: &impl DevicePtr<S::Device>,
        n: usize,
        conjugate: bool,
    ) -> S {
        // Raw device pointers, held for the call by their guards `_x` and `_y`.
        let handle = *self.blas.handle();
        let (x, _x) = x.device_ptr(&self.stream);
        let (y, _y) = y.device_ptr(&self.stream);

        // Host result in the GPU layout; cuBLAS writes it before returning, waiting for the
        // stream.
        let n = n as i32;
        let mut result = S::Device::default();
        let out = &mut result as *mut S::Device;

        // `\sum_i x_i y_i` by `ddot` or `zdotu`, `\sum_i x_i^* y_i` by `zdotc`.
        let status = unsafe {
            match (S::LANES, conjugate) {
                (1, _) => sys::cublasDdot_v2(handle, n, x as _, 1, y as _, 1, out as _),
                (_, true) => sys::cublasZdotc_v2(handle, n, x as _, 1, y as _, 1, out as _),
                (_, false) => sys::cublasZdotu_v2(handle, n, x as _, 1, y as _, 1, out as _),
            }
        };
        status
            .result()
            .unwrap_or_else(|e| panic!("cuBLAS inner product failed: {e}"));

        S::from_device(result)
    }

    /// Euclidean norm of a vector of length `n`.
    /// # Arguments:
    /// - `self`: cuBLAS handle.
    /// - `x`: Vector.
    /// - `n`: Vector length.
    /// # Returns:
    /// - `f64`: The norm.
    /// # Panics
    /// - If cuBLAS fails.
    pub(crate) fn nrm2<S: NOCIScalar>(
        &self,
        x: &impl DevicePtr<S::Device>,
        n: usize,
    ) -> f64 {
        let handle = *self.blas.handle();
        let (x, _x) = x.device_ptr(&self.stream);
        let mut result = 0.0;

        // `\lVert x\rVert = (\sum_i |x_i|^2)^{1/2}`, written to the host.
        let status = unsafe {
            if S::LANES == 1 {
                sys::cublasDnrm2_v2(handle, n as i32, x as _, 1, &mut result)
            } else {
                sys::cublasDznrm2_v2(handle, n as i32, x as _, 1, &mut result)
            }
        };
        status
            .result()
            .unwrap_or_else(|e| panic!("cuBLAS norm failed: {e}"));

        result
    }

    /// Scale a vector of length `n` in place, `x \leftarrow a x`.
    /// # Arguments:
    /// - `self`: cuBLAS handle.
    /// - `a`: Scale factor.
    /// - `x`: Vector to scale.
    /// - `n`: Vector length.
    /// # Returns:
    /// - `()`: Scales `x`.
    /// # Panics
    /// - If cuBLAS fails.
    pub(crate) fn scal<S: NOCIScalar>(
        &self,
        a: S,
        x: &mut impl DevicePtrMut<S::Device>,
        n: usize,
    ) {
        let handle = *self.blas.handle();
        let (x, _x) = x.device_ptr_mut(&self.stream);

        // `a` in the GPU layout, passed by host pointer.
        let a = a.to_device();
        let a = &a as *const S::Device;

        // `x \leftarrow a x`.
        let status = unsafe {
            if S::LANES == 1 {
                sys::cublasDscal_v2(handle, n as i32, a as _, x as _, 1)
            } else {
                sys::cublasZscal_v2(handle, n as i32, a as _, x as _, 1)
            }
        };
        status
            .result()
            .unwrap_or_else(|e| panic!("cuBLAS scale failed: {e}"));
    }

    /// Add a scaled vector of length `n` in place, `y \leftarrow y + a x`.
    /// # Arguments:
    /// - `self`: cuBLAS handle.
    /// - `a`: Scale factor.
    /// - `x`: Vector to add.
    /// - `y`: Vector to update.
    /// - `n`: Vector length.
    /// # Returns:
    /// - `()`: Updates `y`.
    /// # Panics
    /// - If cuBLAS fails.
    pub(crate) fn axpy<S: NOCIScalar>(
        &self,
        a: S,
        x: &impl DevicePtr<S::Device>,
        y: &mut impl DevicePtrMut<S::Device>,
        n: usize,
    ) {
        let handle = *self.blas.handle();
        let (x, _x) = x.device_ptr(&self.stream);
        let (y, _y) = y.device_ptr_mut(&self.stream);

        // `a` in the GPU layout, passed by host pointer.
        let a = a.to_device();
        let a = &a as *const S::Device;

        // `y \leftarrow y + a x`.
        let status = unsafe {
            if S::LANES == 1 {
                sys::cublasDaxpy_v2(handle, n as i32, a as _, x as _, 1, y as _, 1)
            } else {
                sys::cublasZaxpy_v2(handle, n as i32, a as _, x as _, 1, y as _, 1)
            }
        };
        status
            .result()
            .unwrap_or_else(|e| panic!("cuBLAS scaled addition failed: {e}"));
    }

    /// Matrix-vector product `y \leftarrow \alpha A x + \beta y` of a column-major `m x n` matrix
    /// with leading dimension `m`, or with its adjoint `A^\dagger` when `adjoint` holds: the
    /// transpose for a real scalar and the conjugate transpose for a complex one.
    /// # Arguments:
    /// - `self`: cuBLAS handle.
    /// - `adjoint`: Whether `A` is replaced by its adjoint.
    /// - `dims`: `m` and `n` of `A`.
    /// - `scalars`: `\alpha` and `\beta`.
    /// - `a`: Matrix.
    /// - `x`: Vector multiplied.
    /// - `y`: Vector updated.
    /// # Returns:
    /// - `()`: Updates `y`.
    /// # Panics
    /// - If cuBLAS fails.
    pub(crate) fn gemv<S: NOCIScalar>(
        &self,
        adjoint: bool,
        dims: (usize, usize),
        scalars: (S, S),
        a: &impl DevicePtr<S::Device>,
        x: &impl DevicePtr<S::Device>,
        y: &mut impl DevicePtrMut<S::Device>,
    ) {
        // `A` as stored, or `A^T` for a real and `A^\dagger` for a complex scalar.
        let handle = *self.blas.handle();
        let (m, n) = (dims.0 as i32, dims.1 as i32);
        let op = match (adjoint, S::LANES) {
            (false, _) => cublasOperation_t::CUBLAS_OP_N,
            (true, 1) => cublasOperation_t::CUBLAS_OP_T,
            (true, _) => cublasOperation_t::CUBLAS_OP_C,
        };

        // Raw device pointers, held for the call by their guards.
        let (a, _a) = a.device_ptr(&self.stream);
        let (x, _x) = x.device_ptr(&self.stream);
        let (y, _y) = y.device_ptr_mut(&self.stream);

        // `\alpha` and `\beta` in the GPU layout, passed by host pointer.
        let (alpha, beta) = (scalars.0.to_device(), scalars.1.to_device());
        let (alpha, beta) = (&alpha as *const S::Device, &beta as *const S::Device);

        // `y \leftarrow \alpha\, op(A) x + \beta y` with leading dimension `m`.
        let status = unsafe {
            if S::LANES == 1 {
                sys::cublasDgemv_v2(
                    handle, op, m, n, alpha as _, a as _, m, x as _, 1, beta as _, y as _, 1,
                )
            } else {
                sys::cublasZgemv_v2(
                    handle, op, m, n, alpha as _, a as _, m, x as _, 1, beta as _, y as _, 1,
                )
            }
        };
        status
            .result()
            .unwrap_or_else(|e| panic!("cuBLAS matrix-vector product failed: {e}"));
    }

    /// Matrix product `C = A B` of two contiguous row-major matrices.
    /// # Arguments:
    /// - `self`: cuBLAS handle.
    /// - `a`: Left matrix of shape `m \times k`.
    /// - `b`: Right matrix of shape `k \times n`.
    /// - `shape`: Product dimensions `(m, n, k)`.
    /// - `c`: Destination of shape `m \times n`.
    /// # Returns
    /// - `()`: Overwrites `C` in row-major order.
    /// # Panics
    /// - If cuBLAS fails.
    pub(crate) fn product<S: NOCIScalar>(
        &self,
        a: &impl DevicePtr<S::Device>,
        b: &impl DevicePtr<S::Device>,
        shape: (usize, usize, usize),
        c: &mut impl DevicePtrMut<S::Device>,
    ) {
        let (_, n, k) = shape;
        self.gemm(
            (false, false),
            (shape, (k, n, n)),
            (a, b),
            (S::one(), S::zero()),
            (1, [0; 3]),
            c,
        );
    }

    /// Row-major `C = \alpha op(A) op(B) + \beta C` through column-major cuBLAS, as
    /// `C^T = op(B)^T op(A)^T`, optionally for a batch of products at fixed strides. `op` is the
    /// plain transpose, never conjugated, as the host's row-major products use it.
    /// # Arguments:
    /// - `self`: cuBLAS handle.
    /// - `trans`: Whether `A` and `B` are transposed.
    /// - `shape`: Dimensions `(m, n, k)` of the product and stored row lengths of `A`, `B` and `C`.
    /// - `operands`: `A` and `B`.
    /// - `scalars`: `\alpha` and `\beta`.
    /// - `batch`: Number of products and the strides of `A`, `B` and `C` between them.
    /// - `c`: `C`, updated in place.
    /// # Returns:
    /// - `()`: Writes `C`.
    /// # Panics
    /// - If cuBLAS fails.
    pub(crate) fn gemm<S: NOCIScalar>(
        &self,
        trans: (bool, bool),
        shape: ((usize, usize, usize), (usize, usize, usize)),
        operands: (&impl DevicePtr<S::Device>, &impl DevicePtr<S::Device>),
        scalars: (S, S),
        batch: (usize, [usize; 3]),
        c: &mut impl DevicePtrMut<S::Device>,
    ) {
        // Unpack the shapes; `op` maps a transpose flag to its cuBLAS operation.
        let handle = *self.blas.handle();
        let (ta, tb) = trans;
        let ((m, n, k), lds) = shape;
        let (lda, ldb, ldc) = (lds.0 as i32, lds.1 as i32, lds.2 as i32);
        let op = |t: bool| {
            if t {
                cublasOperation_t::CUBLAS_OP_T
            } else {
                cublasOperation_t::CUBLAS_OP_N
            }
        };

        // Raw device pointers of `A`, `B` and `C`, held for the call by their guards.
        let (a, b) = operands;
        let (count, [sa, sb, sc]) = batch;
        let (a, _a) = a.device_ptr(&self.stream);
        let (b, _b) = b.device_ptr(&self.stream);
        let (c, _c) = c.device_ptr_mut(&self.stream);

        // `\alpha` and `\beta` in the GPU layout, passed by host pointer.
        let (alpha, beta) = (scalars.0.to_device(), scalars.1.to_device());
        let (alpha, beta) = (&alpha as *const S::Device, &beta as *const S::Device);

        // `C^T = op(B)^T op(A)^T`, an `n x m` column-major product: swap the operands, their
        // operations, `m` with `n` and the strides of `A` and `B`.
        let (ta, tb) = (op(tb), op(ta));
        let (m, n, k) = (n as i32, m as i32, k as i32);
        let (sa, sb, sc, count) = (sb as i64, sa as i64, sc as i64, count as i32);

        // One product by `gemm`, or `count` of them by `gemmStridedBatched`.
        let status = unsafe {
            match (S::LANES, count) {
                (1, 1) => sys::cublasDgemm_v2(
                    handle, ta, tb, m, n, k, alpha as _, b as _, ldb, a as _, lda, beta as _,
                    c as _, ldc,
                ),
                (1, _) => sys::cublasDgemmStridedBatched(
                    handle, ta, tb, m, n, k, alpha as _, b as _, ldb, sa, a as _, lda, sb,
                    beta as _, c as _, ldc, sc, count,
                ),
                (_, 1) => sys::cublasZgemm_v2(
                    handle, ta, tb, m, n, k, alpha as _, b as _, ldb, a as _, lda, beta as _,
                    c as _, ldc,
                ),
                (_, _) => sys::cublasZgemmStridedBatched(
                    handle, ta, tb, m, n, k, alpha as _, b as _, ldb, sa, a as _, lda, sb,
                    beta as _, c as _, ldc, sc, count,
                ),
            }
        };
        status
            .result()
            .unwrap_or_else(|e| panic!("cuBLAS product failed: {e}"));
    }

    /// Diagonal matrix applied to a vector of length `n`, `y = \operatorname{diag}(d) v`.
    /// # Arguments:
    /// - `self`: cuBLAS handle.
    /// - `d`: Diagonal.
    /// - `v`: Vector.
    /// - `y`: Product to write.
    /// - `n`: Vector length.
    /// # Returns:
    /// - `()`: Writes `y`.
    /// # Panics
    /// - If cuBLAS fails.
    pub(crate) fn dgmm<S: NOCIScalar>(
        &self,
        d: &impl DevicePtr<S::Device>,
        v: &impl DevicePtr<S::Device>,
        y: &mut impl DevicePtrMut<S::Device>,
        n: usize,
    ) {
        // Raw device pointers, held for the call by their guards.
        let handle = *self.blas.handle();
        let (d, _d) = d.device_ptr(&self.stream);
        let (v, _v) = v.device_ptr(&self.stream);
        let (y, _y) = y.device_ptr_mut(&self.stream);
        let (n, side) = (n as i32, cublasSideMode_t::CUBLAS_SIDE_LEFT);

        // `diag(d) V` with `V` the `n x 1` matrix holding `v`.
        let status = unsafe {
            if S::LANES == 1 {
                sys::cublasDdgmm(handle, side, n, 1, v as _, n, d as _, 1, y as _, n)
            } else {
                sys::cublasZdgmm(handle, side, n, 1, v as _, n, d as _, 1, y as _, n)
            }
        };
        status
            .result()
            .unwrap_or_else(|e| panic!("cuBLAS diagonal product failed: {e}"));
    }
}
