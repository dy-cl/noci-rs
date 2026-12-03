// maths/gmres/device.rs
//! `DeviceKrylov`, the GPU counterpart of `HostKrylov` in `gmres.rs`: GMRES vectors of the Krylov
//! scalar `R` resident on a GPU, with their arithmetic in cuBLAS. The Arnoldi basis is one
//! column-major `n x (restart + 1)` matrix, so both classical Gram-Schmidt passes and the solution
//! update are single matrix-vector products. Inner products and norms return their result to the
//! host, so those calls wait for the stream.

// Standard library imports.
use std::marker::PhantomData;
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{CudaSlice, CudaStream};

// Crate-root imports.
use crate::NOCIScalar;
use crate::gpu::{Blas, Device, download, upload};

// Parent/sibling imports.
use super::KrylovSpace;

/// GMRES vectors of scalar `R` on a GPU.
pub(crate) struct DeviceKrylov<R: NOCIScalar> {
    /// Stream on which every operation is issued, shared with the operator GMRES applies.
    stream: Arc<CudaStream>,
    /// cuBLAS handle bound to `stream`.
    blas: Blas,
    /// Scalar of the vectors.
    scalar: PhantomData<R>,
}

/// Arnoldi basis of one restart cycle on a GPU.
pub(crate) struct DeviceBasis<R: NOCIScalar> {
    /// Basis vectors as the columns of a column-major `n x capacity` matrix.
    q: CudaSlice<R::Device>,
    /// Vector length.
    n: usize,
    /// Number of basis vectors held.
    count: usize,
}

impl<R: NOCIScalar> DeviceKrylov<R> {
    /// Bind a cuBLAS handle to a GPU's stream.
    /// # Arguments:
    /// - `device`: GPU whose stream also carries the operator GMRES applies.
    /// # Returns:
    /// - `DeviceKrylov<R>`: The vector space.
    pub(crate) fn new(device: &Device) -> Self {
        Self {
            stream: device.stream.clone(),
            blas: Blas::new(&device.stream),
            scalar: PhantomData,
        }
    }

    /// Copy a host vector to the GPU.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Host vector.
    /// # Returns:
    /// - `CudaSlice<R::Device>`: The vector on the GPU.
    /// # Panics
    /// - If the GPU operation fails.
    pub(crate) fn upload(
        &self,
        v: &[R],
    ) -> CudaSlice<R::Device> {
        upload(&self.stream, v).expect("failed to copy a vector to the GPU")
    }

    /// Copy a vector back to the host.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Vector on the GPU.
    /// # Returns:
    /// - `Vec<R>`: The vector on the host.
    /// # Panics
    /// - If the GPU operation fails.
    pub(crate) fn download(
        &self,
        v: &CudaSlice<R::Device>,
    ) -> Vec<R> {
        download(&self.stream, v).expect("failed to copy a vector from the GPU")
    }

    /// Unconjugated product `x^T y`, the `dot` of the host's projections and preconditioner.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `x`: Left vector.
    /// - `y`: Right vector.
    /// # Returns:
    /// - `R`: Product `\sum_i x_i y_i`.
    pub(crate) fn dot(
        &self,
        x: &CudaSlice<R::Device>,
        y: &CudaSlice<R::Device>,
    ) -> R {
        self.blas.dot(x, y, x.len(), false)
    }

    /// Elementwise product `d \odot v`, a diagonal matrix applied to a vector.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `d`: Diagonal.
    /// - `v`: Vector.
    /// # Returns:
    /// - `CudaSlice<R::Device>`: The product.
    pub(crate) fn multiply(
        &self,
        d: &CudaSlice<R::Device>,
        v: &CudaSlice<R::Device>,
    ) -> CudaSlice<R::Device> {
        // `y_i = d_i v_i` as the diagonal matrix product `y = \mathrm{diag}(d) v`.
        let n = v.len();
        let mut y = self.zeros(n);
        self.blas.dgmm::<R>(d, v, &mut y, n);

        y
    }
}

impl<R: NOCIScalar> KrylovSpace<R> for DeviceKrylov<R> {
    type Vector = CudaSlice<R::Device>;
    type Basis = DeviceBasis<R>;

    /// Zero vector.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `n`: Vector length.
    /// # Returns:
    /// - `CudaSlice<R::Device>`: Zero vector of length `n`.
    /// # Panics
    /// - If the GPU operation fails.
    fn zeros(
        &self,
        n: usize,
    ) -> CudaSlice<R::Device> {
        self.stream
            .alloc_zeros(n)
            .expect("failed to allocate a GPU vector")
    }

    /// Length of a vector.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Vector.
    /// # Returns:
    /// - `usize`: Number of entries of `v`.
    fn length(
        &self,
        v: &CudaSlice<R::Device>,
    ) -> usize {
        v.len()
    }

    /// Copy of a vector.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Vector to copy.
    /// # Returns:
    /// - `CudaSlice<R::Device>`: Independent copy of `v`.
    /// # Panics
    /// - If the GPU operation fails.
    fn copy(
        &self,
        v: &CudaSlice<R::Device>,
    ) -> CudaSlice<R::Device> {
        self.stream
            .clone_dtod(v)
            .expect("failed to copy a GPU vector")
    }

    /// Conjugated inner product `x^\dagger y` by cuBLAS, which waits for the stream.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `x`: Left vector.
    /// - `y`: Right vector.
    /// # Returns:
    /// - `R`: Inner product `x^\dagger y`.
    fn inner_product(
        &self,
        x: &CudaSlice<R::Device>,
        y: &CudaSlice<R::Device>,
    ) -> R {
        self.blas.dot(x, y, x.len(), true)
    }

    /// Euclidean norm by cuBLAS, which waits for the stream.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Vector to norm.
    /// # Returns:
    /// - `f64`: Euclidean norm of `v`.
    fn vector_norm(
        &self,
        v: &CudaSlice<R::Device>,
    ) -> f64 {
        self.blas.nrm2::<R>(v, v.len())
    }

    /// Scale a vector in place, `v \leftarrow a v`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `a`: Scale factor.
    /// - `v`: Vector to scale.
    /// # Returns:
    /// - `()`: Scales `v` in place.
    fn scale(
        &self,
        a: R,
        v: &mut CudaSlice<R::Device>,
    ) {
        let n = v.len();
        self.blas.scal(a, v, n);
    }

    /// Add a scaled vector in place, `y \leftarrow y + a x`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `a`: Scale factor.
    /// - `x`: Vector to add.
    /// - `y`: Vector to update.
    /// # Returns:
    /// - `()`: Updates `y` in place.
    fn scaled_add(
        &self,
        a: R,
        x: &CudaSlice<R::Device>,
        y: &mut CudaSlice<R::Device>,
    ) {
        self.blas.axpy(a, x, y, x.len());
    }

    /// Start the Arnoldi basis of a restart cycle with `q_0 = r / \beta`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `r`: Residual at the start of the cycle.
    /// - `beta`: Norm of `r`.
    /// - `capacity`: Largest number of basis vectors the cycle can hold.
    /// # Returns:
    /// - `DeviceBasis<R>`: Basis holding `q_0`.
    fn basis(
        &self,
        r: &CudaSlice<R::Device>,
        beta: f64,
        capacity: usize,
    ) -> DeviceBasis<R> {
        // Reserve every column of the cycle up front, an `n x capacity` matrix `Q`.
        let n = r.len();
        let mut q = DeviceBasis {
            q: self.zeros(n * capacity),
            n,
            count: 0,
        };

        // `q_0 = r / \beta` is the first column.
        self.extend(&mut q, self.copy(r), beta);

        q
    }

    /// Normalise an orthogonalised Arnoldi vector and append it to the basis,
    /// `q_{k+1} = w / \lVert w\rVert`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `q`: Arnoldi basis.
    /// - `w`: Orthogonalised Arnoldi vector.
    /// - `norm`: Norm of `w`.
    /// # Returns:
    /// - `()`: Appends `q_{k+1}` to `q`.
    /// # Panics
    /// - If the GPU operation fails.
    fn extend(
        &self,
        q: &mut DeviceBasis<R>,
        w: CudaSlice<R::Device>,
        norm: f64,
    ) {
        // Copy `w` into the next free column and scale it there by `1 / \lVert w\rVert`.
        let (n, k) = (q.n, q.count);
        let mut column = q.q.slice_mut(k * n..(k + 1) * n);
        self.stream
            .memcpy_dtod(&w, &mut column)
            .expect("failed to copy a GPU basis vector");
        self.blas.scal(R::from_real(1.0 / norm), &mut column, n);

        q.count += 1;
    }

    /// Apply the right preconditioner to one basis vector, `z_k = M^{-1} q_k`, from a copy of the
    /// basis column.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `q`: Arnoldi basis.
    /// - `k`: Index of the basis vector.
    /// - `precondition`: Right preconditioner `M^{-1}`.
    /// # Returns:
    /// - `CudaSlice<R::Device>`: Preconditioned vector `z_k`.
    /// # Panics
    /// - If the GPU operation fails.
    fn precondition<P>(
        &self,
        q: &DeviceBasis<R>,
        k: usize,
        precondition: &P,
    ) -> CudaSlice<R::Device>
    where
        P: Fn(&CudaSlice<R::Device>) -> CudaSlice<R::Device>,
    {
        let column = self
            .stream
            .clone_dtod(&q.q.slice(k * q.n..(k + 1) * q.n))
            .expect("failed to copy a GPU basis vector");

        precondition(&column)
    }

    /// Orthogonalise an Arnoldi vector against the first `k + 1` basis vectors by classical
    /// Gram-Schmidt applied twice, `h = Q^\dagger w`, `w \leftarrow w - Q h`; each pass is two
    /// matrix-vector products over the leading basis columns.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `q`: Arnoldi basis.
    /// - `w`: Arnoldi vector to orthogonalise in place.
    /// - `k`: Current Arnoldi iteration in the restart cycle.
    /// # Returns:
    /// - `Vec<R>`: Hessenberg column `h_{jk}`, `j \le k`, the sum of both passes.
    fn orthogonalise(
        &self,
        q: &DeviceBasis<R>,
        w: &mut CudaSlice<R::Device>,
        k: usize,
    ) -> Vec<R> {
        let (n, m) = (q.n, k + 1);
        let (zero, one) = (R::from_real(0.0), R::from_real(1.0));

        // The Hessenberg column summed over both passes, and one pass's projections.
        let mut h = vec![zero; m];
        let mut pass = self.zeros(m);

        for _ in 0..2 {
            // `h = Q^\dagger w`, then `w \leftarrow w - Q h`.
            self.blas
                .gemv(true, (n, m), (one, zero), &q.q, &*w, &mut pass);
            self.blas.gemv(false, (n, m), (-one, one), &q.q, &pass, w);

            // Accumulate this pass on the host, `h \leftarrow h + h^{\text{pass}}`.
            for (hj, pj) in h.iter_mut().zip(self.download(&pass)) {
                *hj += pj;
            }
        }

        h
    }

    /// Combine basis vectors, `u = \sum_j y_j q_j` in one matrix-vector product.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `q`: Arnoldi basis.
    /// - `y`: Expansion coefficients, one per leading basis vector.
    /// - `n`: Vector length.
    /// # Returns:
    /// - `CudaSlice<R::Device>`: Combination `u`.
    /// # Panics
    /// - If the GPU operation fails.
    fn combine(
        &self,
        q: &DeviceBasis<R>,
        y: &[R],
        n: usize,
    ) -> CudaSlice<R::Device> {
        let coefficients = self.upload(y);
        let mut u = self.zeros(n);

        // `u = Q y` over the leading `len(y)` columns of the basis.
        let (zero, one) = (R::from_real(0.0), R::from_real(1.0));
        self.blas.gemv(
            false,
            (n, y.len()),
            (one, zero),
            &q.q,
            &coefficients,
            &mut u,
        );

        u
    }
}
