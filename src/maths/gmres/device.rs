// maths/gmres/device.rs
//! `DeviceKrylov`, the GPU counterpart of `HostKrylov` in `gmres.rs`: GMRES vectors of the Krylov
//! scalar `R` resident on a GPU, with their arithmetic in cuBLAS. The Arnoldi basis is one
//! column-major `n_{\text{local}} \times (m + 1)` matrix. Both Gram-Schmidt passes and the solution
//! update are single matrix-vector products. Inner products and norms return their result to the
//! host, so those calls wait for the stream. With multiple GPUs, each rank owns a contiguous
//! block of every column. Only the direction and the combined update are gathered.

// Standard library imports.
use std::any::TypeId;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{CudaSlice, CudaStream, CudaView};
use mpi::collective::{CommunicatorCollectives, Root, SystemOperation};
use mpi::topology::Communicator;
use ndarray::Array2;

// Crate-root imports.
use crate::NOCIScalar;
use crate::gpu::{Blas, Device, DeviceComplex, download, upload};
use crate::mpiutils::DistributedRows;

// Parent/sibling imports.
use super::{CHUNK, KrylovSpace, RestartSpace};

/// GMRES vectors of scalar `R` on a GPU.
pub(crate) struct DeviceKrylov<R: NOCIScalar> {
    /// Stream on which every operation is issued, shared with the operator GMRES applies.
    stream: Arc<CudaStream>,
    /// cuBLAS handle bound to `stream`.
    pub(in crate::maths) blas: Blas,
    /// Row ownership agreed by all ranks, absent for a replicated basis.
    rows: Option<DistributedRows>,
    /// Scalar of the vectors.
    scalar: PhantomData<R>,
}

/// Arnoldi basis of one restart cycle on a GPU.
pub(crate) struct DeviceBasis<R: NOCIScalar> {
    /// Basis vectors as the columns of a column-major `n x capacity` matrix.
    q: CudaSlice<R::Device>,
    /// Number of rows on this GPU.
    n: usize,
    /// Number of basis vectors held.
    count: usize,
}

impl<R: NOCIScalar> DeviceKrylov<R> {
    /// Bind a cuBLAS handle to a GPU's stream.
    /// # Arguments:
    /// - `device`: GPU whose stream also carries the operator GMRES applies.
    /// - `rows`: Local rows and communicator of a distributed solve, if any.
    /// # Returns:
    /// - `DeviceKrylov<R>`: The vector space.
    pub(crate) fn new(
        device: &Device,
        rows: Option<DistributedRows>,
    ) -> Self {
        Self {
            stream: device.stream.clone(),
            blas: Blas::new(&device.stream),
            rows,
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

    /// Stage a device vector directly in the real lanes used by MPI.
    /// # Arguments:
    /// - `self`: GPU vector space.
    /// - `v`: Device vector or basis column.
    /// # Returns:
    /// - `Vec<f64>`: Contiguous real values or interleaved real and imaginary parts.
    /// # Panics
    /// - If the layout is unsupported or the device transfer fails.
    fn read_lanes(
        &self,
        v: CudaView<'_, R::Device>,
    ) -> Vec<f64> {
        // SAFETY: the checked layouts contain exactly one or two aligned doubles with no padding.
        let view = device_lanes::<R>(v.len())
            .and_then(|len| unsafe { v.transmute::<f64>(len) })
            .expect("invalid GPU layout");
        self.stream
            .clone_dtoh(&view)
            .expect("failed to download MPI vector")
    }

    /// Copy a collective's result into the device vector without repacking it on the host.
    /// # Arguments:
    /// - `self`: GPU vector space.
    /// - `values`: MPI result, in real lanes.
    /// - `v`: Device vector to overwrite.
    /// # Returns:
    /// - `()`: Overwrites every entry of `v`.
    /// # Panics
    /// - If the lengths or layouts disagree or the device transfer fails.
    fn write_lanes(
        &self,
        values: &[f64],
        v: &mut CudaSlice<R::Device>,
    ) {
        // SAFETY: only a full vector of the checked real or complex layout is writable.
        let mut view = device_lanes::<R>(v.len())
            .filter(|&len| len == values.len())
            .and_then(|len| unsafe { v.transmute_mut::<f64>(len) })
            .expect("invalid GPU layout");
        self.stream
            .memcpy_htod(values, &mut view)
            .expect("failed to upload MPI vector");
    }

    /// Synchronise a replicated direction before applying disjoint matrix rows.
    /// # Arguments:
    /// - `self`: GPU vector space.
    /// - `rows`: Ranks sharing the product.
    /// - `v`: Direction on rank zero, overwritten on all other ranks.
    /// # Returns:
    /// - `()`: Every device holds the same vector.
    pub(in crate::maths) fn broadcast(
        &self,
        rows: &DistributedRows,
        v: &mut CudaSlice<R::Device>,
    ) {
        let root = rows.world.process_at_rank(0);
        if rows.world.rank() == 0 {
            root.broadcast_into(&mut self.read_lanes(v.as_view())[..]);
        } else {
            let mut values = vec![0.0; v.len() * R::LANES];
            root.broadcast_into(&mut values[..]);
            self.write_lanes(&values, v);
        }
    }

    /// Reconstruct a full direction `q_k` or solution update `Q y` before preconditioning.
    /// # Arguments:
    /// - `self`: GPU vector space.
    /// - `rows`: Ranks and row intervals sharing the basis.
    /// - `part`: This rank's part of the vector.
    /// # Returns:
    /// - `CudaSlice<R::Device>`: Replicated vector on this GPU.
    pub(in crate::maths) fn gather(
        &self,
        rows: &DistributedRows,
        part: CudaView<'_, R::Device>,
    ) -> CudaSlice<R::Device> {
        let full = rows.gather(&self.read_lanes(part));
        let mut v = self.zeros(full.len() / R::LANES);
        self.write_lanes(&full, &mut v);
        v
    }

    /// Form `h = Q^\dagger w`, retaining the device coefficients for a subsequent update.
    /// # Arguments:
    /// - `self`: GPU vector space.
    /// - `q`, `w`: Local basis and vector.
    /// - `h`: One coefficient per leading column to use.
    /// # Returns:
    /// - Host lanes of the global coefficients for a distributed basis.
    fn project_into(
        &self,
        q: &DeviceBasis<R>,
        w: &CudaSlice<R::Device>,
        h: &mut CudaSlice<R::Device>,
    ) -> Option<Vec<f64>> {
        let scalars = (R::from_real(1.0), R::from_real(0.0));
        self.blas.gemv(true, (q.n, h.len()), scalars, &q.q, w, h);
        self.sum_product(h)
    }

    /// Sum partial products `y = \sum_p y_p` using the basis communicator if distributed.
    /// # Arguments:
    /// - `self`: GPU vector space.
    /// - `v`: Partial product on this GPU.
    /// # Returns:
    /// - `Option<Vec<f64>>`: Host lanes of the sum written back to `v`, or `None` for a
    ///   replicated basis, which leaves `v` unchanged.
    pub(crate) fn sum_product(
        &self,
        v: &mut CudaSlice<R::Device>,
    ) -> Option<Vec<f64>> {
        let rows = self.rows.as_ref()?;
        let send = self.read_lanes(v.as_view());
        let mut recv = vec![0.0; send.len()];
        rows.world
            .all_reduce_into(&send[..], &mut recv[..], SystemOperation::sum());
        self.write_lanes(&recv, v);
        Some(recv)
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

impl<R: NOCIScalar> RestartSpace<R> for DeviceKrylov<R> {
    /// Form `Q^\dagger w` and return the coefficients to the host.
    /// # Arguments:
    /// - `self`: Vector space holding the basis.
    /// - `q`: Basis of the subspace.
    /// - `w`: Vector to project.
    /// - `k`: Index of the last column.
    /// # Returns:
    /// - The first `k + 1` projection coefficients in column order.
    fn project(
        &self,
        q: &Self::Basis,
        w: &Self::Vector,
        k: usize,
    ) -> Vec<R> {
        let mut h = self.zeros(k + 1);
        self.project_into(q, w, &mut h);
        self.download(&h)
    }

    /// Rotate the local basis in place by `Q P` and retain the leading columns.
    /// # Arguments:
    /// - `self`: Vector space holding the basis.
    /// - `q`: Basis to rotate.
    /// - `change`: Columns of `P` in the old basis.
    /// # Returns:
    /// - `()`: The new basis replaces the first columns of `q`.
    fn rotate(
        &self,
        q: &mut Self::Basis,
        change: &Array2<R>,
    ) {
        // cuBLAS sees the local column-major Q as row-major Q^T. Rotate each strip
        // into a small temporary before replacing its leading columns in place.
        let (m, k) = change.dim();
        let p = self.upload(&change.t().iter().copied().collect::<Vec<_>>());
        let tile = (16 * CHUNK).min(q.n);
        let mut block = self.zeros(tile * k);
        for start in (0..q.n).step_by(tile) {
            let size = tile.min(q.n - start);
            self.blas.gemm(
                (false, false),
                (k, size, m),
                (m, q.n, tile),
                (&p, &q.q.slice(start..)),
                (R::from_real(1.), R::from_real(0.)),
                (1, [0; 3]),
                &mut block,
            );
            for i in 0..k {
                let pos = i * q.n + start;
                self.stream
                    .memcpy_dtod(
                        &block.slice(i * tile..i * tile + size),
                        &mut q.q.slice_mut(pos..pos + size),
                    )
                    .expect("failed to rotate an Arnoldi column");
            }
        }
        q.count = k;
    }

    /// Identify the global rows of a basis vector resident on this rank.
    /// # Arguments:
    /// - `self`: Vector space with the current row distribution.
    /// - `n`: Global length of the vector.
    /// # Returns:
    /// - `Range<usize>`: Rows of the local part of a column.
    fn rows(
        &self,
        n: usize,
    ) -> Range<usize> {
        self.rows.as_ref().map_or(0..n, |r| r.local.clone())
    }

    /// Copy the assigned part of column `k` to the host for a restart.
    /// # Arguments:
    /// - `self`: Vector space holding the basis.
    /// - `q`: Basis to read.
    /// - `k`: Zero-based column index.
    /// - `rows`: Global rows assigned to this rank.
    /// # Returns:
    /// - Coefficients in global row order.
    fn column(
        &self,
        q: &Self::Basis,
        k: usize,
        rows: Range<usize>,
    ) -> Vec<R> {
        let local = self.rows.as_ref().map_or(rows, |r| 0..r.local.len());
        let offset = k * q.n;
        let column = q.q.slice(offset + local.start..offset + local.end);
        self.stream
            .clone_dtoh(&column)
            .expect("failed to download an Arnoldi column")
            .into_iter()
            .map(R::from_device)
            .collect()
    }

    /// Restore the local part of column `k` from a checkpoint.
    /// # Arguments:
    /// - `self`: Vector space holding the basis.
    /// - `q`: Basis to restore.
    /// - `k`: Zero-based column index.
    /// - `entries`: Local coefficients in global row order.
    /// # Returns:
    /// - `()`: The basis now contains columns zero through `k`.
    fn restore(
        &self,
        q: &mut Self::Basis,
        k: usize,
        entries: Vec<R>,
    ) {
        let mut column = q.q.slice_mut(k * q.n..(k + 1) * q.n);
        let data = entries.into_iter().map(R::to_device).collect::<Vec<_>>();
        self.stream
            .memcpy_htod(&data, &mut column)
            .expect("failed to restore an Arnoldi column");
        q.count = k + 1;
    }
}

impl<R: NOCIScalar> KrylovSpace<R> for DeviceKrylov<R> {
    type Vector = CudaSlice<R::Device>;
    type Basis = DeviceBasis<R>;

    /// Wait for the stream shared by the preconditioner and operator.
    /// # Arguments:
    /// - `self`: Vector space used by the timed operation.
    /// # Returns:
    /// - `()`: All preceding operations have completed.
    /// # Panics
    /// - If the GPU operation fails.
    fn synchronise(&self) {
        self.stream
            .synchronize()
            .expect("failed to synchronise the GMRES stream");
    }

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
        let norm = self.blas.nrm2::<R>(v, v.len());
        // Only the orthogonalised direction has local length. True residuals are replicated.
        if let Some(rows) = &self.rows
            && v.len() == rows.local.len()
        {
            let mut total = 0.0f64;
            rows.world
                .all_reduce_into(&(norm * norm), &mut total, SystemOperation::sum());
            return total.sqrt();
        }
        norm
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
        let local = self
            .rows
            .as_ref()
            .map_or(0..r.len(), |rows| rows.local.clone());
        let n = local.len();
        let mut q = DeviceBasis {
            q: self.zeros(n * capacity),
            n,
            count: 0,
        };

        // `q_0 = r / \beta` is the first column.
        let first = self
            .stream
            .clone_dtod(&r.slice(local))
            .expect("failed to copy initial residual");
        self.extend(&mut q, first, beta);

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
        let local = q.q.slice(k * q.n..(k + 1) * q.n);
        let column = match &self.rows {
            Some(rows) => self.gather(rows, local),
            None => self
                .stream
                .clone_dtod(&local)
                .expect("failed to copy a GPU basis vector"),
        };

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

        // The operator returns a replicated vector. Each GPU updates only its own rows.
        if let Some(rows) = &self.rows {
            *w = self
                .stream
                .clone_dtod(&w.slice(rows.local.clone()))
                .expect("failed to copy Arnoldi rows");
        }

        // The Hessenberg column summed over both passes, and one pass's projections.
        let mut h = vec![zero; m];
        let mut pass = self.zeros(m);

        for _ in 0..2 {
            // `h = Q^\dagger w`, then `w \leftarrow w - Q h`.
            let projections = self.project_into(q, w, &mut pass);
            self.blas.gemv(false, (n, m), (-one, one), &q.q, &pass, w);

            // Without MPI the two cuBLAS products run before the first host synchronisation.
            if let Some(values) = projections {
                for (hj, lanes) in h.iter_mut().zip(values.chunks_exact(R::LANES)) {
                    *hj +=
                        R::from_real(lanes[0]) + R::from_imag(lanes.get(1).copied().unwrap_or(0.0));
                }
            } else {
                for (hj, pj) in h.iter_mut().zip(self.download(&pass)) {
                    *hj += pj;
                }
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
        _n: usize,
    ) -> CudaSlice<R::Device> {
        let coefficients = self.upload(y);
        let mut u = self.zeros(q.n);

        // `u = Q y` over the leading `len(y)` columns of the basis.
        let (zero, one) = (R::from_real(0.0), R::from_real(1.0));
        self.blas.gemv(
            false,
            (q.n, y.len()),
            (one, zero),
            &q.q,
            &coefficients,
            &mut u,
        );

        if let Some(rows) = &self.rows {
            return self.gather(rows, u.as_view());
        }
        u
    }
}

/// Count the real lanes in a device vector before viewing its memory as doubles.
/// # Arguments:
/// - `n`: Number of device scalars.
/// # Returns:
/// - `Option<usize>`: Length in doubles, or `None` for an unsupported layout or overflow.
fn device_lanes<R: NOCIScalar>(n: usize) -> Option<usize> {
    let layout = TypeId::of::<R::Device>();
    match R::LANES {
        1 if layout == TypeId::of::<f64>() => Some(n),
        2 if layout == TypeId::of::<DeviceComplex>() => n.checked_mul(2),
        _ => None,
    }
}
