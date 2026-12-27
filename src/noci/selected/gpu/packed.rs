// noci/selected/gpu/packed.rs
//! Resident upper-triangular candidate Fock products for one MPI rank.

// External crate imports.
use cudarc::driver::{CudaFunction, CudaSlice, DriverError, LaunchConfig, PushKernelArg};
use ndarray::Array1;

// Crate-root imports.
use crate::NOCIScalar;
use crate::gpu::{Device, Fatbins, download, fatbins, threads, upload};
use crate::noci::matrix::packed_upper_row;

/// Tiled Hermitian product and the reduction of its private vectors.
const KERNELS: Fatbins = fatbins!("noci/selected/gpu/packed");

/// Candidate rows and columns in one tile of `packed.cu`.
const TILE: usize = 128;

/// The rank's packed rows and reusable output buffers for all Krylov products.
pub(super) struct DevicePackedFock<T: NOCIScalar, R: NOCIScalar> {
    /// GPU and stream of this rank.
    device: Device,
    /// Kernel applying the rank-owned upper triangle.
    contract: CudaFunction,
    /// Kernel reducing private contributions in a fixed order.
    sum: CudaFunction,
    /// Upper triangle of the shifted Fock matrix in cyclic row order.
    matrix: CudaSlice<T::Device>,
    /// One contribution per tile and candidate, including the conjugate update.
    partial: CudaSlice<R::Device>,
    /// Rank-local product before the MPI reduction.
    result: CudaSlice<R::Device>,
    /// First candidate row owned by this MPI rank.
    first: u64,
    /// Spacing between rows owned by this rank.
    stride: u64,
    /// Number of tiles along each candidate axis.
    tiles: u32,
}

impl<T: NOCIScalar, R: NOCIScalar> DevicePackedFock<T, R> {
    /// Upload the rank's cyclically owned rows from RAM or the memory map once per solve.
    /// # Arguments:
    /// - `packed`: Full upper triangle in candidate order.
    /// - `resident`: Full matrix retained by the single-rank CUDA builder, if available.
    /// - `n`: Number of candidates.
    /// - `first`, `stride`: First owned row and row stride.
    /// # Returns
    /// - `Self`: Resident matrix and tile-reduction workspace.
    /// # Errors
    /// - Returns a driver error when allocation or upload fails.
    pub(super) fn new(
        packed: &[T],
        resident: Option<CudaSlice<T::Device>>,
        n: usize,
        first: usize,
        stride: usize,
    ) -> Result<Self, DriverError> {
        let device = Device::new()?;
        let stream = &device.stream;
        let module = device.load(KERNELS.select::<T, R>())?;

        // Each tile index contributes a full candidate vector. Both buffers
        // survive across all products in this Krylov solve.
        let tiles = n.div_ceil(TILE);
        let partial = stream.alloc_zeros(tiles * n)?;
        let result = stream.alloc_zeros(n)?;

        // A single rank can keep the builder's complete triangle. Other ranks
        // pack only the rows they own, in the order used by the CUDA kernel.
        let matrix = match resident {
            Some(matrix) => matrix,
            None => Self::upload_rows(&device, packed, n, first, stride)?,
        };

        Ok(Self {
            contract: module.load_function("apply_packed_fock_tiles")?,
            sum: module.load_function("sum_partial_vectors")?,
            matrix,
            partial,
            result,
            device,
            first: first as u64,
            stride: stride as u64,
            tiles: tiles as u32,
        })
    }

    /// Upload the rank's rows into a contiguous device array in bounded host batches.
    /// # Arguments:
    /// - `device`: GPU holding the rank-local matrix.
    /// - `packed`: Full upper triangle in candidate order.
    /// - `n`: Dimension of the matrix.
    /// - `first`, `stride`: First owned row and distance between owned rows.
    /// # Returns
    /// - `CudaSlice<T::Device>`: Owned rows of the upper triangle, packed consecutively.
    /// # Errors
    /// - If allocation, row transfer or stream synchronisation fails.
    /// # Panics
    /// - If `stride` is zero or `packed` omits any owned entry.
    fn upload_rows(
        device: &Device,
        packed: &[T],
        n: usize,
        first: usize,
        stride: usize,
    ) -> Result<CudaSlice<T::Device>, DriverError> {
        let stream = &device.stream;

        // Row `a` includes its diagonal and the `n - a - 1` entries to the right.
        let owned = (first..n).step_by(stride);
        let len = owned.clone().map(|a| n - a).sum();

        // SAFETY: the copy loop fills every owned entry before a product can read it.
        let mut matrix = unsafe { stream.alloc::<T::Device>(len) }?;

        // Bound the host conversion buffer independently of the (possibly disk-backed) matrix.
        let capacity = len.min(16 * 1024 * 1024 / size_of::<T::Device>());
        let mut staging = Vec::with_capacity(capacity);
        let mut copied = 0;

        // Skip rows owned by other ranks without leaving gaps on the device.
        for a in owned {
            let start = packed_upper_row(n, a);
            let mut row = &packed[start..start + n - a];

            // A long row can span transfers and a short row can share a transfer
            // with the next owned row.
            while !row.is_empty() {
                let count = row.len().min(capacity - staging.len());
                let (part, rest) = row.split_at(count);
                staging.extend(part.iter().map(|&value| value.to_device()));
                row = rest;

                // Flush a full batch or the final tail. Wait for the copy before
                // reusing the host memory for the next batch.
                if staging.len() == capacity || copied + staging.len() == len {
                    let end = copied + staging.len();
                    stream.memcpy_htod(&staging, &mut matrix.slice_mut(copied..end))?;
                    stream.synchronize()?;
                    staging.clear();
                    copied = end;
                }
            }
        }

        Ok(matrix)
    }

    /// Apply the owned rows of `M = F - E_0 S` to `x`, as in `apply_owned_rows`.
    /// Each stored `M_{ab}` contributes `M_{ab} x_b` to `y_a` and, for `b > a`,
    /// `M_{ab}^* x_a` to `y_b`. The caller sums the rank-local products.
    /// # Arguments:
    /// - `self`: Packed matrix and reduction buffers.
    /// - `x`: Contiguous vector of `n` replicated candidate amplitudes.
    /// # Returns
    /// - `Vec<R>`: This rank's partial product in candidate order.
    /// # Errors
    /// - If a kernel launch or vector transfer fails.
    /// # Panics
    /// - If the input vector is not contiguous.
    pub(super) fn apply(
        &mut self,
        x: &Array1<R>,
    ) -> Result<Vec<R>, DriverError> {
        let stream = &self.device.stream;
        let n = self.result.len() as u64;
        let x = upload(stream, x.as_slice().expect("contiguous Krylov vector"))?;

        // One block handles both halves of a Hermitian tile. The kernel skips
        // blocks below the diagonal and writes private sums above it.
        let mut launch = stream.launch_builder(&self.contract);
        launch
            .arg(&self.matrix)
            .arg(&x)
            .arg(&n)
            .arg(&self.first)
            .arg(&self.stride)
            .arg(&mut self.partial);

        let config = LaunchConfig {
            grid_dim: (self.tiles, self.tiles, 1),
            block_dim: (TILE as u32, 1, 1),
            shared_mem_bytes: 0,
        };

        // SAFETY: the block width matches the CUDA tile. Each upper-triangular
        // block writes distinct slots of the allocated `[tiles,n]` buffer.
        unsafe { launch.launch(config) }?;

        // Sum each candidate's tile contributions in a fixed order before MPI.
        let mut launch = stream.launch_builder(&self.sum);
        launch
            .arg(&self.partial)
            .arg(&n)
            .arg(&self.tiles)
            .arg(&mut self.result);

        // SAFETY: the kernel bounds each output by `n` and reads one entry
        // per tile from the product on this stream.
        unsafe { launch.launch(threads(n as usize)) }?;

        download(stream, &self.result)
    }
}
