// noci/selected/operators/packed.rs
//! Resident upper-triangular candidate Fock products for one MPI rank.

// External crate imports.
use cudarc::driver::{CudaFunction, CudaSlice, DriverError, LaunchConfig, PushKernelArg};
use ndarray::Array1;

// Crate-root imports.
use crate::NOCIScalar;
use crate::gpu::{Device, Fatbins, download, fatbins, threads, upload};
use crate::noci::matrix::packed_upper_row;

const KERNELS: Fatbins = fatbins!("noci/selected/operators/packed");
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
    /// # Returns:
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
        let tiles = n.div_ceil(TILE);
        let partial = stream.alloc_zeros(tiles * n)?;
        let result = stream.alloc_zeros(n)?;
        let matrix = match resident {
            Some(matrix) => matrix,
            None => Self::upload_rows(&device, packed, n, first, stride)?,
        };
        Ok(Self {
            contract: module.load_function("apply_packed_fock_tiles")?,
            sum: module.load_function("sum_packed_fock_tiles")?,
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
    /// # Returns:
    /// - `CudaSlice<T::Device>`: The owned upper triangles packed by row.
    /// # Errors:
    /// - An allocation, row transfer or stream synchronisation fails.
    fn upload_rows(
        device: &Device,
        packed: &[T],
        n: usize,
        first: usize,
        stride: usize,
    ) -> Result<CudaSlice<T::Device>, DriverError> {
        let stream = &device.stream;
        let owned = (first..n).step_by(stride);
        let len = owned.clone().map(|a| n - a).sum();
        // SAFETY: the copy loop fills every owned entry before a product can read it.
        let mut matrix = unsafe { stream.alloc::<T::Device>(len) }?;

        // Bound the host conversion buffer independently of the (possibly disk-backed) matrix.
        let capacity = len.min(16 * 1024 * 1024 / size_of::<T::Device>());
        let mut staging = Vec::with_capacity(capacity);
        let mut copied = 0;
        for a in owned {
            let start = packed_upper_row(n, a);
            let mut row = &packed[start..start + n - a];
            while !row.is_empty() {
                let count = row.len().min(capacity - staging.len());
                let (part, rest) = row.split_at(count);
                staging.extend(part.iter().map(|&value| value.to_device()));
                row = rest;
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

    /// Apply the local packed rows and their conjugate partners to `x`.
    /// # Arguments:
    /// - `self`: Packed matrix and reduction buffers.
    /// - `x`: Replicated candidate amplitudes.
    /// # Returns:
    /// - `Vec<R>`: This rank's partial product in candidate order.
    /// # Errors
    /// - Returns a driver error on a failed launch or transfer.
    pub(super) fn apply(
        &mut self,
        x: &Array1<R>,
    ) -> Result<Vec<R>, DriverError> {
        let stream = &self.device.stream;
        let n = self.result.len() as u64;
        let x = upload(stream, x.as_slice().expect("contiguous Krylov vector"))?;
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
        unsafe { launch.launch(config) }?;
        let mut launch = stream.launch_builder(&self.sum);
        launch
            .arg(&self.partial)
            .arg(&n)
            .arg(&self.tiles)
            .arg(&mut self.result);
        unsafe { launch.launch(threads(n as usize)) }?;
        download(stream, &self.result)
    }
}

#[cfg(test)]
mod tests {
    // External crate imports.
    use ndarray::Array1;
    use num_complex::Complex64;

    // Parent/sibling imports.
    use super::{DevicePackedFock, TILE, packed_upper_row};

    /// Cross tile boundaries and leave a short final tile. Integer-valued complex entries
    /// make every sum exact, including the conjugate scatter and each MPI rank's share.
    /// # Arguments:
    /// - None.
    /// # Returns:
    /// - `Ok(())` when both products agree with the host for each distribution of rows.
    /// # Errors:
    /// - A device operation fails or a product disagrees with the reference.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn packed_hermitian_tiles_match_owned_cpu_rows() -> Result<(), Box<dyn std::error::Error>> {
        let n = 2 * TILE + 3;
        let mut matrix = Vec::new();
        for a in 0..n {
            for b in a..n {
                let imaginary = if a == b {
                    0.0
                } else {
                    (b % 11) as f64 - (a % 7) as f64
                };
                matrix.push(Complex64::new((a % 5 + b % 3) as f64, imaginary));
            }
        }
        let x = Array1::from_shape_fn(n, |i| {
            if i % 4 == 0 {
                Complex64::default()
            } else {
                Complex64::new((i % 5) as f64, (i % 7) as f64 - 3.0)
            }
        });

        for (first, stride) in [(0, 1), (0, 3), (1, 3), (2, 3), (n - 1, n)] {
            let mut expected = vec![Complex64::default(); n];
            for a in (first..n).step_by(stride) {
                let start = packed_upper_row(n, a);
                for b in a..n {
                    let element = matrix[start + b - a];
                    expected[a] += element * x[b];
                    if a != b {
                        expected[b] += element.conj() * x[a];
                    }
                }
            }

            let mut device = DevicePackedFock::new(&matrix, None, n, first, stride)?;
            if device.apply(&x)? != expected {
                return Err(
                    format!("Incorrect packed product for rows {first}.. by {stride}").into(),
                );
            }
            if device.apply(&Array1::zeros(n))? != vec![Complex64::default(); n] {
                return Err(format!(
                    "Nonzero product for zero input on rows {first}.. by {stride}"
                )
                .into());
            }
        }

        Ok(())
    }
}
