// noci/selected/operators/packed.rs
//! Resident upper-triangular candidate Fock products for one MPI rank.

use cudarc::driver::{CudaFunction, CudaSlice, DriverError, LaunchConfig, PushKernelArg};
use ndarray::Array1;

use crate::NOCIScalar;
use crate::gpu::{Device, Fatbins, download, fatbins, threads, upload};
use crate::noci::matrix::packed_upper_row;

const KERNELS: Fatbins = fatbins!("noci/selected/operators/packed");
/// Candidate rows and columns in one tile of `packed.cu`.
const TILE: usize = 128;

/// The rank's packed rows and reusable output buffers for all Krylov products.
pub(super) struct DevicePackedFock<T: NOCIScalar, R: NOCIScalar> {
    device: Device,
    contract: CudaFunction,
    sum: CudaFunction,
    matrix: CudaSlice<T::Device>,
    partial: CudaSlice<R::Device>,
    result: CudaSlice<R::Device>,
    first: u64,
    stride: u64,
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
    use super::*;
    use num_complex::Complex64;

    /// Cross tile boundaries and leave a short final tile. Integer-valued complex entries
    /// make every sum exact, including the conjugate scatter and each MPI rank's share.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn packed_hermitian_tiles_match_owned_cpu_rows() {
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
            let mut device = DevicePackedFock::new(&matrix, None, n, first, stride).unwrap();
            assert_eq!(device.apply(&x).unwrap(), expected);
            assert_eq!(
                device.apply(&Array1::zeros(n)).unwrap(),
                vec![Complex64::default(); n]
            );
        }
    }
}
