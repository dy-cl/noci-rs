// elements/orthogonal/gpu/integrals.rs
//! Separate GPU copies of the Slater-Condon integrals of `MOCache` and `FockMOCache`.
//! Each uses the same record layout as `eval/gpu/connection.cuh`. Hamiltonian integrals live for
//! one geometry and Fock matrices for one root.

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, DriverError};

// Crate-root imports.
use crate::NOCIScalar;
use crate::gpu::{Device, upload};

// Parent/sibling imports.
use super::super::{FockMOCache, MOCache};

/// Offsets of one parent's integrals in the device slab. Its layout is fixed so the CUDA struct of
/// the same name in `eval/gpu/connection.cuh` reads it field by field; every field is eight bytes wide.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceOrthogonalParent {
    /// One when the Fock matrices are in an orthonormal frame and copied.
    fock: u64,
    /// One when the Hamiltonian integrals are in an orthonormal frame and copied.
    hamiltonian: u64,
    /// Number of alpha molecular orbitals.
    na: u64,
    /// Number of beta molecular orbitals.
    nb: u64,
    /// Offset of the alpha Fock matrix, row-major `na x na`.
    fa: u64,
    /// Offset of the beta Fock matrix, row-major `nb x nb`.
    fb: u64,
    /// Offset of the alpha one-electron matrix, row-major `na x na`.
    ha: u64,
    /// Offset of the beta one-electron matrix, row-major `nb x nb`.
    hb: u64,
    /// Offset of the antisymmetrised alpha-alpha tensor `\langle pq||rs\rangle`, row-major `na^4`.
    aa: u64,
    /// Offset of the antisymmetrised beta-beta tensor, row-major `nb^4`.
    bb: u64,
    /// Offset of the alpha-beta Coulomb tensor `(pq|rs)`, row-major `na x na x nb x nb`.
    ab: u64,
}

/// Orthogonal Slater-Condon integrals of every orthonormal parent on a GPU.
pub(crate) struct DeviceOrthogonal<T: NOCIScalar> {
    /// Record of each parent.
    pub(crate) parents: CudaSlice<DeviceOrthogonalParent>,
    /// Every copied matrix and tensor, located by the records.
    pub(crate) integrals: CudaSlice<T::Device>,
}

// Plain data with a C layout, so the driver may copy it byte for byte.
unsafe impl DeviceRepr for DeviceOrthogonalParent {}

impl<T: NOCIScalar> DeviceOrthogonal<T> {
    /// Copy the one- and two-electron integrals of all orthonormal parents once per geometry.
    /// # Arguments:
    /// - `mocache`: Host Hamiltonian integrals in parent order.
    /// # Returns
    /// - `Self`: Slater-Condon Hamiltonian integrals in the same order.
    /// # Errors
    /// - If the device cannot hold the integrals or a transfer fails.
    pub(crate) fn build_mo_cache_device(mocache: &[MOCache<T>]) -> Result<Self, DriverError> {
        let device = Device::new()?;
        let stream = &device.stream;

        // Assign offsets before allocating. Only one tile of a four-index tensor is staged
        // on the host at a time, even when the full cache spans many GiB.
        let mut len = 0;
        let mut reserve = |size| {
            let start = len;
            len += size;
            start as u64
        };

        // Only orthonormal parents use the Slater-Condon kernels.
        let mut parents = vec![DeviceOrthogonalParent::default(); mocache.len()];
        for (record, cache) in parents.iter_mut().zip(mocache) {
            if cache.orthogonal_slater_condon {
                record.hamiltonian = 1;
                record.na = cache.ha.nrows() as u64;
                record.nb = cache.hb.nrows() as u64;
                record.ha = reserve(cache.ha.len());
                record.hb = reserve(cache.hb.len());
                record.aa = reserve(cache.eri_aa_asym.len());
                record.bb = reserve(cache.eri_bb_asym.len());
                record.ab = reserve(cache.eri_ab_coul.len());
            }
        }

        // SAFETY: the contiguous ranges above are all written before the first kernel launch.
        let mut integrals = unsafe { stream.alloc::<T::Device>(len)? };

        // Keep the host conversion buffer below 16 MiB, including complex integrals.
        let tile = (16 * 1024 * 1024 / size_of::<T::Device>()).min(len).max(1);
        let mut staging = Vec::with_capacity(tile);

        // Upload in the same row-major order used by the CPU integral cache.
        for (record, cache) in parents.iter().zip(mocache) {
            if record.hamiltonian == 0 {
                continue;
            }

            for (offset, array) in [
                (record.ha, cache.ha.view().into_dyn()),
                (record.hb, cache.hb.view().into_dyn()),
                (record.aa, cache.eri_aa_asym.view().into_dyn()),
                (record.bb, cache.eri_bb_asym.view().into_dyn()),
                (record.ab, cache.eri_ab_coul.view().into_dyn()),
            ] {
                let array = array.as_standard_layout();
                let values = array.as_slice().expect("standard layout");

                for (i, chunk) in values.chunks(tile).enumerate() {
                    staging.clear();
                    staging.extend(chunk.iter().map(|v| v.to_device()));

                    let start = offset as usize + i * tile;
                    stream.memcpy_htod(
                        &staging,
                        &mut integrals.slice_mut(start..start + chunk.len()),
                    )?;
                }
            }
        }

        Ok(Self {
            parents: stream.clone_htod(&parents)?,
            integrals,
        })
    }

    /// Copy `F^\alpha` and `F^\beta` in each orthonormal parent's orbital frame.
    /// # Arguments:
    /// - `stream`: Stream of the current operator.
    /// - `fock`: Host Fock matrices in parent order for this root.
    /// # Returns
    /// - `Self`: Only the matrices required by the one-body kernels.
    /// # Errors
    /// - If a transfer or allocation fails.
    pub(crate) fn build_fock_mo_cache_device(
        stream: &Arc<CudaStream>,
        fock: &[FockMOCache<T>],
    ) -> Result<Self, DriverError> {
        let mut slab = Vec::<T>::new();
        let mut parents = vec![DeviceOrthogonalParent::default(); fock.len()];

        // Preserve parent indices even when the Wick evaluator handles the pair.
        // Only orthonormal frames contribute matrices to the shared array.
        for (record, cache) in parents.iter_mut().zip(fock) {
            if cache.orthogonal_slater_condon {
                record.fock = 1;
                record.na = cache.fa.nrows() as u64;
                record.nb = cache.fb.nrows() as u64;

                // Both spin offsets count scalar entries from the start of the array.
                record.fa = slab.len() as u64;
                slab.extend(cache.fa.iter());
                record.fb = slab.len() as u64;
                slab.extend(cache.fb.iter());
            }
        }

        Ok(Self {
            parents: stream.clone_htod(&parents)?,
            integrals: upload(stream, &slab)?,
        })
    }
}
