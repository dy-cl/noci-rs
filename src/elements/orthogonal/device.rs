// elements/orthogonal/device.rs
//! `DeviceOrthogonal`, the GPU counterpart of the `MOCache` and `FockMOCache` integrals the
//! orthogonal Slater-Condon evaluators read: for every parent in an orthonormal frame, its Fock
//! matrices and, when its Hamiltonian cache is orthonormal too, its one-electron matrices and
//! antisymmetrised and Coulomb two-electron tensors, copied into one device array. The kernels that
//! read them are in `eval/device.cuh`. The Fock matrices follow the current generalised Fock, so a
//! new `DeviceOrthogonal` is built whenever the Fock changes. The integrals keep the chemistry
//! scalar `T` of the caches.

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, DriverError};

// Crate-root imports.
use crate::NOCIScalar;
use crate::gpu::upload;

// Parent/sibling imports.
use super::super::{FockData, NOCIData};

/// Offsets of one parent's integrals in the device slab. Its layout is fixed so the CUDA struct of
/// the same name in `eval/device.cuh` reads it field by field; every field is eight bytes wide.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceOrthogonalParent {
    /// One when the Fock matrices are in an orthonormal frame and copied.
    fock: u64,
    /// One when the Hamiltonian integrals are in an orthonormal frame and copied.
    hamiltonian: u64,
    /// Number of molecular orbitals.
    n: u64,
    /// Offset of the alpha Fock matrix, row-major `n x n`.
    fa: u64,
    /// Offset of the beta Fock matrix, row-major `n x n`.
    fb: u64,
    /// Offset of the alpha one-electron matrix, row-major `n x n`.
    ha: u64,
    /// Offset of the beta one-electron matrix, row-major `n x n`.
    hb: u64,
    /// Offset of the antisymmetrised alpha-alpha tensor `\langle pq||rs\rangle`, row-major `n^4`.
    aa: u64,
    /// Offset of the antisymmetrised beta-beta tensor, row-major `n^4`.
    bb: u64,
    /// Offset of the alpha-beta Coulomb tensor `(pq|rs)`, row-major `n^4`.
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
    /// Copy the integrals of every orthonormal parent: its Fock matrices when the generalised Fock
    /// is given, and its Hamiltonian integrals when the Hamiltonian MO caches are.
    /// # Arguments:
    /// - `stream`: Stream of the GPU to copy to.
    /// - `data`: Shared NOCI data with the Hamiltonian MO caches, if any.
    /// - `fock`: Current generalised-Fock data with the Fock MO caches, if any.
    /// # Returns:
    /// - `Result<DeviceOrthogonal, DriverError>`: The integrals on the GPU.
    /// # Errors
    /// - If a copy to the GPU fails.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        data: &NOCIData<'_, T>,
        fock: Option<&FockData<'_, T>>,
    ) -> Result<Self, DriverError> {
        // Host staging of the slab and one record per parent.
        let mut slab: Vec<T> = Vec::new();
        let nparent = data.space.parents().len();
        let mut parents = vec![DeviceOrthogonalParent::default(); nparent];

        // Append one array in logical order and return where it starts.
        let mut push = |values: &mut dyn Iterator<Item = &T>| {
            let offset = slab.len() as u64;
            slab.extend(values);

            offset
        };

        for (p, record) in parents.iter_mut().enumerate() {
            // Fock matrices `F^\alpha`, `F^\beta` of a parent whose Fock cache is orthonormal.
            if let Some(cache) = fock.map(|fock| &fock.fock_mocache[p])
                && cache.orthogonal_slater_condon
            {
                record.fock = 1;
                record.n = cache.fa.nrows() as u64;
                record.fa = push(&mut cache.fa.iter());
                record.fb = push(&mut cache.fb.iter());
            }

            // `h^\alpha`, `h^\beta`, `\langle pq||rs\rangle` and `(pq|rs)` of a parent whose
            // Hamiltonian cache is orthonormal.
            if let Some(cache) = data.mocache.map(|mocache| &mocache[p])
                && cache.orthogonal_slater_condon
            {
                record.hamiltonian = 1;
                record.n = cache.ha.nrows() as u64;
                record.ha = push(&mut cache.ha.iter());
                record.hb = push(&mut cache.hb.iter());
                record.aa = push(&mut cache.eri_aa_asym.iter());
                record.bb = push(&mut cache.eri_bb_asym.iter());
                record.ab = push(&mut cache.eri_ab_coul.iter());
            }
        }

        // Copy the records and the slab to the GPU.
        Ok(Self {
            parents: stream.clone_htod(&parents)?,
            integrals: upload(stream, &slab)?,
        })
    }
}
