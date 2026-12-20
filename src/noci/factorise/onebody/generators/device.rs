// noci/factorise/onebody/generators/device.rs
//! GPU counterpart of the selected-generator contractions in `generators.rs`.

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{CudaSlice, CudaStream, DriverError};

// Crate-root imports.
use crate::NOCIScalar;

// Parent/sibling imports.
use super::super::super::contracted::{
    DeviceContractedKernels, DeviceContractedPairs, DeviceContractedScratch,
};
use super::GeneratorContractions;

/// The same target rows and ordered source pairs as `GeneratorContractions` on this rank.
pub(in crate::noci::factorise::onebody) struct DeviceGeneratorContractions<T: NOCIScalar> {
    /// Pair data on the GPU, sharing the string layout of each generator.
    pairs: DeviceContractedPairs<T>,
}

impl<T: NOCIScalar> DeviceGeneratorContractions<T> {
    /// Upload the pairs assigned by `GeneratorContractions::new`.
    /// # Arguments:
    /// - `stream`: Stream of this rank's GPU.
    /// - `host`: Host contractions in the original candidate order.
    /// # Returns:
    /// - `Self`: Device contractions grouped by source determinant.
    /// # Errors:
    /// - Allocation or transfer of the device data fails.
    pub(in crate::noci::factorise::onebody) fn new(
        stream: &Arc<CudaStream>,
        host: &GeneratorContractions<T>,
    ) -> Result<Self, DriverError> {
        // Transpose the host traversal. Targets for one ket are disjoint,
        // and sources still reach each target in the original frame order.
        let mut groups = vec![Vec::new(); host.spin.nparents()];
        for pair in host.rows.iter().flatten() {
            groups[pair.source_parent].push(pair);
        }
        let groups = host
            .order
            .iter()
            .map(|&s| std::mem::take(&mut groups[s]))
            .filter(|g| !g.is_empty())
            .collect();
        Ok(Self {
            pairs: DeviceContractedPairs::new(stream, &host.spin, groups)?,
        })
    }

    /// Allocate one reusable set of intermediates for this rank's pairs.
    /// # Arguments:
    /// - `self`: Pair contractions on this rank.
    /// - `stream`: Stream that will use the intermediates.
    /// # Returns:
    /// - `DeviceContractedScratch<T>`: Workspace shared by successive batches.
    /// # Errors:
    /// - Workspace for the contraction cannot be allocated.
    pub(in crate::noci::factorise::onebody) fn scratch_device(
        &self,
        stream: &Arc<CudaStream>,
    ) -> Result<DeviceContractedScratch<T>, DriverError> {
        self.pairs.scratch_device(stream)
    }

    /// Accumulate `(F + \lambda S)x` as in `GeneratorContractions::apply`.
    /// # Arguments:
    /// - `self`: Contractions grouped by source determinant.
    /// - `kernels`: Same-spin kernels and cuBLAS handle.
    /// - `stream`: Common stream preserving the source order within each row.
    /// - `x`: Replicated input amplitudes.
    /// - `y`: This rank's contributions at the original candidate indices.
    /// - `lambda`: Overlap coefficient.
    /// - `scratch`: Workspace shared by all the generator pairs.
    /// # Returns:
    /// - `()`: Adds contributions to `y` in candidate order.
    /// # Errors:
    /// - The device cannot apply one of the ordered pairs.
    pub(in crate::noci::factorise::onebody) fn apply_device<R: NOCIScalar>(
        &self,
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<R::Device>,
        y: &mut CudaSlice<R::Device>,
        lambda: R,
        scratch: &mut DeviceContractedScratch<T>,
    ) -> Result<(), DriverError> {
        self.pairs
            .apply_device::<R>(kernels, stream, (x, y), lambda, scratch, None)
    }
}
