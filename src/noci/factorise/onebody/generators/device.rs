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
    /// - The device contractions or a driver error.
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
    pub(in crate::noci::factorise::onebody) fn scratch_device(
        &self,
        stream: &Arc<CudaStream>,
    ) -> Result<DeviceContractedScratch<T>, DriverError> {
        self.pairs.scratch_device(stream)
    }

    /// Accumulate `(F + \lambda S)x` as in `GeneratorContractions::apply`.
    /// # Arguments:
    /// - `self`: Contractions grouped by target generator.
    /// - `kernels`: Same-spin kernels and cuBLAS handle.
    /// - `stream`: Common stream preserving the source order within each row.
    /// - `x`: Replicated input amplitudes.
    /// - `y`: This rank's contributions at the original candidate indices.
    /// - `lambda`: Apply `F + \lambda S` for `Some`, or just `S` for `None`.
    /// - `scratch`: Workspace shared by all the generator pairs.
    /// # Returns:
    /// - A driver error if any pair cannot be applied.
    pub(in crate::noci::factorise::onebody) fn apply_device<R: NOCIScalar>(
        &self,
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<R::Device>,
        y: &mut CudaSlice<R::Device>,
        lambda: Option<R>,
        scratch: &mut DeviceContractedScratch<T>,
    ) -> Result<(), DriverError> {
        self.pairs
            .apply_device::<R>(kernels, stream, (x, y), lambda, scratch, None)
    }
}
