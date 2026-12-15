// noci/factorise/onebody/generators/device.rs
//! GPU counterpart of the selected-generator contractions in `generators.rs`.

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{CudaSlice, CudaStream, DriverError};

// Crate-root imports.
use crate::NOCIScalar;

// Parent/sibling imports.
use super::super::super::contracted::{DeviceContractedKernels, DeviceContractedPair};
use super::GeneratorContractions;

/// The same target rows and ordered source pairs as `GeneratorContractions` on this rank.
pub(in crate::noci::factorise::onebody) struct DeviceGeneratorContractions<T: NOCIScalar> {
    /// Pair data on the GPU, sharing the string layout of each generator.
    rows: Vec<Vec<DeviceContractedPair<T>>>,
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
        // Generator indices are independent of the original frame indices.
        let mut layouts = vec![None; host.spin.nparents()];
        let mut rows = Vec::with_capacity(host.rows.len());
        for row in &host.rows {
            let mut pairs = Vec::with_capacity(row.len());
            for pair in row {
                let ket = &host.references.parents()[pair.source_parent];
                let dims = (
                    ket.ca.ncols(),
                    ket.oa.count_ones() as usize,
                    ket.ob.count_ones() as usize,
                );
                pairs.push(DeviceContractedPair::new(
                    stream,
                    pair,
                    &host.spin,
                    &mut layouts,
                    dims,
                )?);
            }
            rows.push(pairs);
        }
        Ok(Self { rows })
    }

    /// Accumulate `(F + \lambda S)x` as in `GeneratorContractions::apply`.
    /// # Arguments:
    /// - `self`: Contractions grouped by target generator.
    /// - `kernels`: Same-spin kernels and cuBLAS handle.
    /// - `stream`: Common stream preserving the source order within each row.
    /// - `x`: Replicated input amplitudes.
    /// - `y`: This rank's contributions at the original candidate indices.
    /// - `lambda`: Overlap coefficient.
    /// # Returns:
    /// - A driver error if any pair cannot be applied.
    pub(in crate::noci::factorise::onebody) fn apply_device<R: NOCIScalar>(
        &self,
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<R::Device>,
        y: &mut CudaSlice<R::Device>,
        lambda: R,
    ) -> Result<(), DriverError> {
        for row in &self.rows {
            for pair in row {
                pair.apply_pair_device(kernels, stream, (x, &mut *y), lambda)?;
            }
        }
        Ok(())
    }
}
