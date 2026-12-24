// determinant/space/device.rs
//! A determinant subset in the order used by the GPU row kernels.

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{CudaSlice, CudaStream, DriverError};
use rayon::prelude::*;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::DeviceDeterminant;

// Parent/sibling imports.
use super::{NOCIIndex, NOCISpace};

/// The GPU counterpart of a subset of `NOCISpace`. The permutation and determinant
/// records are independent of the operator and the coefficients of a particular root.
pub(crate) struct DeviceNOCISpace {
    /// Position in the original subset of each row in kernel order.
    pub(crate) order: Vec<usize>,
    /// Parent, occupations and phases in kernel order.
    pub(crate) determinants: CudaSlice<DeviceDeterminant>,
    /// Largest excitation rank of either spin, for the Wick scratch allocation.
    pub(crate) rank: usize,
}

impl DeviceNOCISpace {
    /// Group determinants by parent and excitation ranks, preserving order within a group.
    /// # Arguments:
    /// - `stream`: Stream used by the row kernels.
    /// - `space`: Host determinant space.
    /// - `indices`: Selected or candidate subset in vector order.
    /// # Returns
    /// - `Self`: The ordered subset and its inverse scatter.
    /// # Errors
    /// - If the GPU allocation or copy fails.
    pub(crate) fn new<T: NOCIScalar>(
        stream: &Arc<CudaStream>,
        space: &NOCISpace<T>,
        indices: &[NOCIIndex],
    ) -> Result<Self, DriverError> {
        // Neighbouring threads in a warp then read the same parent's intermediates and
        // usually follow the same rank-specific code, improving locality and limiting divergence.
        let key = |k: usize| {
            let i = indices[k];
            (
                space.parent(i),
                space.alpha(i).data.cache.rank,
                space.beta(i).data.cache.rank,
            )
        };

        let mut order = (0..indices.len()).collect::<Vec<_>>();
        order.par_sort_by_key(|&k| key(k));

        // Size the shared allocation for the largest excitation of either spin.
        let rank = indices
            .par_iter()
            .map(|&i| {
                usize::from(
                    space
                        .alpha(i)
                        .data
                        .cache
                        .rank
                        .max(space.beta(i).data.cache.rank),
                )
            })
            .max()
            .unwrap_or(0);

        let determinants = order
            .par_iter()
            .map(|&k| DeviceDeterminant::new(space, indices[k]))
            .collect::<Vec<_>>();

        Ok(Self {
            order,
            determinants: stream.clone_htod(&determinants)?,
            rank,
        })
    }

    /// Scatter a kernel result to the caller's vector order.
    /// # Arguments:
    /// - `self`: Sorted determinant subset.
    /// - `sorted`: One value per determinant, in kernel order.
    /// # Returns
    /// - `Vec<T>`: Values in the order used by the host.
    pub(crate) fn unsort<T: NOCIScalar>(
        &self,
        sorted: Vec<T>,
    ) -> Vec<T> {
        let mut values = vec![T::zero(); sorted.len()];
        for (&row, value) in self.order.iter().zip(sorted) {
            values[row] = value;
        }
        values
    }
}
