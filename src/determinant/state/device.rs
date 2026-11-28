// determinant/state/device.rs
//! `DeviceDeterminant`, the GPU counterpart of `DeterminantState` and `DeterminantData` in
//! `state.rs`: a determinant's occupations in its parent frame, the parent, and the phase of its
//! excitation from that parent. The GPU kernels read the excitation itself from the occupations,
//! at any rank. Its layout is fixed so the CUDA struct of the same name in `device.cuh` beside it
//! reads it field by field.

// External crate imports.
use cudarc::driver::DeviceRepr;

// Crate-root imports.
use crate::StateScalar;

// Parent/sibling imports.
use super::super::{Bits, NOCIIndex, NOCISpace};

/// Number of 64-bit words in a bitstring, `WORDS` in `device.cuh`.
const WORDS: usize = Bits::CAPACITY / 64;

/// One determinant, as the GPU kernels read it.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DeviceDeterminant {
    /// Alpha and beta occupation bitstrings in the parent frame, orbital `p` at bit `p % 64` of
    /// word `p / 64`.
    occupation: [[u64; WORDS]; 2],
    /// Parent orbital frame.
    parent: u64,
    /// Product of the alpha and beta excitation phases from the parent.
    phase: f64,
}

// Plain data with a C layout, so the driver may copy it byte for byte.
unsafe impl DeviceRepr for DeviceDeterminant {}

impl DeviceDeterminant {
    /// Collect a determinant's occupations, parent and excitation phase.
    /// # Arguments:
    /// - `space`: Determinant space holding the determinant.
    /// - `index`: Determinant in `space`.
    /// # Returns:
    /// - `DeviceDeterminant`: Its record for the GPU.
    pub(crate) fn new<T: StateScalar>(
        space: &NOCISpace<T>,
        index: NOCIIndex,
    ) -> Self {
        let state = space.determinant(index);
        let phase = space.alpha(index).data.phase * space.beta(index).data.phase;
        let mut occupation = [[0; WORDS]; 2];
        occupation[0].copy_from_slice(state.alpha.words());
        occupation[1].copy_from_slice(state.beta.words());

        Self {
            occupation,
            parent: state.parent as u64,
            phase,
        }
    }
}
