// determinant/state/device.rs
//! `DeviceDeterminant` and `DeviceSpinString`, the GPU counterparts of `DeterminantState` with
//! `DeterminantData` and of `SpinStringState` with `SpinStringData` in `state.rs`: occupations in
//! the parent frame, the parent, and the phases of the excitations from that parent. The GPU
//! kernels read the excitations themselves from the occupations, at any rank. Their layouts are
//! fixed so the CUDA structs of the same names in `device.cuh` beside it read them field by field.

// External crate imports.
use cudarc::driver::DeviceRepr;

// Crate-root imports.
use crate::StateScalar;

// Parent/sibling imports.
use super::super::{Bits, NOCIIndex, NOCISpace};
use super::SpinStringData;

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
    /// Alpha and beta excitation phases from the parent.
    phase: [f64; 2],
}

/// One spin string, as the GPU factor rows read it.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DeviceSpinString {
    /// Occupation bitstring in the parent frame, orbital `p` at bit `p % 64` of word `p / 64`.
    occupation: [u64; WORDS],
    /// Parent orbital frame.
    parent: u64,
    /// Excitation phase from the parent's spin string.
    phase: f64,
}

// Plain data with a C layout, so the driver may copy them byte for byte.
unsafe impl DeviceRepr for DeviceDeterminant {}
unsafe impl DeviceRepr for DeviceSpinString {}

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
        let phase = [space.alpha(index).data.phase, space.beta(index).data.phase];

        // Alpha and beta bitstring words in the parent frame.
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

impl DeviceSpinString {
    /// Collect a spin string's occupation, parent and excitation phase.
    /// # Arguments:
    /// - `occupation`: Occupation of the spin string in its parent frame.
    /// - `data`: Spin string relative to the parent's spin string.
    /// - `parent`: Parent orbital frame of the spin string.
    /// # Returns:
    /// - `DeviceSpinString`: Its record for the GPU.
    pub(crate) fn new(
        occupation: Bits,
        data: &SpinStringData,
        parent: usize,
    ) -> Self {
        let mut words = [0; WORDS];
        words.copy_from_slice(occupation.words());

        Self {
            occupation: words,
            parent: parent as u64,
            phase: data.phase,
        }
    }
}
