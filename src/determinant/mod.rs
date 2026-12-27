// determinant/mod.rs
//! Shared determinant-space foundations: parent orbital frames, the identities and payloads of
//! determinants and their spin strings, the connections between determinants of one frame, and
//! the retained NOCI determinant space with its auxiliary spaces.
//!
//! Every determinant and spin string has a handle (`…Index`) into a space, an identity
//! (`…State`) independent of any space, and a payload (`…Data`) measured from a reference of the
//! same frame.

pub(crate) mod auxiliary;
pub(crate) mod bits;
pub(crate) mod connection;
pub(crate) mod parent;
#[path = "cpu/space.rs"]
pub(crate) mod space;
#[path = "cpu/state.rs"]
pub(crate) mod state;

// Public type re-exports.
pub use bits::{Bits, Ones};
pub use parent::ParentDeterminant;
pub use space::{NOCIIndex, NOCISpace};

// Crate-visible type re-exports.
pub(crate) use auxiliary::{AuxiliaryIndex, AuxiliarySpace, AuxiliarySpinStringIndex};
pub(crate) use connection::ConnectionState;
#[cfg(feature = "gpu")]
pub(crate) use space::DeviceNOCISpace;
pub(crate) use space::NOCISpinStringIndex;
pub(crate) use state::{
    DeterminantData, DeterminantState, ParentSpinStrings, SpinStringData, SpinStringIndex,
    SpinStringPair, SpinStringState,
};
#[cfg(feature = "gpu")]
pub(crate) use state::{DeviceDeterminant, DeviceSpinString};
