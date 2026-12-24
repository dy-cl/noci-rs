// elements/nonorthogonalwicks/eval/mod.rs

//! Prepared and batched extended nonorthogonal Wick evaluators, one file per operator family:
//! `overlap.rs`, `onebody.rs` and `hamiltonian.rs`, with the shared same-spin factor rows in
//! `batch.rs`; every packed evaluator runs on the lane batching of `elements/batch.rs`.

mod batch;
mod dispatch;
mod hamiltonian;
mod helpers;
mod onebody;
mod overlap;
mod prepare;
mod rdm;

// Crate-visible type re-exports.
pub(crate) use batch::{SpinFactor, SpinFactorRow, SpinStringSources};
pub(crate) use onebody::OneBodyFactor;
pub(crate) use overlap::OverlapFactor;

// Crate-visible function re-exports.
pub(crate) use batch::xw_spin_factor_row;
pub(crate) use hamiltonian::xw_hamiltonian_overlap_prepared_batched;
pub(crate) use overlap::xw_overlap_prepared;
pub(crate) use rdm::xw_rdmk_same_prepared_batched;

// Restricted function re-exports.
#[cfg(feature = "gpu")]
pub(in crate::elements::nonorthogonalwicks) use helpers::extend_rdm_d;
