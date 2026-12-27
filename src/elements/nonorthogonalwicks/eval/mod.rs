// elements/nonorthogonalwicks/eval/mod.rs

//! Prepared and batched extended nonorthogonal Wick evaluators, one file per operator family:
//! `overlap.rs`, `onebody.rs` and `hamiltonian.rs`, with the shared same-spin factor rows in
//! `batch.rs`; every packed evaluator runs on the lane batching of `elements/batch.rs`.

#[path = "cpu/batch.rs"]
mod batch;
#[path = "cpu/dispatch.rs"]
mod dispatch;
#[path = "cpu/hamiltonian.rs"]
mod hamiltonian;
#[path = "cpu/helpers.rs"]
mod helpers;
#[path = "cpu/onebody.rs"]
mod onebody;
#[path = "cpu/overlap.rs"]
mod overlap;
#[path = "cpu/prepare.rs"]
mod prepare;
#[path = "cpu/rdm.rs"]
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
