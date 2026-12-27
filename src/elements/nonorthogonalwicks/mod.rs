// elements/nonorthogonalwicks/mod.rs
//! Extended nonorthogonal Wick matrix elements between arbitrary excited determinants.
//! For each ordered pair of nonorthogonal reference determinants
//! `\langle{}^x\Psi|` and `|{}^w\Psi\rangle`, this module constructs the fundamental contractions
//! and operator intermediates required to evaluate overlap, one-body, two-body and
//! transition-density matrix elements between determinants excited from the two references.
//! Singular occupied-orbital overlap matrices are handled by separating the product of
//! non-zero singular values from the number `m` of zero-overlap occupied-orbital pairs. Each
//! fundamental contraction carries an assignment `m_i \in \{0,1\}`, and a matrix element is
//! obtained from the constrained sum
//! `\sum_{\substack{m_1,\ldots,m_L\\\sum_i m_i = m}}`
//! over the allowed distributions of the zero-overlap pairs. The contraction determinants
//! contain `X^{(m_i)}` entries on and below the diagonal and `Y^{(m_i)}` entries above the
//! diagonal.
//! The implementation is separated into:
//! - Construction of `X^{(m_i)}`, `Y^{(m_i)}` and the scalar, one-column and two-column
//!   operator intermediates;
//! - Pair-adaptive layout of the stored matrices and rank-four tensors;
//! - Shared-memory or disk-backed contiguous storage;
//! - Read-only views over pair-specific intermediates;
//! - Preparation of contraction determinants and reusable scratch storage;
//! - Specialised and general evaluators for overlap, one-body, two-body and
//!   transition-density quantities.
//! - Once the reference-pair intermediates have been constructed, the subsequent evaluation
//!   cost depends on the excitation ranks and the allowed `m_i` distributions rather than
//!   directly on the number of electrons or basis functions.
//!
//! # References
//!
//! - Generalized nonorthogonal matrix elements: Burton, *J. Chem. Phys.* **154**, 144109 (2021),
//!   [doi:10.1063/5.0045442](https://doi.org/10.1063/5.0045442); **157**, 204109 (2022),
//!   [doi:10.1063/5.0122094](https://doi.org/10.1063/5.0122094).

mod cpu;
mod eval;
#[cfg(feature = "gpu")]
mod gpu;
mod layout;
mod pairing;
mod pairs;
#[cfg(feature = "gnocc")]
mod rdm;
mod shared;
mod storage;
mod types;

// Public type re-exports.
pub use cpu::view::WicksView;
pub use storage::WicksShared;

// Public function re-exports.
pub use shared::build_wicks_shared;

// Crate-visible type re-exports.
pub(crate) use cpu::build::{DiffSpinBuild, SameSpinBuild};
#[cfg(feature = "gnocc")]
pub(crate) use cpu::scratch::WickScratch;
pub(crate) use cpu::scratch::WickScratchSpin;
#[cfg(feature = "gnocc")]
pub(crate) use cpu::view::SameSpinView;
pub(crate) use cpu::view::WicksPairView;
pub(crate) use eval::{OneBodyFactor, OverlapFactor, SpinFactor, SpinFactorRow, SpinStringSources};
#[cfg(feature = "gpu")]
pub(crate) use gpu::view::{DeviceRdmFundamentals, DeviceWicks};
pub(crate) use pairing::{SINGULARTOL, SpinPair};
pub(crate) use storage::{WICKSDISKCACHEVERSION, WicksDiskMeta, WicksRma};
pub(crate) use types::{DiffSpinMeta, PairMeta, PairZeroCounts, SameSpinMeta};

// Crate-visible function re-exports.
pub(crate) use eval::{xw_hamiltonian_overlap_prepared_batched, xw_spin_factor_row};
pub(crate) use eval::{xw_overlap_prepared, xw_rdmk_same_prepared_batched};
pub(crate) use layout::{assign_offsets, write_diff_spin, write_hcol0, write_same_spin, write2t};
pub(crate) use shared::update_wicks_fock;
pub(crate) use storage::{create_wicks_mmap, load_wicks_mmap};

// Restricted function re-exports.
pub(in crate::elements) use pairs::{
    calculate_fs_pairs_wicks, calculate_s_pairs_wicks, calculate_spin_transition_pair_wicks,
};
#[cfg(feature = "gnocc")]
pub(in crate::elements) use rdm::{
    rdm1_pair_wicks, rdm2_pair_wicks, rdm3_pair_wicks, rdm4_pair_wicks,
};
