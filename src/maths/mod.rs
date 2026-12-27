// maths/mod.rs
//! Numerical kernels shared by the electronic-structure methods.
//!
//! This module contains reusable tensor contractions, electron-repulsion-integral
//! transformations, dense linear algebra and contraction-determinant operations. These
//! routines provide the numerical building blocks used by SCF, NOCI, the extended
//! nonorthogonal Wick's theorem, deterministic and stochastic propagation, and NOCI-PT2/SNOCI.
//!
//! The `einsum` submodule contains scalar-generic tensor contractions used throughout the
//! matrix-element implementations, and the `contract` submodule general pairwise contractions of
//! strided, labelled tensors, whose large products run through the register-blocked kernels of
//! `gemm`. The `davidson` submodule solves for the lowest generalised eigenpair. The `eri`
//! submodule transforms and contracts two-electron integrals. The `gmres` submodule solves
//! general linear systems by restarted GMRES. The `linalg` submodule provides determinant,
//! adjugate, eigensolver and matrix-vector utilities. The `simd` submodule provides packed
//! real and complex arithmetic for the SIMD kernels. The `wick` submodule contains the low-level
//! contraction-determinant construction and column-mixing operations used by the nonorthogonal
//! Wick evaluators.
//!
//! Numerical kernels support real or complex scalar types where required by their callers.

pub mod contract;
pub mod einsum;
#[path = "cpu/eri.rs"]
pub mod eri;
pub mod gemm;
#[path = "cpu/gmres.rs"]
pub mod gmres;
pub mod linalg;
pub mod simd;
#[path = "cpu/wick.rs"]
pub mod wick;

#[path = "cpu/davidson.rs"]
pub(crate) mod davidson;

// Public mixed re-exports.
pub use einsum::*;
pub use eri::*;
pub use linalg::*;
pub use wick::*;

// Restricted type re-exports.
pub(crate) use simd::{C64x1, F64x1, Simd};
#[cfg(target_arch = "x86_64")]
pub(crate) use simd::{C64x4, C64x8, F64x4, F64x8, Lanes};

// Restricted function re-exports.
#[cfg(target_arch = "x86_64")]
pub(crate) use simd::lanes;
