# Style Guide

## Module Layout

Organise methods by family first and approach second, above three shared layers:

1. `determinant/`: parent orbital frames, determinant identities and the determinant spaces.
   Determinants and spin strings each have a handle (`…Index`), an identity (`…State`) and a
   payload measured from a reference (`…Data`): `NOCIIndex`, `DeterminantState` and
   `DeterminantData`; `NOCISpinStringIndex`, `SpinStringState` and `SpinStringData`. A connection
   (`ConnectionState`) yields the `DeterminantData` of its child measured from its source.
2. `elements/`: every matrix element and reduced density matrix between determinants.
   `operator.rs` defines each operator by its evaluation in every engine, and `cpu/pairs.rs`
   dispatches each `DetPair` to one engine: `orthogonal/`, `naive/` (generalised Slater-Condon)
   or `nonorthogonalwicks/`. Both SIMD engines have one evaluator file per operator family in
   `eval/cpu/`. The orthogonal families implement `OrthogonalElement` and the Wick families
   implement `SpinFactor`, each supplying only its scalar and packed fixed-rank
   evaluators. A Wick fixed-rank formula is written once over `V: Simd<N>`: a single element
   evaluates it with one lane (`T::Packed1`), so no family keeps a separate scalar copy. Every packed evaluator, orthogonal connections, same-spin factor rows, two-spin
   Wick pairs and RDMs, implements `LaneBatch` in `elements/batch.rs`, which owns the width
   dispatch, the packets, their padding and the write of the genuine lanes. Each family supplies
   its packed kernel of a fixed-rank group as a `LanePacket`, a zero-size type carrying the
   group's ranks, and the only target-feature boundaries are `packet_x4` and `packet_x8` there.
3. `qmc/`: stochastic machinery independent of the population representation: seeded random
   streams, MPI ownership, exchange and annihilation of keyed updates, FRI compression, the
   population-control shift, stop requests, and excitation generators within one parent frame
   (`excitgen/`).

Each family folder holds its shared layer at the root and one subfolder per approach:

1. `noci/`: full NOCI matrices, the reference NOCI state and factorised operators, with
   `deterministic/`, `stochastic/`, `selected/` and `optimised/`.
2. `nocc/`: the shared NOCC layer (`setup/`, `cumulants/`, `space/`, `terms/` and
   `equations/`), with `deterministic/` and, later, `stochastic/`.

`deterministic/` always means the exact, non-sampled counterpart of the stochastic method.
Folders name the approach, while types and functions name the method, for example
`noci::selected::snoci_step` and `SNOCIOptions`.

A method subfolder may depend only on its own family's shared layer and on modules below it,
such as `elements`, `determinant`, `qmc`, `maths` and `scf`. It never depends on a sibling method
subfolder. `nocc/` may use the `noci/` shared layer but never `noci/`'s method subfolders. `qmc/`
never depends on a method family.

## CPU and GPU implementations

Within each family, put host implementations in `cpu/` and their CUDA counterparts in `gpu/`.
Use matching file stems, for example `cpu/build.rs`, `gpu/build.rs` and `gpu/build.cu`.
Keep shared types, layout, storage and numerical conventions at the family root. In an evaluator,
keep the operator split in both directories, for example `eval/cpu/onebody.rs` and
`eval/gpu/onebody.cuh`. The crate-wide `src/gpu/` module owns common CUDA infrastructure.

Use the same mathematical operations, branch ordering and names on both backends. Document
any changed matrix orientation or conjugation at the point of use. Keep CUDA-specific kernels
for work such as tiled storage and reductions, and explain why the operation is separate.
Document each field and every CUDA parameter, including dimensions and index order.

## Rust Module Headers

Use this order, omitting empty sections:

1. File banner, for example `// noci/mod.rs`.
2. Module documentation, using `//!`.
3. Public submodules, `pub mod`.
4. Restricted submodules, `pub(crate) mod` or `pub(in path) mod`.
5. Private submodules, `mod`.
6. Public type re-exports: structs, enums, traits and type aliases.
7. Public function re-exports.
8. Restricted type re-exports: `pub(crate) use`, `pub(super) use` or `pub(in path) use`.
9. Restricted function re-exports.
10. Private imports needed by the `mod.rs` implementation itself.

Sort entries alphabetically within each section.

Split mixed re-exports when practical:

```rust
// Public type re-exports.
pub use nociqmc::{Coefficients, Projectors};

// Public function re-exports.
pub use nociqmc::{projected_energy, propagate};
```

## Rust Imports

For implementation files, keep imports at the top of the file in this order, omitting empty
sections. Add a short comment above each non-empty import section, matching the labelled section
style used by `mod.rs` re-exports.

1. File-level attributes, for example `#![allow(...)]`.
2. File banner, for example `// noci/cache.rs`.
3. Standard library imports: `std`, `core` and `alloc`.
4. External crate imports.
5. Crate-root imports: `crate::...`.
6. Parent or sibling imports: `self::...` then `super::...`.

Separate each section with one blank line. Sort imports alphabetically within each section.

Keep `#[cfg(...)]` attributes directly attached to the import they guard. Prefer grouped imports
from the same path when this stays readable:

```rust
// noci/cache.rs

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use ndarray::{Array2, Array4};
use num_complex::Complex64;

// Crate-root imports.
use crate::maths::{adjoint, real2_as};
use crate::{AoData, DetState};

// Parent/sibling imports.
use super::types::{FockMOCache, MOCache, NOCIScalar};
```

In `mod.rs` files, keep the module-header order above. Private imports used only by the
`mod.rs` implementation come after submodules and re-exports.

## Rust Structs

Place structs, enums and traits near the top of the file, after imports and any macros needed to
declare them. Keep each type's implementations together, before free functions. When several
types describe one calculation, declare them together before their implementations so the data
model is visible first. Keep scalar, four-lane and eight-lane evaluators adjacent and in that order
where they implement the same operation. Put small shared helpers after the evaluators unless
they belong to a type's implementation.

Do not define generic context structs, such as `Setup`, `Context` or `State`, that bundle loosely
related data only so one call can receive everything a routine needs. A struct groups fields that
describe one concept and is named after it, for example `ReferenceSpaces` for the projection and
expansion spaces of every reference block. Otherwise pass the values as arguments; when clippy's
`too_many_arguments` would fire, combine closely related arguments into a tuple, for example
`attempts: (f64, f64)` for a count and its scaling.

## Rust Constants

Name constants as one upper-case word without underscores, joining the parts of a compound name,
for example `MAXEXCIT`, `HAMRADIX` and `SINGULARTOL`.

## References

Place literature references at the narrowest scope that covers their use:

1. If an entire module or folder uses the same reference, put it in the owning `mod.rs` module
   documentation, such as a `//! # References` section in `elements/nonorthogonalwicks/eval/mod.rs`.
2. If a reference applies to one implementation file, put it in that file's banner or top-level
   module documentation.
3. If a reference applies to one function, put it in that function's `///` documentation, using a
   `# References` section.

Do not repeat a reference in child files or functions when a module-level reference already covers
the same implementation. Keep references close enough to the documented code that their scope is
clear, and use the same LaTeX notation rules for equations in reference descriptions.

## Rust Function Documentation

Every function should have a `///` documentation block. Function docs should look like the
following example from `src/maths/linalg.rs`:

```rust
/// Loewdin symmetric orthogonalizer, computes `X = S^{-1/2}`.
/// If `project` is true, returns the rectangular orthogonalizer `X = U_+ Lambda_+^{-1/2}`.
/// If `project` is false, returns the square orthogonalizer `X = U Lambda^{-1/2} U^\dagger`.
/// # Arguments:
/// - `s`: Hermitian matrix, uses only the lower triangle.
/// - `project`: Whether or not to project to non-zero positive subspace of `s`.
/// - `tol`: Tolerance for whether a number is considered zero.
/// # Returns
/// - `Array2<T>`: Orthogonalizer.
pub fn loewdin_x<T: StateScalar>(
    s: &Array2<T>,
    project: bool,
    tol: f64,
) -> Array2<T> {
    // ...
}
```

This is a good function doc because it:

1. Starts with the mathematical operation being performed.
2. Gives the governing equation, `X = S^{-1/2}`, before implementation details.
3. Uses LaTeX-style notation for branch-specific formulas, such as
   `X = U_+ \Lambda_+^{-1/2}` and `X = U \Lambda^{-1/2} U^\dagger`.
4. Documents numerical conventions, such as using only the lower triangle of a Hermitian
   matrix and applying a tolerance to identify the positive subspace.
5. Lists each argument and the return value using the same `# Arguments` and `# Returns`
   structure used throughout the crate.

Use equations where they make the scientific meaning clearer. In function docs, surround
LaTeX-style notation with backticks so Rustdoc treats it as code and preserves underscores,
backslashes and spacing. Prefer notation such as `H C = S C E`, `C^\dagger S C = I`,
`\sum_i x_i y_i`, or tensor index order like `[p, q, r, s]` when it is more precise than prose.
In both Rustdoc and function-body comments, write Greek symbols with LaTeX commands such as
`\alpha`, `\beta`, and `\lambda`. Brace multi-character descriptive subscripts with `\text{}`:
write `x_{\text{start}}` and `H_{\text{raw}}`. Keep Rust identifiers and literal input values in
their actual spelling.

Use optional sections only when applicable:

1. `# Panics` for intentional panics or indexing assumptions that must hold.
2. `# Errors` for functions returning `Result`.
3. `# Safety` for unsafe functions.

## Rust Function Bodies

Function bodies should read as sequences of conceptual stages. Separate setup, transformation,
accumulation, and finalisation with blank lines where that improves readability; cohesive dense
expressions need no artificial breaks. Begin nontrivial blocks with concise comments describing
their purpose, invariant, or mathematical operation. Comments should explain why or what
transformation is performed, not restate obvious Rust syntax.

Scientific code should use mathematical notation directly in comments when it helps verification,
matching notation in Rustdoc and associated theory. For example:

```rust
// `dN/dE_s = sign(N)^T T` supplies the population-control Jacobian.
```

Long functions should form a visible sequence of named or commented logical stages. This is a
readability preference, not a rigid line-count rule; short cohesive blocks and straightforward
individual statements remain together.

In matrix-element evaluators, separate orbital-label preparation, contraction gathering,
determinant or cofactor evaluation, prefactors and output writes. Document scientific traits and
their implementations with the matrix elements and governing equations they represent, using
the same notation as the theory notes. State which phases and prefactors the caller supplies.

Mathematical example from `src/scf/diis.rs`, where comments explain both the operation and its
mathematical purpose:

```rust
// Construct augmented matrix of DIIS residuals.
// `B^a_ij = sum_pq (E^a_i)_pq (E^a_j)_pq`, and likewise for beta spin.
let mut h = Array2::<f64>::zeros((m + 1, m + 1));

// Form RHS of Pulay system `g = [1, 0, ..., 0]^T`.
// Solve for `[lambda, c_1, ..., c_m]` with constraint `sum_i c_i = 1`.
let mut g = Array1::<f64>::zeros(m + 1);
g[0] = 1.0;

// Diagonalise augmented matrix.
let (w, v) = h.clone().eigh_into(UPLO::Lower).unwrap();

// Drop eigenvectors with small eigenvalues to keep system well conditioned.
let tol = 1e-13;
let keep: Vec<usize> = (0..w.len()).filter(|&k| w[k].abs() > tol).collect();

// Calculate pseudo-inverse solution. Dropping tiny eigenvalues reduces
// linear dependence in B.
let mut c_aug = Array1::<f64>::zeros(m + 1);

// Ignore Lagrange multiplier and normalise coefficients.
let mut c = c_aug.slice(s![1..]).to_owned();
let n: f64 = c.sum();
if n.abs() > 0.0 {
    c.mapv_inplace(|x| x / n);
}
```

Non-mathematical example from `src/mpiutils.rs`, where comments explain distributed-memory stages
and implementation constraints:

```rust
// On rank 0 convert the value into binary; other ranks create an empty buffer.
let mut bytes: Vec<u8> = if irank == 0 {
    bincode::serialize(value).unwrap()
} else {
    Vec::new()
};

// Broadcast the number of bytes that will be sent from rank 0.
let mut len: u64 = bytes.len() as u64;
root.broadcast_into(&mut len);

// All ranks except rank 0 allocate the receive buffer to the correct size.
if irank != 0 {
    bytes.resize(len as usize, 0u8);
}

// Send value from rank 0 to all other ranks in chunks to avoid overflow.
const CHUNK: usize = 256 * 1024 * 1024;
let mut off = 0usize;
while off < bytes.len() {
    let end = (off + CHUNK).min(bytes.len());
    root.broadcast_into(&mut bytes[off..end]);
    off = end;
}
```

In both examples, comments mark conceptual stages and explain why transformations or constraints
exist. Comments should be added when names and blank lines alone do not make that structure obvious.
