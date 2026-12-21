# Installation

## Requirements

- Rust 1.90.0 with Cargo. The repository's `rust-toolchain.toml` selects this toolchain
  automatically when you use `rustup`.
- HDF5 development libraries compatible with the `hdf5` Rust crate.
- OpenBLAS and LAPACK.
- An MPI compiler and runtime.
- MolSSI Basis Set Exchange data {cite}`pritchard2019` for the named basis sets used by
  libcint {cite}`sun2015`.

## Basis-set data

`noci-rs` reads named basis sets from a checkout of the Basis Set Exchange. The tested data
version is `4adaf1372c7101620ca1a9f3130be9ae97fb8f30`. Point `BSE_DATA_DIR` at its `data`
directory:

```bash
git clone https://github.com/MolSSI-BSE/basis_set_exchange.git basis_set_exchange
git -C basis_set_exchange checkout 4adaf1372c7101620ca1a9f3130be9ae97fb8f30
export BSE_DATA_DIR="$PWD/basis_set_exchange/basis_set_exchange/data"
```

:::{warning}
Without `BSE_DATA_DIR` the program aborts when it parses the basis set. Export it in every shell
or job script that runs `noci-rs`.
:::

## Build

```bash
git clone https://github.com/dy-cl/noci-rs
cd noci-rs
cargo build --release
```

The executable is `target/release/noci-rs`.

## Build options

### Fixed-rank Wick kernels

`MAXEXCIT` sets the largest total excitation rank compiled into the scalar and SIMD fixed-rank
Wick kernels. It defaults to four:

```bash
MAXEXCIT=3 cargo build --release
```

For a two-spin determinant pair, a specialised kernel is used when both
$R_{X\alpha} + R_{X\beta} \le$ `MAXEXCIT` and $R_{W\alpha} + R_{W\beta} \le$ `MAXEXCIT`.
Higher excitation ranks are still supported through generic fallbacks: `MAXEXCIT` controls
cache width and monomorphisation, not the largest excitation rank that can be evaluated. AVX2 and
AVX-512 pack four and eight determinant pairs per lane respectively; neither limits the excitation
rank.

### More than 128 orbitals

Occupations are stored as bitstrings of up to 128 orbitals per spin. For a larger basis, build
with

```bash
cargo build --release --features wide
```

which allows 256. A calculation whose basis exceeds the limit of the build stops at startup with
an error.

### Timing counters

```bash
cargo build --release --features timings
```

This adds routine-level call counts and timing summaries to the output.

:::{warning}
The instrumentation slows the whole program down massively, and its timings misrepresent where
the time goes in a normal build. Use it only to see how calls are distributed across routines. To
find hot spots, profile an ordinary release build with a sampling profiler such as `perf`.
:::

### GNOCC

[GNOCC](../methods/nocc.md#generalised-normal-ordered-nocc) is behind the `gnocc` feature:

```bash
cargo build --release --features gnocc
```

Its coupled-cluster equations are not written by hand. The build script expands the energy and
residual equations, together with the metric and zeroth-order operator of the first-order
interacting space, by Wick's theorem in generalised normal order. It spin adapts the result and
stores it as *term tables*, each term a contraction of amplitudes, integrals and density cumulants,
cached under `build/generated/`. Set `WICKFORCEREGENERATE=1` to regenerate them.
Compiling with this feature takes much longer, so leave it off unless you need GNOCC. JM-NOCCMC
does not need it.

### NVIDIA GPUs

```bash
cargo build --release --features gpu
```

This moves the Wick's intermediates build, the SNOCI couplings and the NOCI-PT2 solves onto NVIDIA
GPUs, one per MPI rank: each rank takes a GPU of its node in turn, so two ranks on a node with two
GPUs use one each. It needs the CUDA toolkit at build time, with `nvcc` on `PATH` or named by the
`NVCC` environment variable, and the CUDA libraries on `LD_LIBRARY_PATH` at run time. The kernels
are compiled at build time to native code for the RTX 30 series (compute capability 8.6) and the
H100 and H200 (9.0); newer GPUs compile the bundled 9.0 PTX on their first run. List other compute
capabilities in `CUDA_ARCHS`, for example `CUDA_ARCHS="90"` for the H200 alone. Each kernel is
compiled three times, for real calculations, for real calculations with complex vectors (imaginary
shifts) and for complex calculations.

:::{note}
The native compile needs more than 16 GB of memory per GPU architecture. On a machine with less,
build with `CUDA_ARCHS=""`: the kernels are then embedded as PTX only, which the driver compiles on
the first run, taking several minutes, and caches for later runs. Raise the cache to hold all three
variants with `CUDA_CACHE_MAXSIZE=4294967296`. The complex kernels need more than 10 GB to compile
even this way; a smaller `MAXEXCIT`, such as `MAXEXCIT=2`, shrinks them at some cost in speed.
:::

For production SNOCI calculations that regenerate spin factors, keep full
compiler optimisation for `src/noci/factorise/onebody/device.cu`. Applying
`--Ofast-compile=mid` to this file can substantially slow down each GMRES
application. The default build uses full optimisation.

The CPU and GPU share the occupied-orbital SVD, zero-overlap decisions and tensor offsets.
The GPU constructs the Wick contractions, updates the Fock columns for each root and extends
the contractions for the density. The calculation uses double precision throughout.

For an in-memory run with one rank per node, four-index Wick tensors stay on the GPU. A CPU
evaluator can request individual tensors on first use. A disk cache or multiple ranks sharing
a node require a complete host copy. The cache format is unchanged.

During construction the GPU must hold the AO integrals, transformation buffers and the final
Wick tensors together. If an allocation fails, the program reports the error and builds the
intermediates on the CPU. The completed tensors can still be uploaded for evaluation if they
fit once the temporary buffers have been released. During SNOCI, each rank retains its
same-parent Hamiltonian integrals across roots and iterations. Candidate rows are shared
between roots of the current iteration. Allow for these arrays as well as the GMRES vectors
when choosing a restart length.
