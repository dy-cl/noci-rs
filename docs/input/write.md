# Output: `write`

The optional `write` table sets verbosity, output files and HDF5 restarts.

```lua
write = {
    -- Print progress and diagnostics, and write files under data/.
    verbose = 1,
    write_dir = "data",

    -- Write no orbitals, and write matrices as npy if requested.
    write_orbitals = false,
    write_matrices = false,
    matrix_format = "npy",

    -- Checkpoint a stochastic run every 100000 iterations, starting fresh.
    write_restart = "run.h5",
    write_restart_interval = 100000,
    read_restart = nil,
}
```

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `verbose` | integer | `1` | `0` prints results only, `1` adds progress and diagnostics, `2` adds raw arrays and matrices. Must be an integer literal. |
| `write_dir` | string | `"data"` | Output directory, created if needed. Also the default parent of the Wick cache. |
| `write_orbitals` | boolean | `false` | Write each SCF state's orbitals as HDF5 to `<write_dir>/orbitals/`. |
| `write_matrices` | boolean | `false` | Write the dense Hamiltonian and overlap matrices to `write_dir` whenever they are built, by reference NOCI and by deterministic propagation. A later build overwrites the earlier files, so with `det` they hold the extended space. |
| `matrix_format` | string | `"text"` | `"text"` writes `HAMI` and `OVLP`; `"npy"` writes `HAMI.npy` and `OVLP.npy`, much smaller and faster for large spaces. |
| `write_deterministic_coeffs` | boolean | `false` | Deterministic NOCIQMC: write the coefficient history to `<write_dir>/coefficients` and enable the relevant/null-space diagnostics. **Also starts the propagation from a uniform vector** instead of the reference NOCI state. |
| `write_excitation_hist` | boolean | `false` | Stochastic NOCIQMC: write the spawning-magnitude histogram to `<write_dir>/excitationsamples<rank>`. |
| `write_restart` | string | `RESTART.H5` in the current directory | Restart file to write. |
| `write_restart_interval` | integer | none | For QMC, count iterations in multiples of `qmc.ncycles`. For SNOCI, count completed GMRES cycles per linear solve. |
| `read_restart` | string | none | Restart file to resume from. |

## Stochastic restarts

A restart holds the populations, the shift and its controller history, and the random seed, so a
resumed run continues exactly where it stopped. NOCIQMC also keeps its overlap weight, and
JM-NOCCMC its running effective Hamiltonian. $S$-apply and $B$-apply restarts are interchangeable.
Reading checks that the restart comes from the same kind of propagation and determinant space.
Populations are stored with their indices, so a run may resume on a different number of MPI
ranks. Restarts written before this format are not read.

:::{note}
A restart is written every `write_restart_interval` iterations, and when a `STOP` file appears
in the working directory, which also ends the run cleanly. It is **not** written when a run
finishes normally, so set `write_restart_interval` to keep a restart of a completed run.
:::

## SNOCI and NOCI-PT2 restarts

Use the same `write` table for a single geometry. A single NOCI-PT2 calculation
(`snoci.max_iter = 1`) and a growing SNOCI space use the same file format.

```lua
write = {
    write_restart = "RESTART.H5",
    write_restart_interval = 1,
    -- Uncomment to continue a previous run.
    -- read_restart = "RESTART.H5",
}
```

An interval of `1` writes after every GMRES cycle, once the solver has updated the amplitudes
and measured the true residual. For `snoci.gmres.restart = 256` this can mean up to 256
matrix-vector products between writes. With any positive interval, each completed solve also
writes a restart. The writer replaces the previous file only after closing the new one.

Create `STOP` in the working directory to save after the current GMRES step, even without
periodic writes. An interrupted solve saves all live Arnoldi vectors and the small least-squares
problem. A completed PT2 solve or SNOCI iteration saves only the updated amplitudes and shared
state. Wait for the confirmation before ending the job. A forced termination can recover only
the previous complete file.

With periodic writes enabled, hitting `snoci.gmres.max_iter` during an unconverged solve
also saves and stops before promoting candidates. Increase that cumulative limit to continue.
To resume a partially completed cycle, keep the same preconditioner and, for
`"wall-chebyshev"`, the same `snoci.chebyshev_order`. The cumulative step limit must
exceed the saved step count. The restart dimension must accommodate the $k$ occupied
columns, including the $d$ retained directions, and must exceed $d$. Keeping the same
dimension preserves the original cycle boundaries. At a completed cycle boundary,
changing the preconditioner or wall order keeps the amplitudes and starts a fresh
cycle without the old deflation directions.

Keep the same molecule, reference orbitals, excitation orders, roots, state following and
imaginary shifts. The MPI rank count, GMRES restart dimension and operator storage may change.
The reader replays the recorded promotions, validates the determinant basis and candidate order,
rebuilds the operator and rechecks the true residual of each restored solution. A converged
solution usually requires no further GMRES steps. Energies and scores are recomputed before
selection. With a stochastic propagator in the same input, the restart options belong to QMC.

### File layout

The header and rank groups follow the QMC layout. Each candidate occurs in one rank group.
Rank zero partitions the replicated amplitudes among the groups. On a mid-cycle stop each
rank adds its own rows of the Arnoldi basis. Each reader collects the amplitudes and restores
the basis rows that it now owns.

| HDF5 path | Contents |
| --- | --- |
| `meta/schema`, `meta/kind`, `meta/hash` | Shared schema version, `snoci` in bytes and two 64-bit words identifying the ordered determinant space and parent orbitals. |
| `meta/state` | Three unsigned integers giving the zero-based SNOCI iteration, zero-based solve index and convergence flag. Shifts vary fastest within each root. |
| `meta/shift`, `meta/nranks` | Active imaginary shift and number of saved rank groups. |
| `rank_i/indices` | Flat candidate indices for this group, in pool order. |
| `rank_i/amplitudes` | Double-precision array of shape `(solves, candidates in group, 2)`. The last axis holds real and imaginary parts. Includes earlier solutions of this iteration and the active solution. |
| `rank_0/values/selected`, `sizes` | Ordered selected indices and the selected space size at the start of each iteration, including the current one. |
| `rank_0/values/options` | Number of excitation orders, all-excitations flag, state-following flag, excitation orders and requested roots. |
| `rank_0/values/roots`, `shifts`, `coefficients` | Resolved root indices, requested imaginary shifts and current NOCI coefficients as real and imaginary pairs. The coefficients align the phase on recovery. |
| `rank_0/values/iterations`, `cycles`, `residuals` | Cumulative GMRES steps, completed cycles and last true RMS residual for each saved solve. |

An unfinished solve can also contain an `arnoldi` group. At a deflated restart only the
$d$ retained directions and one residual direction are needed. A mid-cycle stop saves
all $k+1$ live vectors. The active amplitudes and true residual refer to the **start** of
that cycle. The step count includes the $k-d$ new operator applications made so far. A
completed NOCI-PT2 solve or SNOCI iteration has no `arnoldi` group.

| HDF5 path | Contents |
| --- | --- |
| `rank_i/arnoldi/vectors` | $k+1$ Arnoldi vectors of shape `(k+1, candidates in group, 2)`, with the same rows as `indices`. |
| `rank_0/arnoldi/hessenberg`, `rhs` | Rotated Hessenberg matrix and right-hand side of the least-squares problem. |
| `rank_0/arnoldi/leading` | Unitary reduction of the retained block, of order $d+1$, present only in a deflated cycle. |
| `rank_0/arnoldi/cosines`, `sines` | Givens rotations of fresh columns, indexed by column in the full cycle. |
| `rank_0/arnoldi/preconditioner` | Right preconditioner used to build the saved Krylov space. |
| `rank_0/arnoldi/chebyshev_order` | Wall polynomial order, present only for `"wall-chebyshev"`. |

For $N$ candidates, one saved solution uses $24N$ bytes for indices and complex amplitudes.
A stopped cycle adds approximately $16N(k+1)$ bytes for the basis across all ranks.
Leave room for the old and new files during replacement. Matrix elements, Wick intermediates
and factor tables are rebuilt.
