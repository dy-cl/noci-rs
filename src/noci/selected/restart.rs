// noci/selected/restart.rs
//! Recover selected NOCI during or between GMRES cycles. The selected determinants regenerate the
//! native pool. Its ordered indices key the PT2 amplitudes in the same way as QMC populations.

mod arnoldi;

// Standard library imports.
use std::cell::OnceCell;
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::path::Path;

// External crate imports.
use hdf5::File;
use mpi::topology::Communicator;
use mpi::traits::*;
use ndarray::{Array1, Array2, Array3, s};
use num_complex::Complex64;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{NOCIIndex, NOCISpace};
use crate::input::Input;
use crate::maths::gmres::{GMRESStage, RestartSpace};
use crate::mpiutils::{broadcast, interval};
use crate::qmc::{basis_hash, restart, stop_requested};

// Parent/sibling imports.
use super::{CandidatePool, SNOCIPT2Result};

/// Standalone NOCI-PT2 is the first iteration of the same algorithm.
const KIND: &str = "snoci";

/// One saved linear system, in candidate order.
struct Solve {
    /// Completed GMRES iterations and cycles.
    progress: (usize, usize),
    /// Complex first-order amplitudes.
    x: Array1<Complex64>,
}

/// History needed to rebuild the pool and resume the current iteration.
#[derive(Default)]
pub(super) struct Restart {
    /// Size of the selected space at the start of each iteration, including the current one.
    pub(super) sizes: Vec<usize>,
    /// Energy-ordered indices of the followed states on the saved iteration.
    pub(super) roots: Option<Vec<usize>>,
    /// Saved eigenvectors for aligning the phase of each solution.
    coeffs: Vec<Array1<Complex64>>,
    /// Earlier solves followed by the interrupted solve, in root and shift order.
    solves: VecDeque<Solve>,
    /// The last solve may have been interrupted inside its Arnoldi cycle.
    pending: Option<arnoldi::Pending>,
}

/// Shared data of one SNOCI iteration. The solution is replicated, so rank zero writes all
/// rank groups, partitioned in candidate order independently of the operator distribution.
pub(super) struct Iteration<'a, T: NOCIScalar> {
    /// Input options, including the file paths.
    pub(super) input: &'a Input,
    /// Determinants in first appearance order.
    pub(super) space: &'a NOCISpace<T>,
    /// Selected determinants and external candidates.
    pub(super) selected: &'a [NOCIIndex],
    pub(super) candidates: &'a [NOCIIndex],
    /// Corrected roots and current-space eigenvectors.
    pub(super) roots: &'a [usize],
    pub(super) evecs: &'a Array2<T>,
    /// Selection history and any solutions still to restore.
    pub(super) history: &'a mut Restart,
    /// Hash evaluated only on the first write for this space.
    pub(super) hash: OnceCell<[u64; 2]>,
    /// Completed results in root and shift order.
    pub(super) results: Vec<SNOCIPT2Result>,
    /// Completed cycle counts in the same order.
    pub(super) cycles: Vec<usize>,
    /// Leave the iteration without selecting from a partial solve.
    pub(super) stopped: bool,
}

/// The stochastic propagator owns the shared restart paths in a combined calculation.
/// # Arguments:
/// - `input`: User options for the calculation.
/// # Returns:
/// - `bool`: Whether this calculation can use a single selected-space restart.
fn enabled(input: &Input) -> bool {
    input.qmc.is_none()
        && input.jmnoccmc.as_ref().is_none_or(|jm| jm.qmc.is_none())
        && input.mol.r_list.len() <= 1
}

/// Excitation and root options defining the order of the saved equations.
/// # Arguments:
/// - `input`: Current selection options.
/// # Returns:
/// - `Vec<u64>`: Number of orders, all-excitations and following flags, orders and requested roots.
fn options(input: &Input) -> Vec<u64> {
    let opts = input.snoci.as_ref().unwrap();
    let mut data = vec![
        input.excit.orders.len() as u64,
        input.excit.all as u64,
        opts.follow as u64,
    ];
    data.extend(
        input
            .excit
            .orders
            .iter()
            .chain(&opts.roots)
            .map(|&x| x as u64),
    );
    data
}

/// Read a complex column stored as pairs of real and imaginary parts.
/// # Arguments:
/// - `pairs`: Rows of two real numbers.
/// # Returns:
/// - `Array1<Complex64>`: Complex vector in the saved order.
fn unpack(pairs: &Array2<f64>) -> Array1<Complex64> {
    pairs
        .rows()
        .into_iter()
        .map(|z| Complex64::new(z[0], z[1]))
        .collect()
}

impl Restart {
    /// Initial vector for the interrupted ground-state solve.
    /// # Arguments:
    /// - `self`: State saved by the interrupted iteration.
    /// # Returns:
    /// - The saved state in the current determinant order, if present.
    pub(super) fn ground_state<T: NOCIScalar>(&self) -> Option<Array1<T>> {
        if self.roots.as_deref() != Some(&[0]) {
            return None;
        }
        self.coeffs.first().map(|c| c.mapv(T::from_complex))
    }

    /// Replay the promotions, validate the regenerated pool, then read every saved rank group.
    /// # Arguments:
    /// - `input`: Current calculation options.
    /// - `space`: Initial space with its first pool of candidates.
    /// - `selected`: Initial determinants, extended in the saved order.
    /// - `pool`: Candidate pool regenerated by the original selection updates.
    /// # Returns:
    /// - `hdf5::Result<Self>`: Saved history, or the initial space size for a fresh run.
    pub(super) fn read<T: NOCIScalar + Into<Complex64>>(
        input: &Input,
        space: &mut NOCISpace<T>,
        selected: &mut Vec<NOCIIndex>,
        pool: &mut CandidatePool,
    ) -> hdf5::Result<Self> {
        let Some(path) = input
            .write
            .read_restart
            .as_deref()
            .filter(|_| enabled(input))
        else {
            return Ok(Self {
                sizes: vec![selected.len()],
                ..Self::default()
            });
        };
        let opts = input.snoci.as_ref().unwrap();
        let file = File::open(path)?;
        let meta = file.group("meta")?;
        let values = file.group("rank_0/values")?;
        let state = meta.dataset("state")?.read_raw::<u64>()?;
        let ranks = meta.dataset("nranks")?.read_raw::<u64>()?;
        let shift = meta.dataset("shift")?.read_raw::<f64>()?;
        let shifts = values.dataset("shifts")?.read_raw::<f64>()?;
        let sizes = values.dataset("sizes")?.read_raw::<usize>()?;
        let roots = values.dataset("roots")?.read_raw::<usize>()?;
        if state.len() != 3
            || ranks.len() != 1
            || ranks[0] == 0
            || ranks[0] >= file.len()
            || state[2] > 1
            || sizes.is_empty()
            || state[0] != (sizes.len() - 1) as u64
            || sizes[0] != selected.len()
            || sizes.len() > opts.max_iter
            || sizes.windows(2).any(|w| w[0] >= w[1])
            || roots.len() != opts.roots.len()
            || roots.is_empty()
            || roots.iter().collect::<HashSet<_>>().len() != roots.len()
            || values.dataset("options")?.read_raw::<u64>()? != options(input)
            || shifts != opts.imag_shifts
        {
            return Err(
                "Incompatible SNOCI restart, selection history or root and shift options".into(),
            );
        }
        let nshift = shifts.len().max(1);
        let active = state[1] as usize;
        if active >= roots.len() * nshift
            || shift != [shifts.get(active % nshift).copied().unwrap_or(0.0)]
        {
            return Err("Inconsistent SNOCI restart solve or imaginary shift".into());
        }

        // Indices stay fixed when selected candidates leave the pool. The batch boundaries
        // preserve the order in which new excitations originally appeared.
        let indices = values.dataset("selected")?.read_raw::<usize>()?;
        if indices.len() != *sizes.last().unwrap()
            || !indices
                .iter()
                .take(selected.len())
                .copied()
                .eq(0..selected.len())
            || indices.iter().collect::<HashSet<_>>().len() != indices.len()
        {
            return Err("Invalid selected determinant indices in SNOCI restart".into());
        }
        for w in sizes.windows(2) {
            let promoted = &indices[w[0]..w[1]];
            if promoted.iter().any(|&i| i >= space.len()) {
                return Err("Unknown promoted determinant in SNOCI restart".into());
            }
            selected.extend(promoted.iter().copied().map(NOCIIndex));
            pool.update(space, &selected[w[0]..], input);
        }
        restart::validate(&meta, (KIND, basis_hash(space)))?;

        // Coefficients are much smaller than the candidate right-hand sides and transform
        // with the same phase. Check them against the new eigenvectors before using a solution.
        let c = values.dataset("coefficients")?;
        let iterations = values.dataset("iterations")?.read_raw::<usize>()?;
        let cycles = values.dataset("cycles")?.read_raw::<usize>()?;
        let residuals = values.dataset("residuals")?.read_raw::<f64>()?;
        if c.shape() != [roots.len(), selected.len(), 2]
            || iterations.len() != active + 1
            || cycles.len() != active + 1
            || residuals.len() != active + 1
            || residuals.iter().any(|r| !r.is_finite() || *r < 0.)
            || cycles.iter().zip(&iterations).any(|(n, m)| n > m)
        {
            return Err("Invalid SNOCI restart coefficients or GMRES diagnostics".into());
        }
        // A cycle-boundary restart may discard the saved directions on a change of
        // preconditioner. All rank groups must still agree on what the file contains.
        let has_arnoldi = file.group("rank_0")?.link_exists("arnoldi");
        let pending = arnoldi::Pending::read(
            &file,
            opts,
            ranks[0] as usize,
            (iterations[active], residuals[active]),
        )?;
        let mut iterations = iterations;
        if let Some(saved) = &pending {
            // The amplitude vector is the one at the start of this cycle.
            iterations[active] -= saved.k - saved.retained;
        }
        let coeffs = (0..roots.len())
            .map(|j| Ok(unpack(&c.read_slice_2d::<f64, _>(s![j, .., ..])?)))
            .collect::<hdf5::Result<Vec<_>>>()?;
        let mut solves = iterations
            .into_iter()
            .zip(cycles)
            .map(|progress| Solve {
                progress,
                x: Array1::zeros(pool.candidates.len()),
            })
            .collect::<VecDeque<_>>();

        let mut start = 0;
        for rank in 0..ranks[0] {
            let group = file.group(&format!("rank_{rank}"))?;
            let keys = group.dataset("indices")?.read_raw::<usize>()?;
            let end = start + keys.len();
            let a = group.dataset("amplitudes")?;
            if end > pool.candidates.len()
                || (start..end) != interval(pool.candidates.len(), rank as usize, ranks[0] as usize)
                || group.link_exists("arnoldi") != has_arnoldi
                || a.shape() != [solves.len(), keys.len(), 2]
                || !keys
                    .iter()
                    .copied()
                    .eq(pool.candidates[start..end].iter().map(|i| i.0))
            {
                return Err("SNOCI restart candidate order or amplitude shape mismatch".into());
            }
            for (j, solve) in solves.iter_mut().enumerate() {
                let pairs = a.read_slice_2d::<f64, _>(s![j, .., ..])?;
                if !pairs.iter().all(|v| v.is_finite()) {
                    return Err("Nonfinite PT2 amplitude in SNOCI restart".into());
                }
                solve.x.slice_mut(s![start..end]).assign(&unpack(&pairs));
            }
            start = end;
        }
        if start != pool.candidates.len() {
            return Err("Incomplete candidate coverage in SNOCI restart".into());
        }

        Ok(Self {
            sizes,
            roots: Some(roots),
            coeffs,
            solves,
            pending,
        })
    }
}

impl<T: NOCIScalar + Into<Complex64>> Iteration<'_, T> {
    /// Restore one solution, allowing the new eigensolver to choose a different phase.
    /// # Arguments:
    /// - `slot`: Position in the list of corrected roots.
    /// - `world`: Communicator sharing the root phase.
    /// # Returns:
    /// - `Option<(Array1<R>, (usize, usize))>`: Guess and completed iterations and cycles.
    pub(super) fn take<R: NOCIScalar>(
        &mut self,
        slot: usize,
        world: &impl Communicator,
    ) -> Option<(Array1<R>, (usize, usize))> {
        let solve = self.history.solves.pop_front()?;
        let old = &self.history.coeffs[slot];
        let new = self.evecs.column(self.roots[slot]);
        let dot = old
            .iter()
            .zip(new)
            .map(|(a, &b)| a.conj() * b.into())
            .sum::<Complex64>();
        let mut phase = dot / dot.norm();
        broadcast(world, &mut phase);
        if self.history.solves.is_empty()
            && let Some(saved) = &mut self.history.pending
        {
            saved.phase = phase;
        }
        assert!(
            old.iter()
                .zip(new)
                .all(|(a, &b)| (phase * a - b.into()).norm() <= 1e-7 * (1.0 + a.norm())),
            "SNOCI restart NOCI eigenvector mismatch for state {}",
            self.roots[slot]
        );

        Some((solve.x.mapv(|z| R::from_complex(phase * z)), solve.progress))
    }

    /// Respond to GMRES events. Automatic saves use updated amplitudes. A stop inside a
    /// cycle additionally preserves the unfinished Arnoldi problem.
    /// # Arguments:
    /// - `world`: MPI communicator of the solve.
    /// - `space`: Krylov storage on this rank.
    /// - `progress`: Iterations, completed cycles and true residual at the last boundary.
    /// - `stage`: Start, inner step or end of a GMRES cycle.
    /// - `solution`: Host view or lazy device download of the latest updated amplitudes.
    /// # Returns:
    /// - `bool`: Whether to stop before using the incomplete solution.
    pub(super) fn checkpoint<R, S, V>(
        &mut self,
        world: &impl Communicator,
        space: &S,
        progress: (usize, usize, f64),
        stage: GMRESStage<'_, R, S>,
        solution: impl FnOnce() -> V,
    ) -> bool
    where
        R: NOCIScalar + Into<Complex64>,
        S: RestartSpace<R>,
        V: AsRef<[R]>,
    {
        if !enabled(self.input) {
            return false;
        }
        let (mut steps, cycles, residual) = progress;
        let opts = self.input.snoci.as_ref().unwrap();
        let g = &opts.gmres;
        let write = &self.input.write;
        let rank = world.rank() as usize;
        let nranks = world.size() as usize;
        let n = self.candidates.len();
        let active = self.results.len();
        let boundary = matches!(stage, GMRESStage::Boundary(_));
        let partial = match stage {
            GMRESStage::Start(cycle) => {
                if self.history.solves.is_empty()
                    && let Some(saved) = self.history.pending.take()
                {
                    let path = write.read_restart.as_deref().unwrap();
                    saved
                        .restore(path, space, cycle, n, residual)
                        .unwrap_or_else(|e| panic!("Could not restore GMRES cycle: {e}"));
                    if rank == 0 {
                        println!(
                            "  Restored {} Arnoldi vectors through GMRES iteration {}.",
                            saved.k + 1,
                            steps + saved.k - saved.retained
                        );
                    }
                }
                return false;
            }
            GMRESStage::Step(cycle) => {
                steps += cycle.kfinal - cycle.retained();
                Some(cycle)
            }
            GMRESStage::Boundary(carried) => {
                if self.history.solves.is_empty() {
                    // The initial guess can already pass a relaxed tolerance.
                    self.history.pending = None;
                }
                if active == self.cycles.len() {
                    self.cycles.push(cycles);
                } else {
                    self.cycles[active] = cycles;
                }
                carried
            }
        };

        // Do not replace a later saved solve while checking the earlier ones.
        let converged = residual <= g.res_tol;
        let limit = steps >= g.max_iter && !converged;
        if !self.history.solves.is_empty() {
            assert!(
                !limit,
                "Increase gmres.max_iter to reconverge earlier saved PT2 solutions"
            );
            return false;
        }
        let stop = stop_requested(rank, nranks, world);
        let due = write.write_restart_interval.is_some_and(|every| {
            limit || (boundary && (converged || cycles.is_multiple_of(every)))
        });
        if !(stop || due || limit && write.read_restart.is_some()) {
            return false;
        }

        let path = write.write_restart.as_deref().unwrap_or("RESTART.H5");
        let mut temp = format!("{path}.{}.tmp", std::process::id());
        broadcast(world, &mut temp);
        let temp = Path::new(&temp);
        let mut error = None;
        if rank == 0 {
            error = self
                .write(temp, nranks, (steps, cycles, residual), solution().as_ref())
                .err()
                .map(|e| e.to_string());
        }
        broadcast(world, &mut error);

        // As in NOCIQMC, serialise writes to a non-parallel HDF5 file. Each rank owns its
        // basis rows, so no copy of the whole subspace ever needs to be gathered.
        if let Some(cycle) = partial {
            for writer in 0..nranks {
                if error.is_some() {
                    break;
                }
                let mut failed = false;
                if writer == rank
                    && let Err(err) = arnoldi::write(temp, opts, (n, rank, nranks), space, cycle)
                {
                    eprintln!("Rank {rank} failed to save Arnoldi data: {err}");
                    failed = true;
                }
                world
                    .process_at_rank(writer as i32)
                    .broadcast_into(&mut failed);
                if failed {
                    error = Some(format!("could not write Arnoldi data of rank {writer}"));
                }
            }
        }

        // Publish only after every rank has closed its group successfully.
        if rank == 0 {
            if error.is_none() {
                error = fs::rename(temp, path).err().map(|e| e.to_string());
            }
            if error.is_some() {
                let _ = fs::remove_file(temp);
            } else if stop {
                let _ = fs::remove_file("STOP");
                println!("STOP detected, wrote {path} and exiting");
            } else if limit {
                println!(
                    "GMRES reached max_iter, wrote {path}. Increase snoci.gmres.max_iter to resume."
                );
            } else {
                println!("  Checkpoint:         {path}");
            }
        }
        broadcast(world, &mut error);
        if let Some(err) = error {
            panic!("Could not write SNOCI restart {path}: {err}");
        }
        self.stopped = stop || limit;
        self.stopped
    }

    /// Write one file with disjoint contiguous slices of all amplitudes solved so far.
    /// # Arguments:
    /// - `path`: Temporary path adjacent to the restart.
    /// - `nranks`: Number of rank groups.
    /// - `progress`: GMRES iterations, completed cycles and residual of the current solve.
    /// - `x`: Replicated first-order amplitudes at the end of this cycle.
    /// # Returns:
    /// - `hdf5::Result<()>`: Error of the first failed write or close.
    fn write<R: NOCIScalar + Into<Complex64>>(
        &self,
        path: &Path,
        nranks: usize,
        progress: (usize, usize, f64),
        x: &[R],
    ) -> hdf5::Result<()> {
        let (iterations, cycles, residual) = progress;
        if !residual.is_finite() || !x.iter().all(|&v| v.into().is_finite()) {
            return Err("Nonfinite GMRES solution".into());
        }
        let opts = self.input.snoci.as_ref().unwrap();
        let it = self.history.sizes.len() - 1;
        let active = self.results.len();
        let shift = opts
            .imag_shifts
            .get(active % opts.imag_shifts.len().max(1))
            .copied()
            .unwrap_or(0.0);
        let state = [
            it as u64,
            active as u64,
            u64::from(residual <= opts.gmres.res_tol),
        ];
        let hash = *self.hash.get_or_init(|| basis_hash(self.space));
        let file = restart::create(path, (KIND, hash), state, shift, nranks)?;

        for rank in 0..nranks {
            let group = file.create_group(&format!("rank_{rank}"))?;
            let rows = interval(x.len(), rank, nranks);
            let (start, end) = (rows.start, rows.end);
            let keys = self.candidates[start..end]
                .iter()
                .map(|i| i.0 as u64)
                .collect::<Vec<_>>();
            group
                .new_dataset_builder()
                .with_data(&keys)
                .create("indices")?;
            let a = group
                .new_dataset::<f64>()
                .shape((active + 1, end - start, 2))
                .create("amplitudes")?;
            for j in 0..=active {
                let mut pairs = Array2::<f64>::zeros((end - start, 2));
                for (i, mut row) in pairs.rows_mut().into_iter().enumerate() {
                    let z = if j == active {
                        x[start + i].into()
                    } else {
                        self.results[j].gmres.x[start + i]
                    };
                    row[0] = z.re;
                    row[1] = z.im;
                }
                a.write_slice(&pairs, s![j, .., ..])?;
            }
            let values = group.create_group("values")?;
            if rank != 0 {
                continue;
            }

            // These arrays are shared by every rank. Store them only once.
            let selected = self.selected.iter().map(|i| i.0 as u64).collect::<Vec<_>>();
            let mut counts = self
                .results
                .iter()
                .map(|r| r.gmres.iterations)
                .collect::<Vec<_>>();
            let mut completed = self.cycles[..active].to_vec();
            let mut residuals = self
                .results
                .iter()
                .map(|r| r.gmres.residual_rms)
                .collect::<Vec<_>>();
            counts.push(iterations);
            completed.push(cycles);
            residuals.push(residual);
            let coeffs =
                Array3::from_shape_fn((self.roots.len(), selected.len(), 2), |(j, i, part)| {
                    let z: Complex64 = self.evecs[[i, self.roots[j]]].into();
                    if part == 0 { z.re } else { z.im }
                });
            values
                .new_dataset_builder()
                .with_data(&selected)
                .create("selected")?;
            values
                .new_dataset_builder()
                .with_data(&self.history.sizes)
                .create("sizes")?;
            values
                .new_dataset_builder()
                .with_data(&options(self.input))
                .create("options")?;
            values
                .new_dataset_builder()
                .with_data(self.roots)
                .create("roots")?;
            values
                .new_dataset_builder()
                .with_data(&opts.imag_shifts)
                .create("shifts")?;
            values
                .new_dataset_builder()
                .with_data(&coeffs)
                .create("coefficients")?;
            values
                .new_dataset_builder()
                .with_data(&counts)
                .create("iterations")?;
            values
                .new_dataset_builder()
                .with_data(&completed)
                .create("cycles")?;
            values
                .new_dataset_builder()
                .with_data(&residuals)
                .create("residuals")?;
        }
        file.flush()?;
        file.close()
    }
}
