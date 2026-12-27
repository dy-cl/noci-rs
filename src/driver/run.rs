// driver/run.rs

// Standard library imports.
use std::fs;
use std::time::Instant;

// External crate imports.
use mpi::collective::CommunicatorCollectives;
use mpi::topology::Communicator;
use rayon::ThreadPoolBuilder;

// Crate-root imports.
use crate::driver::geometry::run_geometry;
use crate::driver::post::PostGuess;
use crate::driver::report::print_report;
use crate::driver::types::Atoms;
#[cfg(feature = "gpu")]
use crate::gpu;
use crate::input::Input;
use crate::paths::RunPaths;
use crate::write::print_input;
use crate::{Error, HSCFState, Result, SCFState};

/// Run the full program.
/// # Arguments:
/// - `input`: User input specifications.
/// # Returns:
/// - `Result<()>`: Runs all requested geometries and prints reports on success.
/// # Errors
/// - Returns an error if the output directory cannot be created or a geometry run fails.
/// # Panics
/// - Panics if the global Rayon pool or MPI runtime cannot be initialised.
pub fn run(mut input: Input) -> Result<()> {
    // Configure worker stacks before any geometry starts parallel evaluation.
    ThreadPoolBuilder::new()
        .stack_size(128 * 1024 * 1024)
        .build_global()
        .unwrap();

    // Resolve output and Wick-cache paths once for the whole geometry scan.
    let paths = RunPaths::from_input(&input);
    if input.wicks.cachedir.is_none() {
        input.wicks.cachedir = Some(paths.wicks_cache_dir.to_string_lossy().into_owned());
    }
    fs::create_dir_all(&paths.output_dir).map_err(|source| {
        Error::io(
            "failed to create output directory",
            &paths.output_dir,
            source,
        )
    })?;

    let t_total = Instant::now();
    let mut prev_states: Vec<SCFState> = Vec::new();
    let mut prev_hstates: Vec<HSCFState> = Vec::new();
    let mut prev_htracks: Vec<HSCFState> = Vec::new();
    let mut prev_guess = PostGuess::default();

    // Initialise MPI before reporting input or running collective geometry work.
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let irank = world.rank();

    // Give each rank one GPU of its node.
    #[cfg(feature = "gpu")]
    gpu::select(&world);

    if irank == 0 {
        print_input(&input);
    }
    world.barrier();

    let rlist = input.mol.r_list.clone();
    let geoms = input.mol.geoms.clone();

    // Carry converged real states, h-SCF states, holomorphic tracking states and post-reference
    // solutions to the next geometry so the scan follows the same physical solutions.
    for (i, r) in rlist.iter().copied().enumerate() {
        println!("\n");

        let atoms: &Atoms = &geoms[i];
        let res = run_geometry(
            r,
            atoms,
            &mut input,
            (&prev_states, &prev_hstates, &prev_htracks),
            &prev_guess,
            &world,
        )?;

        if irank == 0 {
            print_report(&res, &input);
        }

        prev_states = res.states.clone();
        prev_hstates = res.hstates.clone();
        prev_htracks = res.htracks.clone();
        prev_guess = res.guess.clone();
    }
    if irank == 0 {
        println!("\n Total wall time: {:?}", t_total.elapsed());
    }
    Ok(())
}
