// noci/selected/step.rs

// Standard library imports.
use std::cell::OnceCell;
use std::collections::HashMap;

// External crate imports.
#[cfg(feature = "gpu")]
use cudarc::driver::CudaSlice;
use mpi::topology::Communicator;
use ndarray::{Array1, Array2, Axis, concatenate, s};
use num_complex::Complex64;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::Bits;
#[cfg(feature = "gpu")]
use crate::determinant::DeviceNOCISpace;
use crate::determinant::{NOCIIndex, NOCISpace};
#[cfg(feature = "gpu")]
use crate::elements::DeviceOrthogonal;
use crate::elements::nonorthogonalwicks::WicksShared;
use crate::elements::{FockData, NOCIData};
use crate::elements::{
    build_fock_mo_cache, build_noci_spin_square, noci_density, update_wicks_fock,
};
#[cfg(feature = "gpu")]
use crate::gpu::Device;
use crate::input::{SNOCIOptions, SNOCIPreconditioner, SNOCIStorage, StateType};
use crate::maths::davidson::general_evp_davidson;
#[cfg(feature = "gpu")]
use crate::maths::gmres::{DeviceKrylov, KrylovSpace};
use crate::maths::gmres::{GMRESPrint, GMRESResult, HostKrylov, deflate, gmres_with_restart};
use crate::maths::{adjoint, general_evp};
#[cfg(feature = "gpu")]
use crate::mpiutils::unanimous;
use crate::mpiutils::{DistributedRows, broadcast, broadcast_array1};
use crate::noci::{OneBodyFactorisation, OneBodyScratch, build_noci_hs};
use crate::scf::fock;
use crate::time_call;
use crate::{PostSCFData, input::Input};

// Parent/sibling imports.
use super::guess::FollowedStates;
use super::restart::{Iteration, Restart};
use super::{CandidatePool, PT2Guess, PT2ProjectedOperator, SNOCIPT2Result, SNOCIState};
#[cfg(feature = "gpu")]
use super::{
    DevicePT2Projection, DevicePreconditioner, apply_factorised_shifted_omega_m_device,
    apply_factorised_shifted_omega_m_mpi_device,
};
use super::{
    apply_factorised_omega_s, apply_factorised_shifted_omega_m,
    apply_factorised_shifted_omega_m_mpi, apply_shifted_omega_m, build_candidate_m,
    build_candidate_m_diag, build_candidate_s_diag, build_preconditioner, build_snoci_couplings,
    fock_variance, projected_fock, projected_overlap, select_candidates,
};

/// Minimum selected-space dimension for a ground-state Davidson solve.
const DAVIDSONMIN: usize = 4096;

/// Hamiltonian, overlap and spin-squared blocks between the selected determinants, in
/// selected-space order.
/// `H`, `S` and `S^2` do not depend on the corrected NOCI state, so these blocks are built once and
/// bordered as determinants are promoted, rather than rebuilt every SNOCI iteration. The
/// candidate-current blocks are never stored: the NOCI-PT2 problem needs them only contracted
/// with the current state, as evaluated by `build_snoci_couplings`.
struct SNOCIBlocks<T: NOCIScalar> {
    /// Selected-selected Hamiltonian `H_{ij}`.
    h_ii: Array2<T>,
    /// Selected-selected overlap `S_{ij}`.
    s_ii: Array2<T>,
    /// Selected-selected spin-squared matrix `\langle i|S^2|j\rangle`.
    ss_ii: Array2<T>,
}

/// Selected and candidate spaces shared by every root of one iteration. The operator
/// acts on dense candidate indices, while coupling rows use indices in the full space.
struct SNOCISpaces<'a, T: NOCIScalar> {
    /// Full determinant space used for Hamiltonian couplings.
    space: &'a NOCISpace<T>,
    /// Current variational determinants in the full space.
    selected: &'a [NOCIIndex],
    /// Candidate bras contracted here against every selected ket.
    candidates: &'a [NOCIIndex],
    rows: Option<DistributedRows>,
    /// Candidate subset used by the projected operator.
    basis: NOCISpace<T>,
    /// Dense indices into the candidate subset.
    indices: Vec<NOCIIndex>,
    /// Parent integrals shared by the orthogonal GPU evaluations.
    #[cfg(feature = "gpu")]
    device_mocache: Option<&'a DeviceOrthogonal<T>>,
    /// Resident selected and candidate determinant spaces.
    #[cfg(feature = "gpu")]
    device: Option<(DeviceNOCISpace, DeviceNOCISpace)>,
}

impl<T: NOCIScalar> SNOCIBlocks<T> {
    /// Build `H_{ij}`, `S_{ij}` and `\langle i|S^2|j\rangle` for a selected space.
    /// # Arguments:
    /// - `data`: Shared NOCI matrix-element data over the determinant space.
    /// - `selected`: Selected determinants.
    /// # Returns:
    /// - `SNOCIBlocks<T>`: Selected-selected blocks.
    fn new(
        data: &NOCIData<'_, T>,
        selected: &[NOCIIndex],
    ) -> Self {
        let (h_ii, s_ii, _) = build_noci_hs(data, selected, selected, true);
        let ss_ii = build_noci_spin_square(data, selected, selected);

        Self { h_ii, s_ii, ss_ii }
    }

    /// Border the blocks with the `promoted` determinants that have joined the selected space,
    /// `A \leftarrow [[A, P^\dagger], [P, D]]`, where `P` holds the promoted rows against the earlier
    /// selected determinants and `D` the promoted-promoted block.
    /// # Arguments:
    /// - `self`: Hamiltonian, overlap and spin-squared blocks before promotion.
    /// - `data`: Shared NOCI matrix-element data over the extended determinant space.
    /// - `selected`: Selected space after the promotion, ending with `promoted`.
    /// - `promoted`: Determinants promoted to the selected space in this iteration.
    /// # Returns:
    /// - `()`: Updates the blocks in place.
    fn extend(
        &mut self,
        data: &NOCIData<'_, T>,
        selected: &[NOCIIndex],
        promoted: &[NOCIIndex],
    ) {
        let earlier = &selected[..selected.len() - promoted.len()];

        // Border a block `A` with the promoted rows `P` and the promoted-promoted block `D`.
        let border = |a: &Array2<T>, p: &Array2<T>, d: &Array2<T>| {
            let top = concatenate![Axis(1), a.view(), adjoint(p).view()];
            let bottom = concatenate![Axis(1), p.view(), d.view()];

            concatenate![Axis(0), top, bottom]
        };

        // Hamiltonian and overlap rows of the promoted determinants.
        let (h_pi, s_pi, _) = build_noci_hs(data, promoted, earlier, false);
        let (h_pp, s_pp, _) = build_noci_hs(data, promoted, promoted, true);

        self.h_ii = border(&self.h_ii, &h_pi, &h_pp);
        self.s_ii = border(&self.s_ii, &s_pi, &s_pp);

        // Spin-squared rows of the promoted determinants against every selected determinant.
        let ss_p = build_noci_spin_square(data, promoted, selected);
        let ss_pi = ss_p.slice(s![.., ..earlier.len()]).to_owned();
        let ss_pp = ss_p.slice(s![.., earlier.len()..]).to_owned();

        self.ss_ii = border(&self.ss_ii, &ss_pi, &ss_pp);
    }
}

/// Solve `H c = E S c` in the selected space. Following states needs the full spectrum.
/// # Arguments:
/// - `blocks`: Variational matrices in selection order.
/// - `opts`: Requested roots and state-following policy.
/// - `previous`: Last variational state before promotion.
/// - `history`: Saved state when resuming an interrupted iteration.
/// - `tol`: Overlap cutoff.
/// - `world`: Ranks applying the matrices.
/// # Returns:
/// - Eigenvalues and metric-normalised columns covering the requested roots.
fn snoci_evp<T: NOCIScalar + Into<Complex64>>(
    blocks: &SNOCIBlocks<T>,
    opts: &SNOCIOptions,
    previous: Option<&SNOCIState<T>>,
    history: &Restart,
    tol: f64,
    world: &impl Communicator,
) -> (Array1<f64>, Array2<T>) {
    let (h, s) = (&blocks.h_ii, &blocks.s_ii);
    if h.nrows() >= DAVIDSONMIN && opts.roots == [0] && !opts.follow {
        // Promotions append rows, so the previous state has zero coefficients
        // on the new determinants. A checkpoint already spans the current space.
        let guess = previous
            .map(|state| {
                let mut c = Array1::zeros(h.nrows());
                c.slice_mut(s![..state.coeffs.len()]).assign(&state.coeffs);
                c
            })
            .or_else(|| history.ground_state());

        if let Some(c) = guess
            && let Some((e, c)) = general_evp_davidson(h, s, c, tol, world)
        {
            return (Array1::from_vec(vec![e]), c.insert_axis(Axis(1)));
        }
    }

    general_evp(h, s, true, tol)
}

/// Return the real spin string of a scalar used for printed and stored energies.
/// # Arguments:
/// - `z`: Scalar value.
/// # Returns:
/// - `f64`: Real spin string.
fn scalar_real<T: NOCIScalar + Into<Complex64>>(z: T) -> f64 {
    z.into().re
}

/// Return a SNOCI state with empty selected, candidate score, and EPT2 fields.
/// # Arguments:
/// - `ecurrent`: Current NOCI energy.
/// - `coeffs`: Current-space ground-state eigenvector.
/// - `hcurrent`: Hamiltonian matrix in the current space.
/// - `scurrent`: Overlap matrix in the current space.
/// # Returns:
/// - `SNOCIState`: SNOCI state with empty selected determinants, empty candidate scores, and
///   zero EPT2 correction.
fn empty_state<T: NOCIScalar>(
    ecurrent: f64,
    coeffs: Array1<T>,
    hcurrent: Array2<T>,
    scurrent: Array2<T>,
) -> SNOCIState<T> {
    SNOCIState {
        ecurrent,
        coeffs,
        hcurrent,
        scurrent,
        selected: Vec::new(),
        pt2: Vec::new(),
        guess: PT2Guess::default(),
    }
}

/// Print the start of a SNOCI iteration block.
/// # Arguments:
/// - `it`: SNOCI iteration index.
/// # Returns:
/// - `()`: Prints the SNOCI iteration block header to standard output.
fn print_snoci_iteration_start(it: usize) {
    if it > 0 {
        println!("{}", "=".repeat(100));
    }
    println!("SNOCI iteration: {}", it);
}

/// Report the determinant counts once the candidate pool is ready.
/// # Arguments:
/// - `n_current`: Number of selected determinants.
/// - `n_candidates`: Number of candidates before MPI row partitioning.
/// # Returns:
/// - `()`: Prints the current and candidate space sizes.
fn print_snoci_space_sizes(
    n_current: usize,
    n_candidates: usize,
) {
    println!();
    println!("  NCurr:     {}", n_current);
    println!("  NCand (R): {}", n_candidates);
    println!("  NCand:     {}", n_candidates);
    println!();
}

/// Print the status message for building the cached shifted Fock matrix.
/// # Arguments:
/// - `n`: Number of candidates.
/// # Returns:
/// - `()`: Prints the shifted Fock build message to standard output.
fn print_build_candidate_m<T: NOCIScalar>(n: usize) {
    let nelem = n * (n + 1) / 2;
    let mib = nelem as f64 * std::mem::size_of::<T>() as f64 / 1024.0 / 1024.0;
    println!(
        "  Building upper triangle shifted Fock matrix ({} elements, {:.3} MiB)...",
        nelem, mib
    );
}

/// Print candidate full-M storage required for a packed upper-triangular matrix.
/// # Arguments:
/// - `n`: Number of candidates.
/// # Returns:
/// - `()`: Prints the packed full-M storage estimate to standard output.
fn print_candidate_m_storage<T: NOCIScalar>(n: usize) {
    let nelem = n
        .checked_mul(n + 1)
        .and_then(|x| x.checked_div(2))
        .expect("packed candidate matrix length overflow");
    let mib = nelem as f64 * std::mem::size_of::<T>() as f64 / 1024.0 / 1024.0;
    println!("  Estimated storage required for full_m (MiB): {:.3}", mib);
}

/// Print spin-factorised one-body factor-table storage required for this candidate basis.
/// # Arguments:
/// - `data`: Shared candidate NOCI data defining spin-string topology.
/// - `fock`: Current generalised-Fock data identifying orthogonal same-parent shortcuts.
/// - `operator`: Prepared operator, when available, identifying local SD contractions.
/// # Returns:
/// - `()`: Prints the raw factor-table storage estimate to standard output.
fn print_factor_table_storage<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    fock: &FockData<'_, T>,
    operator: Option<&OneBodyFactorisation<T>>,
) {
    let nbytes = OneBodyFactorisation::storage_bytes(data, fock, operator);
    let mib = nbytes as f64 / 1024.0 / 1024.0;
    println!(
        "  Estimated storage required for factor_tables (MiB): {:.3}",
        mib
    );
}

/// Print the SNOCI result for a completed iteration.
/// # Arguments:
/// - `it`: SNOCI iteration index.
/// - `n_current`: Number of determinants in the current selected space.
/// - `e0`: RHF reference energy used to define the correlation energy.
/// - `state`: SNOCI state for the current iteration.
/// # Returns:
/// - `()`: Prints the SNOCI iteration result to standard output.
fn print_snoci_iteration_result<T: NOCIScalar>(
    it: usize,
    n_current: usize,
    e0: f64,
    state: &SNOCIState<T>,
) {
    println!();
    println!("  SNOCI result");
    println!("  {}", "-".repeat(98));
    println!("  Iteration:          {}", it);
    println!("  NCurr:              {}", n_current);
    println!("  NSelect:            {}", state.selected.len());
    println!("  E:                  {:.12}", state.ecurrent);
    println!("  Ecorr:              {:.12}", state.ecurrent - e0);

    for r in &state.pt2 {
        println!();
        println!("  NOCI-PT2 result");
        println!("  NOCI state:         {}", r.root);
        println!("  <S^2>:              {:.12}", r.s2);
        println!("  Imag shift:         {:.12}", r.imag_shift);
        println!("  EPT2:               {:.12}", r.ept2);
        println!("  E + EPT2:           {:.12}", r.e_noci + r.ept2);
        println!("  <Psi1|Psi1>:        {:.12}", r.norm);
        println!("  ErPT2:              {:.12}", r.rpt2);
        println!("  E + ErPT2:          {:.12}", r.e_noci + r.rpt2);
        println!("  Max |a_i|:          {:.12}", r.max_abs_a);
        println!("  Max |v_i|:          {:.12}", r.max_abs_v);
        println!("  Max |a_i v_i|:      {:.12}", r.max_abs_av);
        println!("  GMRES residual:     {:.12}", r.gmres.residual_rms);
        println!("  GMRES iterations:   {}", r.gmres.iterations);
        println!("  GMRES converged:    {}", r.gmres.converged);
        println!("  {}", "-".repeat(98));
    }
}

/// Solve the state-specific NOCI-PT2 problem `M^\Omega(\epsilon) a(\epsilon) = -V^\Omega` for one
/// NOCI state of the current space at every imaginary shift.
/// The generalised Fock operator, `E_0`, the projector `Q = 1 - |\Psi\rangle\langle\Psi|` and
/// `V^\Omega` are all built from the chosen state, so each state needs its own Fock-dependent
/// intermediates and GMRES solve. The selected-space blocks do not depend on the state and are
/// passed in.
/// # Arguments:
/// - `post`: Data shared by post-SCF methods.
/// - `iteration`: Current spaces, root data, saved solutions and completed PT2 results.
/// - `spaces`: Candidate subset, its local indices and the shared GPU rows.
/// - `blocks`: State-independent Hamiltonian and overlap blocks of the selected space.
/// - `target`: Position in `snoci.roots`, energy and current-space eigenvector.
/// - `wicks`: Mutable Wick's intermediates, whose Fock intermediates are rebuilt for this state.
/// - `run`: MPI communicator and guesses from the previous iteration or geometry.
/// # Returns:
/// - `()`: Appends the PT2 results for this state, one per imaginary shift.
fn solve_pt2_state<T, R, C>(
    post: &PostSCFData<'_, T>,
    iteration: &mut Iteration<'_, T>,
    spaces: &mut SNOCISpaces<'_, T>,
    blocks: &SNOCIBlocks<T>,
    target: (usize, f64, &Array1<T>),
    mut wicks: Option<&mut WicksShared<T>>,
    run: (&C, &PT2Guess),
) where
    T: NOCIScalar + Into<Complex64>,
    R: NOCIScalar + From<T> + Into<Complex64>,
    C: Communicator,
{
    let input = iteration.input;
    let opts = input.snoci.as_ref().unwrap();
    let (space, selected_space, candidates, candidate_basis) = (
        spaces.space,
        spaces.selected,
        spaces.candidates,
        &spaces.basis,
    );
    let (slot, e_noci, coeffs) = target;
    let root = iteration.roots[slot];
    let it = iteration.history.sizes.len() - 1;
    let (world, previous) = run;
    let report = world.rank() == 0;

    // `\langle S^2\rangle = c^\dagger \langle i|S^2|j\rangle c / c^\dagger S c` identifies the spin of the
    // corrected state in the printed results.
    let coeffs_conj = coeffs.mapv(|x| x.conj());
    let ss_c = coeffs_conj.dot(&blocks.ss_ii.dot(coeffs));
    let s_c = coeffs_conj.dot(&blocks.s_ii.dot(coeffs));
    let s2 = scalar_real(ss_c) / scalar_real(s_c);

    if report {
        println!();
        println!("  NOCI state:         {}", root);
        println!("  E:                  {:.12}", e_noci);
        println!("  <S^2>:              {:.12}", s2);
        println!();
        println!("  NOCI-PT2 preparation");
        println!("  {}", "-".repeat(98));
        println!("  Building NOCI density matrices...");
    }

    // Form multireference NOCI density and generalised AO Focks.
    let (da, db) = {
        let wview = wicks.as_ref().map(|ws| ws.view());
        let data = NOCIData::new(post.ao, space, input, post.tol, wview);
        #[cfg(feature = "gpu")]
        let data = data.withdevice(wicks.as_ref().and_then(|ws| ws.device()), None);

        noci_density(&data, selected_space, coeffs)
    };

    if report {
        println!("  Building generalised Fock matrices...");
    }
    let mut focks = time_call!(crate::timers::selected::add_build_generalised_fock, {
        fock(&post.ao.h, &post.ao.eri_coul, &da, &db)
    });

    // Threaded density reductions can differ in the last bit. All candidate rows
    // must use the same generalised Fock operator before they are gathered.
    if spaces.rows.is_some() {
        broadcast(world, &mut focks);
    }
    let (fa, fb) = focks;

    // Transform Focks into MO basis for each reference.
    let fock_mocache = build_fock_mo_cache(&fa, &fb, &post.space.parents, &post.ao.s, post.tol);

    // Update the Wick's intermediates if using them.
    if input.wicks.enabled
        && let Some(ws) = wicks.as_deref_mut()
    {
        if report {
            println!("  Updating Wick intermediates...");
        }
        update_wicks_fock(&fa, &fb, &post.space.parents, &post.ao.s, post.tol, ws);
    }

    // Contract the candidate-current Hamiltonian, overlap and Fock blocks with the current state.
    let wview = wicks.as_ref().map(|ws| ws.view());
    let data = NOCIData::new(post.ao, space, input, post.tol, wview).withmocache(post.mocache);
    #[cfg(feature = "gpu")]
    let data = data.withdevice(
        wicks.as_ref().and_then(|ws| ws.device()),
        spaces.device_mocache,
    );

    let fock = FockData::new(&fock_mocache, &fa, &fb);
    if report {
        println!("  Computing candidate couplings...");
    }
    let (mut projection, mut v_omega) = build_snoci_couplings(
        &data,
        &fock,
        selected_space,
        (candidates, spaces.rows.as_ref()),
        coeffs,
        e_noci,
        #[cfg(feature = "gpu")]
        spaces.device.as_ref(),
    );

    // The selected-selected contraction remains replicated. If the candidate rows
    // could not be split, use rank zero's vectors too so GMRES stops on all ranks together.
    broadcast(world, &mut projection.e0);
    if spaces.rows.is_none() && world.size() > 1 {
        for vector in [
            &mut projection.s_a0,
            &mut projection.s_0a,
            &mut projection.f_a0,
            &mut projection.f_0a,
            &mut v_omega,
        ] {
            broadcast_array1(world, vector);
        }
    }

    // `M^\Omega(\epsilon) a(\epsilon) = -V^\Omega` is solved in scalar `R`.
    // Chemistry-derived projection vectors and `V^\Omega` cross the scalar boundary only here.
    let krylov_projection = projection.cast::<R>();
    let v_omega_krylov = v_omega.mapv(<R as From<T>>::from);

    // PT2's numerical plan uses dense candidate-local indices into the candidate subset.
    let operator_data =
        NOCIData::new(post.ao, candidate_basis, input, post.tol, wview).withmocache(post.mocache);

    // Pair the resident Wick tensors with the same-parent integrals used by
    // the orthogonal evaluator.
    #[cfg(feature = "gpu")]
    let operator_data = operator_data.withdevice(
        wicks.as_ref().and_then(|ws| ws.device()),
        spaces.device_mocache,
    );

    let op = PT2ProjectedOperator {
        data: &operator_data,
        fock: &fock,
        candidates: &spaces.indices,
        projection: &projection,
    };

    // Without a stored operator, products go through the spin factorisation whenever every
    // parent pair can be served, with or without Wick intermediates.
    let factorise = matches!(opts.full_m, SNOCIStorage::None);
    if report {
        if factorise {
            println!("  Constructing factorised one-body operator...");
        }
        println!();
    }

    let one_body = if factorise {
        let cache = input.wicks.cachedir.as_deref().unwrap_or(".");
        #[cfg(feature = "gpu")]
        let operator_data = NOCIData {
            device_space: spaces.device.as_ref().map(|(_, candidates)| candidates),
            ..operator_data
        };
        OneBodyFactorisation::new::<R>(
            &operator_data,
            &fock,
            std::path::Path::new(cache),
            (space, selected_space),
            world,
            it,
            opts.factor_tables,
        )
    } else {
        None
    };

    if report {
        print_candidate_m_storage::<T>(op.candidates.len());
        print_factor_table_storage(&operator_data, &fock, one_body.as_ref());
    }

    // Free the sorted rows before allocating the last root's Krylov basis.
    #[cfg(feature = "gpu")]
    if slot + 1 == opts.roots.len() {
        spaces.device = None;
    }

    // The explicit solver can reuse the packed triangle of `F - E_0 S` for
    // every Krylov product and imaginary shift of this root.
    let mut m = if factorise {
        None
    } else {
        if report {
            print_build_candidate_m::<T>(op.candidates.len());
        }

        // Give each rank a separate mapping so a rebuild cannot truncate a
        // file still in use on another rank.
        let path = matches!(opts.full_m, SNOCIStorage::Disk).then(|| {
            let cache = input.wicks.cachedir.as_deref().unwrap_or(".");
            std::path::Path::new(cache).join(format!("snoci_m_rank{}_iter{}.bin", world.rank(), it))
        });

        Some(build_candidate_m(&op, path.as_deref(), world.size() == 1))
    };

    let m_slice = m.as_ref().map(|m| m.as_slice());

    // Candidate diagonals are needed only for actual preconditioners.
    let (mut m_diag, factorised_s_diag) = match opts.preconditioner {
        SNOCIPreconditioner::None => (None, None),
        SNOCIPreconditioner::Diag
        | SNOCIPreconditioner::Woodbury
        | SNOCIPreconditioner::FockScaled => {
            if let Some(one_body) = one_body.as_ref() {
                let (m_diag, s_diag) = one_body.one_body_diagonals(T::from_real(-op.projection.e0));
                (Some(m_diag), Some(s_diag))
            } else {
                (Some(build_candidate_m_diag(&op, m_slice)), None)
            }
        }
    };

    let shifts = if opts.imag_shifts.is_empty() {
        vec![0.0]
    } else {
        opts.imag_shifts.clone()
    };

    // Shifted diagonal data are also unnecessary when GMRES is unpreconditioned.
    let mut s_diag = if m_diag.is_some() && shifts.iter().any(|&imag_shift| imag_shift != 0.0) {
        factorised_s_diag.or_else(|| Some(build_candidate_s_diag(&op)))
    } else {
        None
    };

    // The preconditioner enters GMRES too, so it follows rank 0 like the other inputs.
    for diagonal in [m_diag.as_mut(), s_diag.as_mut()].into_iter().flatten() {
        broadcast_array1(world, diagonal);
    }

    // The variance is independent of the shift. Both backends use the same diagonal
    // and apply the existing rank-two Woodbury inverse on their own vectors.
    let variance = matches!(opts.preconditioner, SNOCIPreconditioner::FockScaled).then(|| {
        // Only orthonormal parent frames admit the occupied-to-virtual sum.
        if op
            .fock
            .fock_mocache
            .iter()
            .any(|f| !f.orthogonal_slater_condon)
        {
            if report {
                eprintln!("fock-scaled requires orthonormal orbitals within each parent");
            }
            world.abort(1);
        }

        let mut v = if world.rank() == 0 {
            fock_variance(&op)
        } else {
            Array1::zeros(op.candidates.len())
        };
        broadcast_array1(world, &mut v);
        v
    });

    let rhs = v_omega_krylov.mapv(|x| -x);
    let mut one_body_scratch: Option<OneBodyScratch<T, R>> = one_body
        .as_ref()
        .map(|factorisation| factorisation.scratch());

    // The preconditioner has read the diagonal. The explicit product can now
    // take ownership of any resident packed matrix.
    let mut apply_m = projected_fock(&op, &krylov_projection, m.as_mut(), world);

    // Factorised solves never need explicit overlap rows. Prepare them on the
    // first explicit overlap product and reuse them across imaginary shifts.
    let mut overlap = None;
    let mut apply_q = |x: &Array1<R>| {
        overlap.get_or_insert_with(|| projected_overlap(&op, &krylov_projection, world))(x)
    };

    // The operator and preconditioner act on full vectors. Only the basis is distributed.
    let rows = DistributedRows::new(world, rhs.len(), R::LANES);

    // All ranks must enter the same collectives, including ranks without a GPU operator.
    #[cfg(feature = "gpu")]
    let (device, rows) = {
        let gpu = one_body
            .as_ref()
            .and_then(|one_body| one_body.device.as_ref());

        // Keep the basis and projection on the device only if every rank can do so.
        if let (true, Some(one_body)) = (unanimous(world, gpu.is_some()), gpu) {
            let space = DeviceKrylov::<R>::new(&one_body.device, rows);
            let projection = DevicePT2Projection::new(&space, &krylov_projection);

            (Some((space, projection, one_body)), None)
        } else {
            (None, rows)
        }
    };

    // Mixed runs share the host basis and can still offload individual one-body products.
    let host = HostKrylov::new(rows);

    // Evaluate NOCI-PT2 energies, scores and diagnostics for each imaginary shift.
    for &imag_shift in &shifts {
        let prec = m_diag.as_ref().map(|m_diag| {
            build_preconditioner(
                m_diag,
                s_diag.as_ref(),
                variance.as_ref(),
                &krylov_projection,
                opts.preconditioner,
                imag_shift,
            )
        });

        // Saved solutions are rechecked against the current right-hand side. New solves keep
        // the usual continuation from the previous iteration or geometry.
        let (x0, start) = match iteration.take::<R>(slot, world) {
            Some((x, progress)) => (Some(x), progress),
            None => (
                previous.continue_to(candidate_basis, slot, imag_shift, &rhs),
                (0, 0),
            ),
        };
        let g = &opts.gmres;
        let print = if report {
            GMRESPrint::Hylleraas
        } else {
            GMRESPrint::Silent
        };

        // Solve the amplitude equation on the GPUs when every rank holds its operator there.
        #[cfg(feature = "gpu")]
        let solved = device.as_ref().map(|(space, projection, one_body)| {
            // The right-hand side, the initial guess and the preconditioner on the GPU.
            let b = space.upload(&rhs.to_vec());
            let x0 = x0.as_ref().map(|x0| space.upload(&x0.to_vec()));
            let prec = prec
                .as_ref()
                .map(|prec| DevicePreconditioner::new(space, prec));

            // `M^\Omega(\epsilon) x` on this rank's GPU, summed over the ranks when there are
            // several.
            let scratch = one_body_scratch
                .as_mut()
                .and_then(|scratch| scratch.device.as_mut())
                .expect("GPU one-body buffers are allocated with the operator");

            let apply = |x: &CudaSlice<R::Device>| {
                if world.size() > 1 {
                    apply_factorised_shifted_omega_m_mpi_device(
                        space,
                        projection,
                        one_body,
                        operator_data.device,
                        scratch,
                        x,
                        world,
                        imag_shift,
                    )
                } else {
                    apply_factorised_shifted_omega_m_device(
                        space,
                        projection,
                        one_body,
                        operator_data.device,
                        scratch,
                        x,
                        imag_shift,
                    )
                }
            };

            // GMRES on GPU vectors, with the chosen preconditioner or none.
            let result = time_call!(crate::timers::selected::add_gmres, {
                gmres_with_restart(
                    space,
                    apply,
                    |x| match &prec {
                        Some(prec) => prec.apply(space, x),
                        None => space.copy(x),
                    },
                    (&b, x0.as_ref()),
                    g.restart,
                    g.max_iter,
                    g.res_tol,
                    print,
                    start,
                    |cycle, r| deflate(space, cycle, r, world),
                    |n, k, rms, x, stage| {
                        iteration.checkpoint(world, space, (n, k, rms), stage, || space.download(x))
                    },
                )
            });

            // The amplitudes return to the host for the energies and scores.
            GMRESResult {
                x: Array1::from(space.download(&result.x)),
                residual_rms: result.residual_rms,
                iterations: result.iterations,
                converged: result.converged,
            }
        });
        #[cfg(not(feature = "gpu"))]
        let solved = None;

        // Otherwise GMRES runs on host vectors.
        let a = match solved {
            Some(a) => a,
            None => {
                // `M^\Omega(\epsilon) x`, factorised or explicit, summed over the ranks when there
                // are several.
                let mut apply = |x: &Array1<R>| {
                    if let (Some(one_body), Some(scratch)) =
                        (one_body.as_ref(), one_body_scratch.as_mut())
                    {
                        if world.size() > 1 {
                            apply_factorised_shifted_omega_m_mpi(
                                &op,
                                &krylov_projection,
                                one_body,
                                scratch,
                                x,
                                (&host, world),
                                imag_shift,
                            )
                        } else {
                            apply_factorised_shifted_omega_m(
                                &op,
                                &krylov_projection,
                                one_body,
                                scratch,
                                x,
                                imag_shift,
                            )
                        }
                    } else {
                        // The explicit products already reduce all rank-local rows.
                        apply_shifted_omega_m(x, imag_shift, &mut apply_m, &mut apply_q)
                    }
                };

                // GMRES on host vectors, with the chosen preconditioner or none.
                time_call!(crate::timers::selected::add_gmres, {
                    gmres_with_restart(
                        &host,
                        &mut apply,
                        |x| match &prec {
                            Some(prec) => prec.apply(x),
                            None => x.clone(),
                        },
                        (&rhs, x0.as_ref()),
                        g.restart,
                        g.max_iter,
                        g.res_tol,
                        print,
                        start,
                        |cycle, r| deflate(&host, cycle, r, world),
                        |n, k, rms, x, stage| {
                            iteration.checkpoint(world, &host, (n, k, rms), stage, || {
                                x.as_slice().unwrap()
                            })
                        },
                    )
                })
            }
        };

        if iteration.stopped {
            return;
        }

        // Reapply the same shifted operator to the converged amplitudes for
        // `a^\dagger M^\Omega(\epsilon) a` in the energy functional.
        let ma = if let (Some(one_body), Some(scratch)) =
            (one_body.as_ref(), one_body_scratch.as_mut())
        {
            if world.size() > 1 {
                apply_factorised_shifted_omega_m_mpi(
                    &op,
                    &krylov_projection,
                    one_body,
                    scratch,
                    &a.x,
                    (&host, world),
                    imag_shift,
                )
            } else {
                apply_factorised_shifted_omega_m(
                    &op,
                    &krylov_projection,
                    one_body,
                    scratch,
                    &a.x,
                    imag_shift,
                )
            }
        } else {
            apply_shifted_omega_m(&a.x, imag_shift, &mut apply_m, &mut apply_q)
        };

        let ama =
            a.x.iter()
                .zip(ma.iter())
                .fold(R::from_real(0.0), |acc, (&aa, &maa)| acc + aa.conj() * maa);

        let av =
            a.x.iter()
                .zip(v_omega_krylov.iter())
                .fold(R::from_real(0.0), |acc, (&aa, &v)| acc + aa.conj() * v);

        let va = v_omega_krylov
            .iter()
            .zip(a.x.iter())
            .fold(R::from_real(0.0), |acc, (&v, &aa)| acc + v.conj() * aa);
        let ept2 = scalar_real(ama + av + va);

        // `\langle\Psi^{(1)}|\Psi^{(1)}\rangle = a^\dagger Q a` renormalises the correction,
        // `E^{(2)}_{\text{r}} = E^{(2)} / (1 + \langle\Psi^{(1)}|\Psi^{(1)}\rangle)`.
        let qa = if let (Some(one_body), Some(scratch)) =
            (one_body.as_ref(), one_body_scratch.as_mut())
        {
            apply_factorised_omega_s(&op, &krylov_projection, one_body, scratch, &a.x, world)
        } else {
            apply_q(&a.x)
        };
        let aqa =
            a.x.iter()
                .zip(qa.iter())
                .fold(R::from_real(0.0), |acc, (&aa, &qaa)| acc + aa.conj() * qaa);

        let norm = scalar_real(aqa);
        let rpt2 = ept2 / (1.0 + norm);

        let candidate_scores: Vec<f64> =
            a.x.iter()
                .zip(v_omega_krylov.iter())
                .map(|(&a, &v)| (a * v).abs())
                .collect();

        let max_abs_a = a.x.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let max_abs_v = v_omega_krylov.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let max_abs_av = candidate_scores.iter().copied().fold(0.0, f64::max);

        iteration.results.push(SNOCIPT2Result {
            root,
            e_noci,
            s2,
            imag_shift,
            ept2,
            norm,
            rpt2,
            candidate_scores,
            rhs: rhs.mapv(Into::into),
            max_abs_a,
            max_abs_v,
            max_abs_av,
            gmres: GMRESResult {
                x: a.x.mapv(Into::into),
                residual_rms: a.residual_rms,
                iterations: a.iterations,
                converged: a.converged,
            },
        });
    }
}

/// Perform selected NOCI and solve
/// `M^\Omega(\epsilon) a(\epsilon) = -V^\Omega`.
/// Determinants, matrix elements, Fock data and Wick intermediates use chemistry scalar `T`.
/// The shifted linear system and Krylov vectors use scalar `R`.
/// # Arguments:
/// - `post`: Data shared by post-SCF methods.
/// - `current_space`: Current selected nonorthogonal determinant space.
/// - `input`: User-defined input options.
/// - `wicks`: Mutable Wick's intermediates as we need to update Fock intermediates.
/// - `previous`: Converged NOCI-PT2 amplitudes of the previous geometry, the GMRES initial
///   guesses.
/// - `world`: MPI communicator used to distribute NOCI-PT2 matrix-vector products.
/// # Returns:
/// - `SNOCIState`: Final SNOCI state from the last completed iteration.
pub fn snoci_step<T, R>(
    post: &PostSCFData<'_, T>,
    current_space: &NOCISpace<T>,
    input: &Input,
    mut wicks: Option<&mut WicksShared<T>>,
    previous: &PT2Guess,
    world: &impl Communicator,
) -> SNOCIState<T>
where
    T: NOCIScalar + Into<Complex64>,
    R: NOCIScalar + From<T> + Into<Complex64>,
{
    time_call!(crate::timers::selected::add_snoci_step, {
        let opts = input.snoci.as_ref().unwrap();
        let report = world.rank() == 0;

        let initial_indices = (0..current_space.len()).map(NOCIIndex).collect::<Vec<_>>();
        let mut space = current_space.subset(&initial_indices);
        let mut selected_space = (0..space.len()).map(NOCIIndex).collect::<Vec<_>>();

        let mut final_state: Option<SNOCIState<T>> = None;

        // The candidate pool and the state-independent selected-space blocks are built once and
        // extended as determinants are promoted.
        if report {
            if input.write.read_restart.is_none() {
                print_snoci_iteration_start(0);
            }
            println!("\n  Building candidate pool...");
        }
        let mut pool = CandidatePool::new(&mut space, &selected_space, input);
        let mut history = Restart::read(input, &mut space, &mut selected_space, &mut pool)
            .unwrap_or_else(|err| panic!("Could not read SNOCI restart: {err}"));
        let start = history.sizes.len() - 1;
        if report {
            if let Some(path) = &input.write.read_restart {
                if history.roots.is_some() {
                    println!("Resuming SNOCI iteration {start} from {path}");
                }
                print_snoci_iteration_start(start);
            }
            print_snoci_space_sizes(selected_space.len(), pool.candidates.len());
            println!("  Building selected-space matrices...");
        }

        #[cfg(feature = "gpu")]
        let device_mocache = wicks.as_ref().and_then(|ws| ws.device()).and_then(|_| {
            DeviceOrthogonal::build_mo_cache_device(post.mocache)
                .inspect_err(|e| {
                    println!("  GPU unavailable for the MO integrals ({e}), using the host.")
                })
                .ok()
        });
        let mut blocks = {
            let wview = wicks.as_ref().map(|ws| ws.view());
            let data =
                NOCIData::new(post.ao, &space, input, post.tol, wview).withmocache(post.mocache);
            #[cfg(feature = "gpu")]
            let data = data.withdevice(
                wicks.as_ref().and_then(|ws| ws.device()),
                device_mocache.as_ref(),
            );

            SNOCIBlocks::new(&data, &selected_space)
        };

        // States corrected at the previous geometry, followed through this one when enabled. A
        // holomorphic recipe continues its real partner, which it replaces in the NOCI basis.
        let mut followed = if opts.follow {
            previous.followed.clone()
        } else {
            FollowedStates::default()
        };
        let partners: HashMap<&str, &str> = match &input.states {
            StateType::Mom(recipes) => recipes
                .iter()
                .filter(|recipe| recipe.holomorphic)
                .filter_map(|recipe| Some((recipe.label.as_str(), recipe.partner.as_deref()?)))
                .collect(),
            StateType::Metadynamics(_) => HashMap::new(),
        };

        for it in start..opts.max_iter {
            if report {
                println!("  Solving NOCI generalised eigenvalue problem...");
            }
            let (mut evals, mut evecs) = snoci_evp(
                &blocks,
                opts,
                final_state.as_ref(),
                &history,
                post.tol,
                world,
            );

            // Check both requested and restored roots after the overlap projection.
            let mut required = opts.roots.iter().chain(history.roots.iter().flatten());
            if let Some(&root) = required.find(|&&root| root >= evals.len()) {
                eprintln!(
                    "Requested NOCI state {} but the current space has only {} states",
                    root,
                    evals.len()
                );
                std::process::exit(1);
            }

            // Use the same candidate partition for every root, on the host or the GPU.
            let rows = DistributedRows::new(world, pool.candidates.len(), T::LANES);

            // Correct the listed roots, or give each state corrected before the remaining
            // eigenvector of largest overlap `|c^{\text{prev}\dagger} S c_j|`.
            let restored = history.roots.is_some();
            let mut roots = history.roots.take().unwrap_or_else(|| opts.roots.clone());
            let mut similarity = Vec::new();
            let keys = if opts.follow {
                // Identify every determinant by its parent, or the parent's partner, and its
                // replacements, so the overlap does not depend on the order of the NOCI basis.
                let keys: HashMap<(String, [Bits; 4]), usize> = selected_space
                    .iter()
                    .enumerate()
                    .map(|(pos, &index)| {
                        let label = space.parent_determinant(index).label.as_str();
                        let alpha = &space.alpha(index).data.excitation;
                        let beta = &space.beta(index).data.excitation;
                        let label = partners.get(label).copied().unwrap_or(label).to_string();
                        (
                            (label, [alpha.holes, alpha.parts, beta.holes, beta.parts]),
                            pos,
                        )
                    })
                    .collect();

                if !restored && !followed.coeffs.is_empty() {
                    let s = blocks.s_ii.mapv(Into::<Complex64>::into);
                    let sc = s.dot(&evecs.mapv(Into::<Complex64>::into));
                    roots.clear();
                    for prev in &followed.coeffs {
                        // The earlier state in the current determinants, zero where absent.
                        let mut p = Array1::<Complex64>::zeros(keys.len());
                        for (key, &pos) in &keys {
                            if let Some(&i) = followed.keys.get(key) {
                                p[pos] = prev[i];
                            }
                        }

                        // `|p^\dagger S c_j| / \sqrt{p^\dagger S p}`, at most one for normalised `c_j`.
                        let pdag = p.mapv(|x| x.conj());
                        let norm = pdag.dot(&s.dot(&p)).norm().sqrt();
                        let overlaps = pdag.dot(&sc).mapv(|x| x.norm() / norm);

                        let root = (0..evecs.ncols())
                            .filter(|j| !roots.contains(j))
                            .max_by(|&a, &b| overlaps[a].total_cmp(&overlaps[b]))
                            .unwrap();
                        roots.push(root);
                        similarity.push(overlaps[root]);
                    }
                }

                Some(keys)
            } else {
                None
            };

            // Separate eigensolves may choose different phases. Each rank needs
            // the same eigenpair to contract its rows of (H - E S) c and F c.
            if rows.is_some() {
                broadcast(world, &mut roots);
                for &root in &roots {
                    let mut state = (evals[root], evecs.column(root).to_owned());
                    broadcast(world, &mut state);
                    evals[root] = state.0;
                    evecs.column_mut(root).assign(&state.1);
                }
            }

            if let Some(keys) = keys {
                followed = FollowedStates {
                    keys,
                    coeffs: roots
                        .iter()
                        .map(|&root| evecs.column(root).mapv(Into::into))
                        .collect(),
                };
            }

            // The first listed state drives candidate selection and convergence.
            let ecurrent = evals[roots[0]];
            let coeffs = evecs.column(roots[0]).to_owned();

            let hcurrent = blocks.h_ii.clone();
            let scurrent = blocks.s_ii.clone();

            if pool.candidates.is_empty() {
                return empty_state(ecurrent, coeffs, hcurrent, scurrent);
            }

            if report {
                for (slot, (root, overlap)) in roots.iter().zip(&similarity).enumerate() {
                    println!(
                        "  Followed state {}:   NOCI state {}, overlap {:.6}",
                        slot, root, overlap
                    );
                }
            }

            // PT2's numerical plan uses dense candidate-local indices. This temporary
            // NOCISpace subset shares parent frames with the selection topology and does not
            // depend on the corrected state.
            let local = rows
                .as_ref()
                .map_or(0..pool.candidates.len(), |r| r.local.clone());
            #[cfg(feature = "gpu")]
            let device = device_mocache.as_ref().and_then(|_| {
                Device::new()
                    .and_then(|device| {
                        let selected =
                            DeviceNOCISpace::new(&device.stream, &space, &selected_space)?;
                        let candidates = DeviceNOCISpace::with_rows(
                            &device.stream,
                            &space,
                            &pool.candidates,
                            local.clone(),
                        )?;
                        Ok((selected, candidates))
                    })
                    .inspect_err(|e| {
                        println!("  GPU unavailable for the coupling rows ({e}), using the host.")
                    })
                    .ok()
            });
            let mut spaces = SNOCISpaces {
                space: &space,
                selected: &selected_space,
                candidates: &pool.candidates[local],
                rows,
                basis: space.subset(&pool.candidates),
                indices: (0..pool.candidates.len()).map(NOCIIndex).collect(),
                #[cfg(feature = "gpu")]
                device_mocache: device_mocache.as_ref(),
                #[cfg(feature = "gpu")]
                device,
            };

            // Each listed NOCI state receives its own state-specific NOCI-PT2 correction. Only a few
            // determinants move between iterations, so GMRES starts from the previous iteration's
            // amplitudes, or from the previous geometry's on the first iteration.
            let initial = final_state.as_ref().map_or(previous, |state| &state.guess);
            let mut iteration = Iteration {
                input,
                space: &space,
                selected: &selected_space,
                candidates: &pool.candidates,
                roots: &roots,
                evecs: &evecs,
                history: &mut history,
                hash: OnceCell::new(),
                results: Vec::new(),
                cycles: Vec::new(),
                stopped: false,
            };
            for (slot, &root) in roots.iter().enumerate() {
                let state_coeffs = evecs.column(root).to_owned();
                solve_pt2_state::<T, R, _>(
                    post,
                    &mut iteration,
                    &mut spaces,
                    &blocks,
                    (slot, evals[root], &state_coeffs),
                    wicks.as_deref_mut(),
                    (world, initial),
                );
                if iteration.stopped {
                    return empty_state(ecurrent, coeffs, hcurrent, scurrent);
                }
            }
            let pt2 = iteration.results;
            let guess = PT2Guess::new(&spaces.basis, &pt2, &roots, followed.clone());

            drop(spaces);
            let remaining = opts.max_dim.saturating_sub(selected_space.len());

            // Every rank stops once the selected space is full; rank zero reports the final result.
            if remaining == 0 {
                let state = SNOCIState {
                    ecurrent,
                    coeffs,
                    hcurrent,
                    scurrent,
                    selected: Vec::new(),
                    pt2,
                    guess,
                };
                if report {
                    print_snoci_iteration_result(
                        it,
                        selected_space.len(),
                        scalar_real(post.space.parents[0].e),
                        &state,
                    );
                    println!(
                        "SNOCI stopped at iteration {}: selected space reached max_dim ({}).",
                        it, opts.max_dim
                    );
                }
                return state;
            }

            // Use the final imaginary shift of the first listed state as the main result for selection.
            let main_pt2 = pt2
                .iter()
                .rfind(|r| r.root == roots[0])
                .expect("At least one NOCI-PT2 shift must be evaluated.");

            // Add `\max(\text{max\_add}, \lceil \text{growth}\, N_{\text{sel}} \rceil)` determinants,
            // so `growth = 1` doubles the selected space every iteration.
            let grown = (opts.growth * selected_space.len() as f64).ceil() as usize;
            let selected = select_candidates(
                &pool.candidates,
                &main_pt2.candidate_scores,
                opts.sigma,
                opts.max_add.max(grown).min(remaining),
            );
            let state = SNOCIState {
                ecurrent,
                coeffs,
                hcurrent,
                scurrent,
                selected,
                pt2,
                guess,
            };

            if report {
                print_snoci_iteration_result(
                    it,
                    selected_space.len(),
                    scalar_real(post.space.parents[0].e),
                    &state,
                );
            }

            if state.selected.is_empty() {
                if report {
                    println!(
                        "SNOCI stopped at iteration {}: no candidates satisfied the selection threshold ({}).",
                        it, opts.sigma
                    );
                }
                return state;
            }

            let main_pt2 = state
                .pt2
                .iter()
                .rfind(|r| r.root == roots[0])
                .expect("At least one NOCI-PT2 shift must be evaluated.");

            if main_pt2.ept2.abs() < opts.tol {
                if report {
                    println!(
                        "SNOCI stopped at iteration {}: |EPT2|: {:.12} fell below tolerance {:.12}.",
                        it,
                        main_pt2.ept2.abs(),
                        opts.tol
                    );
                }
                return state;
            }

            // Promote the selected candidates, regenerate the pool and extend the blocks.
            let report_next = report && it + 1 < opts.max_iter;
            if report_next {
                print_snoci_iteration_start(it + 1);
                println!("\n  Updating candidate pool...");
            }
            selected_space.extend(state.selected.iter().copied());
            history.sizes.push(selected_space.len());
            pool.update(&mut space, &state.selected, input);

            if report_next {
                print_snoci_space_sizes(selected_space.len(), pool.candidates.len());
                println!("  Extending selected-space matrices...");
            }
            let wview = wicks.as_ref().map(|ws| ws.view());
            let data =
                NOCIData::new(post.ao, &space, input, post.tol, wview).withmocache(post.mocache);
            #[cfg(feature = "gpu")]
            let data = data.withdevice(
                wicks.as_ref().and_then(|ws| ws.device()),
                device_mocache.as_ref(),
            );
            blocks.extend(&data, &selected_space, &state.selected);

            final_state = Some(state);
        }

        if report {
            println!(
                "SNOCI stopped: Maximum iteration was reached ({}).",
                opts.max_iter
            );
        }

        final_state.unwrap_or_else(|| {
            let (evals, evecs) = snoci_evp(&blocks, opts, None, &history, post.tol, world);
            let coeffs = evecs.column(opts.roots[0]).to_owned();
            empty_state(evals[opts.roots[0]], coeffs, blocks.h_ii, blocks.s_ii)
        })
    })
}
