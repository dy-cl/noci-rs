mod common;

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use noci_rs::basis::generate_reference_noci_basis;
use noci_rs::determinant::NOCISpace;
use noci_rs::elements::{build_mo_cache, build_wicks_shared};
use noci_rs::noci::selected::{PT2Guess, SNOCIState, snoci_step};
use noci_rs::{HSCFState, PostSCFData};
use num_complex::Complex64;
use serde::Deserialize;
use serde::de::IgnoredAny;
use serial_test::serial;

// Parent/sibling imports.
use self::common::{assert_close, calculate_noci_energy, load_test, mpi_universe};

/// Expected exact energies for a NOCI-PT2 fixture.
#[derive(Deserialize)]
struct ExpectedPT2 {
    /// Expected SCF state energies.
    scf_energies: Vec<f64>,
    /// Expected reference-space NOCI energy.
    reference_noci_energy: f64,
    /// Expected total NOCI-PT2 energy.
    noci_pt2_energy: f64,
}

/// Expected exact energies for a NOCI-PT2 fixture correcting several NOCI states.
#[derive(Deserialize)]
struct ExpectedPT2States {
    /// Expected SCF state energies.
    scf_energies: Vec<f64>,
    /// Expected reference NOCI energy of each corrected state.
    noci_energies: Vec<f64>,
    /// Expected total NOCI-PT2 energy of each corrected state.
    noci_pt2_energies: Vec<f64>,
    /// Expected `<S^2>` of each corrected NOCI state.
    spin_squares: Vec<f64>,
}

/// Run SCF, reference NOCI and NOCI-PT2 and compare energies with known good energies.
/// # Arguments:
/// - `fixture`: Name of the test fixture to load.
/// # Returns
/// - `(Vec<f64>, f64, f64)`: Sorted SCF state energies, the reference NOCI energy and the
///   total NOCI-PT2 energy.
fn run_pt2_fixture(fixture: &str) -> (Vec<f64>, f64, f64) {
    let (mut input, ao, _expected): (_, _, ExpectedPT2) = load_test(fixture);

    let basis = generate_reference_noci_basis(&ao, &mut input, None, None);
    let states = basis.states;

    let mut scf_energies: Vec<f64> = states.iter().map(|s| s.e).collect();
    scf_energies.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let noci_reference_basis: Vec<_> = states.iter().filter(|s| s.noci_basis).cloned().collect();
    let reference_space = NOCISpace::from_scf(&noci_reference_basis);

    let mocache = build_mo_cache(&ao, reference_space.parents(), input.scf.d_tol);

    let (e_ref, _c0, _dt_hs_ref) =
        calculate_noci_energy(&ao, &input, &reference_space, 1e-12, &mocache, None);

    let post = PostSCFData {
        ao: &ao,
        space: &reference_space,
        mocache: &mocache,
        tol: 1e-12,
    };

    let (_mpi_lock, universe) = mpi_universe();
    let world = universe.world();

    let snoci = input.snoci.as_ref().unwrap();
    let result = if snoci.imag_shifts.iter().any(|&x| x != 0.0) {
        snoci_step::<f64, Complex64>(
            &post,
            &reference_space,
            &input,
            None,
            &PT2Guess::default(),
            &world,
        )
    } else {
        snoci_step::<f64, f64>(
            &post,
            &reference_space,
            &input,
            None,
            &PT2Guess::default(),
            &world,
        )
    };

    let pt2 = result
        .pt2
        .last()
        .expect("NOCI-PT2 did not produce a PT2 result");

    assert!(
        pt2.gmres.converged,
        "NOCI-PT2 GMRES failed to converge: residual {}",
        pt2.gmres.residual_rms,
    );

    let e_pt2 = result.ecurrent + pt2.ept2;

    (scf_energies, e_ref, e_pt2)
}

/// Run SCF, reference NOCI and NOCI-PT2 with Wick's intermediates.
/// # Arguments:
/// - `fixture`: Name of the test fixture to load.
/// # Returns
/// - `(Vec<f64>, f64, SNOCIState<f64>)`: Sorted SCF state energies, the reference NOCI energy and
///   the SNOCI state holding the NOCI-PT2 result of every corrected state.
fn solve_pt2_fixture_wicks(fixture: &str) -> (Vec<f64>, f64, SNOCIState<f64>) {
    // Callers compare against their own expected-value layout, so skip it here.
    let (mut input, ao, _expected): (_, _, IgnoredAny) = load_test(fixture);

    let basis = generate_reference_noci_basis(&ao, &mut input, None, None);
    let states = basis.states;

    let mut scf_energies: Vec<f64> = states.iter().map(|s| s.e).collect();
    scf_energies.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let noci_reference_basis: Vec<_> = states.iter().filter(|s| s.noci_basis).cloned().collect();
    let reference_space = NOCISpace::from_scf(&noci_reference_basis);

    let mocache = build_mo_cache(&ao, reference_space.parents(), input.scf.d_tol);

    let (_mpi_lock, universe) = mpi_universe();
    let world = universe.world();

    let mut wicks =
        build_wicks_shared::<f64>(&world, &ao, reference_space.parents(), 1e-12, &input);
    let (e_ref, _c0, _dt_hs_ref) = {
        let wicks_view = &wicks;
        calculate_noci_energy(
            &ao,
            &input,
            &reference_space,
            1e-12,
            &mocache,
            Some(wicks_view),
        )
    };

    let post = PostSCFData {
        ao: &ao,
        space: &reference_space,
        mocache: &mocache,
        tol: 1e-12,
    };

    let snoci = input.snoci.as_ref().unwrap();
    let result = if snoci.imag_shifts.iter().any(|&x| x != 0.0) {
        snoci_step::<f64, Complex64>(
            &post,
            &reference_space,
            &input,
            Some(&mut wicks),
            &PT2Guess::default(),
            &world,
        )
    } else {
        snoci_step::<f64, f64>(
            &post,
            &reference_space,
            &input,
            Some(&mut wicks),
            &PT2Guess::default(),
            &world,
        )
    };

    (scf_energies, e_ref, result)
}

/// Run SCF, reference NOCI and NOCI-PT2 with Wick's intermediates and compare energies with known good energies.
/// # Arguments:
/// - `fixture`: Name of the test fixture to load.
/// # Returns
/// - `(Vec<f64>, f64, f64)`: Sorted SCF state energies, the reference NOCI energy and the
///   total NOCI-PT2 energy.
fn run_pt2_fixture_wicks(fixture: &str) -> (Vec<f64>, f64, f64) {
    let (scf_energies, e_ref, result) = solve_pt2_fixture_wicks(fixture);

    let pt2 = result
        .pt2
        .last()
        .expect("NOCI-PT2 did not produce a PT2 result");

    assert!(
        pt2.gmres.converged,
        "NOCI-PT2 GMRES failed to converge: residual {}",
        pt2.gmres.residual_rms,
    );

    let e_pt2 = result.ecurrent + pt2.ept2;

    (scf_energies, e_ref, e_pt2)
}

/// Run NOCI-PT2 with real SCF references promoted to complex arithmetic and complex Wick's
/// intermediates. This exercises the complex scalar and SIMD factor-table paths while retaining a
/// real-valued reference result for direct comparison.
/// # Arguments:
/// - `fixture`: Name of the real-valued Wick's fixture to load.
/// - `phase`: Rephase each parent and include triples to exercise the spin-factor rows.
/// # Returns
/// - `(Vec<f64>, f64, f64)`: Sorted SCF state energies, the complex reference NOCI energy and the
///   total complex NOCI-PT2 energy.
fn run_complex_pt2_fixture_wicks(
    fixture: &str,
    phase: Option<f64>,
) -> (Vec<f64>, f64, f64) {
    let (mut input, ao, _expected): (_, _, ExpectedPT2) = load_test(fixture);

    let basis = generate_reference_noci_basis(&ao, &mut input, None, None);
    let mut scf_energies: Vec<f64> = basis.states.iter().map(|s| s.e).collect();
    scf_energies.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let mut states: Vec<HSCFState> = basis.states.iter().map(HSCFState::from_real).collect();
    if let Some(angle) = phase {
        // A common orbital phase changes the phase of a determinant but leaves its energy
        // invariant. Triples force the factor-row path for reversed parent pairs.
        input.excit.orders = vec![1, 2, 3];
        for (i, state) in states.iter_mut().enumerate() {
            let z = Complex64::from_polar(1.0, angle * i as f64);
            Arc::make_mut(&mut state.ca).mapv_inplace(|c| c * z);
            Arc::make_mut(&mut state.cb).mapv_inplace(|c| c * z);
        }
    }

    let noci_reference_basis: Vec<_> = states.iter().filter(|s| s.noci_basis).cloned().collect();
    let reference_space = NOCISpace::from_scf(&noci_reference_basis);

    let mocache = build_mo_cache(&ao, reference_space.parents(), input.scf.d_tol);
    let (_mpi_lock, universe) = mpi_universe();
    let world = universe.world();
    let mut wicks =
        build_wicks_shared::<Complex64>(&world, &ao, reference_space.parents(), 1e-12, &input);
    let (e_ref, _c0, _dt_hs_ref) =
        calculate_noci_energy(&ao, &input, &reference_space, 1e-12, &mocache, Some(&wicks));

    let post = PostSCFData {
        ao: &ao,
        space: &reference_space,
        mocache: &mocache,
        tol: 1e-12,
    };
    let result = snoci_step::<Complex64, Complex64>(
        &post,
        &reference_space,
        &input,
        Some(&mut wicks),
        &PT2Guess::default(),
        &world,
    );
    let pt2 = result
        .pt2
        .last()
        .expect("complex NOCI-PT2 did not produce a PT2 result");

    assert!(
        pt2.gmres.converged,
        "complex NOCI-PT2 GMRES failed to converge: residual {}",
        pt2.gmres.residual_rms,
    );

    let e_pt2 = result.ecurrent + pt2.ept2;

    (scf_energies, e_ref, e_pt2)
}

/// Test that the H2 STO-3G 1.5 Angstrom fixture reproduces the expected SCF state energies,
/// reference NOCI energy and total NOCI-PT2 energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[test]
#[serial]
fn pt2_h2_sto_3g_1_5_ang_energies() {
    let (_input, _ao, expected): (_, _, ExpectedPT2) = load_test("PT2_H2_STO-3G_1_5");
    let (got_scf, got_ref, got_pt2) = run_pt2_fixture("PT2_H2_STO-3G_1_5");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H2 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H2 reference NOCI energy",
    );
    assert_close(
        got_pt2,
        expected.noci_pt2_energy,
        1e-8,
        "H2 NOCI-PT2 energy",
    );
}

/// Test that the H2 STO-3G 1.5 Angstrom fixture reproduces the expected SCF state energies,
/// reference NOCI energy and total NOCI-PT2 energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h2_sto_3g_1_5_ang_energies_wicks() {
    let (_input, _ao, expected): (_, _, ExpectedPT2) = load_test("PT2_H2_STO-3G_1_5_WICKS");
    let (got_scf, got_ref, got_pt2) = run_pt2_fixture_wicks("PT2_H2_STO-3G_1_5_WICKS");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H2 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H2 reference NOCI energy",
    );
    assert_close(
        got_pt2,
        expected.noci_pt2_energy,
        1e-8,
        "H2 NOCI-PT2 energy",
    );
}

/// Run `pt2_h2_sto_3g_1_5_ang_energies_wicks` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h2_sto_3g_1_5_ang_energies_wicks_device() {
    pt2_h2_sto_3g_1_5_ang_energies_wicks();
}

/// Test that the H2 STO-3G 1.5 Angstrom fixture agrees with and without Wick's intermediates.
/// # Panics
/// - If the number of SCF states differs between implementations.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs between implementations
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h2_sto_3g_1_5_ang_energies_agree() {
    let (got_scf, got_ref, got_pt2) = run_pt2_fixture("PT2_H2_STO-3G_1_5");
    let (got_scf_wicks, got_ref_wicks, got_pt2_wicks) =
        run_pt2_fixture_wicks("PT2_H2_STO-3G_1_5_WICKS");

    assert_eq!(got_scf.len(), got_scf_wicks.len());
    for (i, (&x, &y)) in got_scf.iter().zip(got_scf_wicks.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H2 SCF state {i} Wicks agreement"));
    }

    assert_close(
        got_ref,
        got_ref_wicks,
        1e-8,
        "H2 reference NOCI Wicks agreement",
    );
    assert_close(got_pt2, got_pt2_wicks, 1e-8, "H2 NOCI-PT2 Wicks agreement");
}

/// Run `pt2_h2_sto_3g_1_5_ang_energies_agree` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h2_sto_3g_1_5_ang_energies_agree_device() {
    pt2_h2_sto_3g_1_5_ang_energies_agree();
}

/// Test that the H2 3-21G 1.5 Angstrom fixture reproduces the expected SCF state energies,
/// reference NOCI energy and total NOCI-PT2 energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[test]
#[serial]
fn pt2_h2_3_21g_1_5_ang_energies() {
    let (_input, _ao, expected): (_, _, ExpectedPT2) = load_test("PT2_H2_3-21G_1_5");
    let (got_scf, got_ref, got_pt2) = run_pt2_fixture("PT2_H2_3-21G_1_5");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H2 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H2 reference NOCI energy",
    );
    assert_close(
        got_pt2,
        expected.noci_pt2_energy,
        1e-8,
        "H2 NOCI-PT2 energy",
    );
}

/// Test that the H2 3-21G 1.5 Angstrom fixture reproduces the expected SCF state energies,
/// reference NOCI energy and total NOCI-PT2 energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h2_3_21g_1_5_ang_energies_wicks() {
    let (_input, _ao, expected): (_, _, ExpectedPT2) = load_test("PT2_H2_3-21G_1_5_WICKS");
    let (got_scf, got_ref, got_pt2) = run_pt2_fixture_wicks("PT2_H2_3-21G_1_5_WICKS");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H2 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H2 reference NOCI energy",
    );
    assert_close(
        got_pt2,
        expected.noci_pt2_energy,
        1e-8,
        "H2 NOCI-PT2 energy",
    );
}

/// Run `pt2_h2_3_21g_1_5_ang_energies_wicks` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h2_3_21g_1_5_ang_energies_wicks_device() {
    pt2_h2_3_21g_1_5_ang_energies_wicks();
}

/// Test that the H2 3-21G 1.5 Angstrom disk-backed full M fixture reproduces the
/// expected SCF state energies, reference NOCI energy and total NOCI-PT2 energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h2_3_21g_1_5_ang_energies_wicks_full_m_disk() {
    let (_input, _ao, expected): (_, _, ExpectedPT2) =
        load_test("PT2_H2_3-21G_1_5_WICKS_FULL_M_DISK");
    let (got_scf, got_ref, got_pt2) = run_pt2_fixture_wicks("PT2_H2_3-21G_1_5_WICKS_FULL_M_DISK");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H2 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H2 reference NOCI energy",
    );
    assert_close(
        got_pt2,
        expected.noci_pt2_energy,
        1e-8,
        "H2 NOCI-PT2 energy",
    );
}

/// Run `pt2_h2_3_21g_1_5_ang_energies_wicks_full_m_disk` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h2_3_21g_1_5_ang_energies_wicks_full_m_disk_device() {
    pt2_h2_3_21g_1_5_ang_energies_wicks_full_m_disk();
}

/// Test that the H2 3-21G 1.5 Angstrom transient factor tables fixture reproduces the
/// expected SCF state energies, reference NOCI energy and total NOCI-PT2 energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h2_3_21g_1_5_ang_energies_wicks_factor_tables_none() {
    let (_input, _ao, expected): (_, _, ExpectedPT2) =
        load_test("PT2_H2_3-21G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");
    let (got_scf, got_ref, got_pt2) =
        run_pt2_fixture_wicks("PT2_H2_3-21G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H2 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H2 reference NOCI energy",
    );
    assert_close(
        got_pt2,
        expected.noci_pt2_energy,
        1e-8,
        "H2 NOCI-PT2 energy",
    );
}

/// Run `pt2_h2_3_21g_1_5_ang_energies_wicks_factor_tables_none` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h2_3_21g_1_5_ang_energies_wicks_factor_tables_none_device() {
    pt2_h2_3_21g_1_5_ang_energies_wicks_factor_tables_none();
}

/// Test that correcting the two lowest NOCI states of the H2 3-21G 1.5 Angstrom fixture reproduces
/// each state's reference NOCI energy, total NOCI-PT2 energy and `<S^2>`. The two states are the
/// singlet and the `M_S = 0` triplet of the UHF pair, so `<S^2>` is 0 and 2.
/// # Panics
/// - If the number of SCF states or corrected states differs from the stored reference.
/// - If an SCF, reference NOCI or total NOCI-PT2 energy, or `<S^2>`, differs from the known good
///   value outside tolerance.
/// - If a NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h2_3_21g_1_5_ang_energies_wicks_roots() {
    let (_input, _ao, expected): (_, _, ExpectedPT2States) =
        load_test("PT2_H2_3-21G_1_5_WICKS_ROOTS");
    let (got_scf, _got_ref, result) = solve_pt2_fixture_wicks("PT2_H2_3-21G_1_5_WICKS_ROOTS");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H2 SCF state {i}"));
    }

    // One unshifted NOCI-PT2 result per corrected state, in the listed order.
    assert_eq!(result.pt2.len(), expected.noci_pt2_energies.len());
    for (i, pt2) in result.pt2.iter().enumerate() {
        assert!(
            pt2.gmres.converged,
            "NOCI-PT2 GMRES failed to converge for state {i}: residual {}",
            pt2.gmres.residual_rms,
        );
        assert_eq!(pt2.root, i);
        assert_close(
            pt2.e_noci,
            expected.noci_energies[i],
            1e-8,
            &format!("H2 reference NOCI energy of state {i}"),
        );
        assert_close(
            pt2.e_noci + pt2.ept2,
            expected.noci_pt2_energies[i],
            1e-8,
            &format!("H2 NOCI-PT2 energy of state {i}"),
        );
        assert_close(
            pt2.s2,
            expected.spin_squares[i],
            1e-8,
            &format!("H2 <S^2> of state {i}"),
        );
    }
}

/// Run `pt2_h2_3_21g_1_5_ang_energies_wicks_roots` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h2_3_21g_1_5_ang_energies_wicks_roots_device() {
    pt2_h2_3_21g_1_5_ang_energies_wicks_roots();
}

/// Test that the H6 STO-3G 1.5 Angstrom transient factor tables fixture reproduces the expected
/// SCF state energies, reference NOCI energy and total NOCI-PT2 energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h6_sto_3g_1_5_ang_energies_wicks_factor_tables_none() {
    let (_input, _ao, expected): (_, _, ExpectedPT2) =
        load_test("PT2_H6_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");
    let (got_scf, got_ref, got_pt2) =
        run_pt2_fixture_wicks("PT2_H6_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H6 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H6 reference NOCI energy",
    );
    assert_close(
        got_pt2,
        expected.noci_pt2_energy,
        1e-8,
        "H6 NOCI-PT2 energy",
    );
}

/// Run `pt2_h6_sto_3g_1_5_ang_energies_wicks_factor_tables_none` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h6_sto_3g_1_5_ang_energies_wicks_factor_tables_none_device() {
    pt2_h6_sto_3g_1_5_ang_energies_wicks_factor_tables_none();
}

/// Test complex factorised NOCI-PT2 for the physical H6 STO-3G fixture. Real SCF references are
/// promoted exactly, so complex scalar, AVX2 and AVX-512 runs must reproduce the real test result.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs from the known good value
///   outside tolerance.
/// - If the complex NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h6_sto_3g_1_5_ang_energies_complex_wicks_factor_tables_none() {
    let (_input, _ao, expected): (_, _, ExpectedPT2) =
        load_test("PT2_H6_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");
    let (got_scf, got_ref, got_pt2) = run_complex_pt2_fixture_wicks(
        "PT2_H6_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE",
        None,
    );

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H6 complex-path SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H6 complex-path reference NOCI energy",
    );
    assert_close(
        got_pt2,
        expected.noci_pt2_energy,
        1e-8,
        "H6 complex-path NOCI-PT2 energy",
    );
}

/// Run `pt2_h6_sto_3g_1_5_ang_energies_complex_wicks_factor_tables_none` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h6_sto_3g_1_5_ang_energies_complex_wicks_factor_tables_none_device() {
    pt2_h6_sto_3g_1_5_ang_energies_complex_wicks_factor_tables_none();
}

/// Test that real and complex arithmetic agree for the H6 STO-3G 1.5 Angstrom transient factor
/// tables fixture. The complex path promotes converged real SCF references exactly.
/// # Panics
/// - If the number of SCF states differs between implementations.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs between implementations
///   outside tolerance.
/// - If either NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h6_sto_3g_1_5_ang_complex_energies_agree() {
    compare_complex_pt2_energies(false);
}

/// Run `pt2_h6_sto_3g_1_5_ang_complex_energies_agree` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h6_sto_3g_1_5_ang_complex_energies_agree_device() {
    pt2_h6_sto_3g_1_5_ang_complex_energies_agree();
}

/// Test that the H6 NOCI-PT2 energy is invariant to complex phases of the parent orbitals
/// when triples require same-spin factors in both parent orders.
/// # Panics
/// - If either GMRES solve fails or the energies differ outside tolerance.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h6_sto_3g_1_5_ang_complex_orbital_phases_agree() {
    compare_complex_pt2_energies(true);
}

/// Run `pt2_h6_sto_3g_1_5_ang_complex_orbital_phases_agree` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h6_sto_3g_1_5_ang_complex_orbital_phases_agree_device() {
    pt2_h6_sto_3g_1_5_ang_complex_orbital_phases_agree();
}

/// Compare real and complex calculations of the same H6 excitation space.
/// # Arguments:
/// - `phase`: Include triples and rephase the complex orbitals.
/// # Returns
/// - `()`: Checks the SCF, reference NOCI and total NOCI-PT2 energies.
fn compare_complex_pt2_energies(phase: bool) {
    let (got_scf, got_ref, got_pt2) = if phase {
        run_complex_pt2_fixture_wicks(
            "PT2_H6_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE",
            Some(0.0),
        )
    } else {
        run_pt2_fixture_wicks("PT2_H6_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE")
    };
    let (got_scf_complex, got_ref_complex, got_pt2_complex) = run_complex_pt2_fixture_wicks(
        "PT2_H6_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE",
        phase.then_some(0.23),
    );

    assert_eq!(got_scf.len(), got_scf_complex.len());
    for (i, (&x, &y)) in got_scf.iter().zip(got_scf_complex.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H6 SCF state {i} complex agreement"));
    }

    assert_close(
        got_ref,
        got_ref_complex,
        1e-8,
        "H6 reference NOCI complex agreement",
    );
    assert_close(
        got_pt2,
        got_pt2_complex,
        1e-8,
        "H6 NOCI-PT2 complex agreement",
    );
}

/// Test that the C2H4 STO-3G 88 degree transient factor tables fixture reproduces the expected
/// SCF state energies, reference NOCI energy and total NOCI-PT2 energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_c2h4_sto_3g_88_deg_energies_wicks_factor_tables_none() {
    let (_input, _ao, expected): (_, _, ExpectedPT2) =
        load_test("PT2_C2H4_STO-3G_88_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");
    let (got_scf, got_ref, got_pt2) =
        run_pt2_fixture_wicks("PT2_C2H4_STO-3G_88_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("C2H4 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "C2H4 reference NOCI energy",
    );
    assert_close(
        got_pt2,
        expected.noci_pt2_energy,
        1e-8,
        "C2H4 NOCI-PT2 energy",
    );
}

/// Run `pt2_c2h4_sto_3g_88_deg_energies_wicks_factor_tables_none` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_c2h4_sto_3g_88_deg_energies_wicks_factor_tables_none_device() {
    pt2_c2h4_sto_3g_88_deg_energies_wicks_factor_tables_none();
}

/// Test that the H2 3-21G 1.5 Angstrom RAM-backed factor tables fixture reproduces the
/// expected SCF state energies, reference NOCI energy and total NOCI-PT2 energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h2_3_21g_1_5_ang_energies_wicks_factor_tables_ram() {
    let (_input, _ao, expected): (_, _, ExpectedPT2) =
        load_test("PT2_H2_3-21G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_RAM");
    let (got_scf, got_ref, got_pt2) =
        run_pt2_fixture_wicks("PT2_H2_3-21G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_RAM");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H2 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H2 reference NOCI energy",
    );
    assert_close(
        got_pt2,
        expected.noci_pt2_energy,
        1e-8,
        "H2 NOCI-PT2 energy",
    );
}

/// Run `pt2_h2_3_21g_1_5_ang_energies_wicks_factor_tables_ram` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h2_3_21g_1_5_ang_energies_wicks_factor_tables_ram_device() {
    pt2_h2_3_21g_1_5_ang_energies_wicks_factor_tables_ram();
}

/// Test that the H2 3-21G 1.5 Angstrom disk-backed factor tables fixture reproduces the
/// expected SCF state energies, reference NOCI energy and total NOCI-PT2 energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h2_3_21g_1_5_ang_energies_wicks_factor_tables_disk() {
    let (_input, _ao, expected): (_, _, ExpectedPT2) =
        load_test("PT2_H2_3-21G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_DISK");
    let (got_scf, got_ref, got_pt2) =
        run_pt2_fixture_wicks("PT2_H2_3-21G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_DISK");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H2 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H2 reference NOCI energy",
    );
    assert_close(
        got_pt2,
        expected.noci_pt2_energy,
        1e-8,
        "H2 NOCI-PT2 energy",
    );
}

/// Run `pt2_h2_3_21g_1_5_ang_energies_wicks_factor_tables_disk` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h2_3_21g_1_5_ang_energies_wicks_factor_tables_disk_device() {
    pt2_h2_3_21g_1_5_ang_energies_wicks_factor_tables_disk();
}

/// Test that the H2 3-21G 1.5 Angstrom storage backends agree with the full-M RAM
/// Wick's fixture.
/// # Panics
/// - If the number of SCF states differs between storage backends.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs between storage backends
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h2_3_21g_1_5_ang_storage_backends_agree() {
    let (got_scf_ram, got_ref_ram, got_pt2_ram) = run_pt2_fixture_wicks("PT2_H2_3-21G_1_5_WICKS");
    let (got_scf_full_m_disk, got_ref_full_m_disk, got_pt2_full_m_disk) =
        run_pt2_fixture_wicks("PT2_H2_3-21G_1_5_WICKS_FULL_M_DISK");
    let (got_scf_factor_tables_none, got_ref_factor_tables_none, got_pt2_factor_tables_none) =
        run_pt2_fixture_wicks("PT2_H2_3-21G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");
    let (got_scf_factor_tables_ram, got_ref_factor_tables_ram, got_pt2_factor_tables_ram) =
        run_pt2_fixture_wicks("PT2_H2_3-21G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_RAM");
    let (got_scf_factor_tables_disk, got_ref_factor_tables_disk, got_pt2_factor_tables_disk) =
        run_pt2_fixture_wicks("PT2_H2_3-21G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_DISK");

    assert_eq!(got_scf_ram.len(), got_scf_full_m_disk.len());
    for (i, (&x, &y)) in got_scf_ram
        .iter()
        .zip(got_scf_full_m_disk.iter())
        .enumerate()
    {
        assert_close(
            x,
            y,
            1e-8,
            &format!("H2 SCF state {i} disk-backed full M agreement"),
        );
    }
    assert_close(
        got_ref_ram,
        got_ref_full_m_disk,
        1e-8,
        "H2 reference NOCI disk-backed full M agreement",
    );
    assert_close(
        got_pt2_ram,
        got_pt2_full_m_disk,
        1e-8,
        "H2 NOCI-PT2 disk-backed full M agreement",
    );

    assert_eq!(got_scf_ram.len(), got_scf_factor_tables_none.len());
    for (i, (&x, &y)) in got_scf_ram
        .iter()
        .zip(got_scf_factor_tables_none.iter())
        .enumerate()
    {
        assert_close(
            x,
            y,
            1e-8,
            &format!("H2 SCF state {i} transient factor tables agreement"),
        );
    }
    assert_close(
        got_ref_ram,
        got_ref_factor_tables_none,
        1e-8,
        "H2 reference NOCI transient factor tables agreement",
    );
    assert_close(
        got_pt2_ram,
        got_pt2_factor_tables_none,
        1e-8,
        "H2 NOCI-PT2 transient factor tables agreement",
    );

    assert_eq!(got_scf_ram.len(), got_scf_factor_tables_ram.len());
    for (i, (&x, &y)) in got_scf_ram
        .iter()
        .zip(got_scf_factor_tables_ram.iter())
        .enumerate()
    {
        assert_close(
            x,
            y,
            1e-8,
            &format!("H2 SCF state {i} RAM-backed factor tables agreement"),
        );
    }
    assert_close(
        got_ref_ram,
        got_ref_factor_tables_ram,
        1e-8,
        "H2 reference NOCI RAM-backed factor tables agreement",
    );
    assert_close(
        got_pt2_ram,
        got_pt2_factor_tables_ram,
        1e-8,
        "H2 NOCI-PT2 RAM-backed factor tables agreement",
    );

    assert_eq!(got_scf_ram.len(), got_scf_factor_tables_disk.len());
    for (i, (&x, &y)) in got_scf_ram
        .iter()
        .zip(got_scf_factor_tables_disk.iter())
        .enumerate()
    {
        assert_close(
            x,
            y,
            1e-8,
            &format!("H2 SCF state {i} disk-backed factor tables agreement"),
        );
    }
    assert_close(
        got_ref_ram,
        got_ref_factor_tables_disk,
        1e-8,
        "H2 reference NOCI disk-backed factor tables agreement",
    );
    assert_close(
        got_pt2_ram,
        got_pt2_factor_tables_disk,
        1e-8,
        "H2 NOCI-PT2 disk-backed factor tables agreement",
    );
}

/// Run `pt2_h2_3_21g_1_5_ang_storage_backends_agree` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h2_3_21g_1_5_ang_storage_backends_agree_device() {
    pt2_h2_3_21g_1_5_ang_storage_backends_agree();
}

/// Test that the H2 3-21G 1.5 Angstrom fixture agrees with and without Wick's intermediates.
/// # Panics
/// - If the number of SCF states differs between implementations.
/// - If SCF, reference NOCI or total NOCI-PT2 energy differs between implementations
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn pt2_h2_3_21g_1_5_ang_energies_agree() {
    let (got_scf, got_ref, got_pt2) = run_pt2_fixture("PT2_H2_3-21G_1_5");
    let (got_scf_wicks, got_ref_wicks, got_pt2_wicks) =
        run_pt2_fixture_wicks("PT2_H2_3-21G_1_5_WICKS");

    assert_eq!(got_scf.len(), got_scf_wicks.len());
    for (i, (&x, &y)) in got_scf.iter().zip(got_scf_wicks.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H2 SCF state {i} Wicks agreement"));
    }

    assert_close(
        got_ref,
        got_ref_wicks,
        1e-8,
        "H2 reference NOCI Wicks agreement",
    );
    assert_close(got_pt2, got_pt2_wicks, 1e-8, "H2 NOCI-PT2 Wicks agreement");
}

/// Run `pt2_h2_3_21g_1_5_ang_energies_agree` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn pt2_h2_3_21g_1_5_ang_energies_agree_device() {
    pt2_h2_3_21g_1_5_ang_energies_agree();
}
