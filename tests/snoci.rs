mod common;

// External crate imports.
use noci_rs::basis::generate_reference_noci_basis;
use noci_rs::determinant::{Bits, NOCIIndex, NOCISpace};
use noci_rs::elements::{NOCIData, build_mo_cache, build_wicks_shared};
use noci_rs::noci::build_noci_hs;
use noci_rs::noci::selected::{PT2Guess, snoci_step};
use noci_rs::{HSCFState, PostSCFData};
use num_complex::Complex64;
use serde::Deserialize;
use serial_test::serial;

// Parent/sibling imports.
use self::common::{
    assert_close, assert_wicks_naive_agree, build_wicks_hs, calculate_noci_energy, load_test,
    mpi_universe,
};

/// Expected exact energies for a selected NOCI fixture.
#[derive(Deserialize)]
struct ExpectedSNOCI {
    /// Expected SCF state energies.
    scf_energies: Vec<f64>,
    /// Expected reference-space NOCI energy.
    reference_noci_energy: f64,
    /// Expected selected NOCI energy.
    snoci_energy: f64,
}

/// Run SCF, reference NOCI and selected NOCI and compare energies with known good energies.
/// # Arguments:
/// - `fixture`: Name of the test fixture to load.
/// # Returns
/// - `(Vec<f64>, f64, f64)`: Sorted SCF state energies, the reference NOCI energy and the
///   selected NOCI energy.
fn run_snoci_fixture(fixture: &str) -> (Vec<f64>, f64, f64) {
    let (mut input, ao, _expected): (_, _, ExpectedSNOCI) = load_test(fixture);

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

    assert!(
        !result.pt2.is_empty(),
        "SNOCI did not produce a NOCI-PT2 result"
    );
    for pt2 in &result.pt2 {
        assert!(
            pt2.gmres.converged,
            "SNOCI GMRES failed to converge: residual {}",
            pt2.gmres.residual_rms,
        );
    }

    (scf_energies, e_ref, result.ecurrent)
}

/// Run SCF, reference NOCI and selected NOCI with Wick's intermediates and compare energies with known good energies.
/// # Arguments:
/// - `fixture`: Name of the test fixture to load.
/// # Returns
/// - `(Vec<f64>, f64, f64)`: Sorted SCF state energies, the reference NOCI energy and the
///   selected NOCI energy.
fn run_snoci_fixture_wicks(fixture: &str) -> (Vec<f64>, f64, f64) {
    let (mut input, ao, _expected): (_, _, ExpectedSNOCI) = load_test(fixture);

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

    assert!(
        !result.pt2.is_empty(),
        "SNOCI did not produce a NOCI-PT2 result"
    );
    for pt2 in &result.pt2 {
        assert!(
            pt2.gmres.converged,
            "SNOCI GMRES failed to converge: residual {}",
            pt2.gmres.residual_rms,
        );
    }

    (scf_energies, e_ref, result.ecurrent)
}

/// Run selected NOCI with real SCF references promoted to complex arithmetic and complex Wick's
/// intermediates. This exercises the complex scalar and SIMD factor-table paths while retaining a
/// real-valued reference result for direct comparison with the corresponding real fixture.
/// # Arguments:
/// - `fixture`: Name of the real-valued Wick's fixture to load.
/// # Returns:
/// - `(Vec<f64>, f64, f64)`: Sorted SCF state energies, the complex reference NOCI energy and the
///   selected NOCI energy.
fn run_complex_snoci_fixture_wicks(fixture: &str) -> (Vec<f64>, f64, f64) {
    let (mut input, ao, _expected): (_, _, ExpectedSNOCI) = load_test(fixture);

    let basis = generate_reference_noci_basis(&ao, &mut input, None, None);
    let mut scf_energies: Vec<f64> = basis.states.iter().map(|s| s.e).collect();
    scf_energies.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let states: Vec<HSCFState> = basis.states.iter().map(HSCFState::from_real).collect();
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

    assert!(
        !result.pt2.is_empty(),
        "complex SNOCI did not produce a NOCI-PT2 result"
    );
    for pt2 in &result.pt2 {
        assert!(
            pt2.gmres.converged,
            "complex SNOCI GMRES failed to converge: residual {}",
            pt2.gmres.residual_rms,
        );
    }

    (scf_energies, e_ref, result.ecurrent)
}

/// Test that the H2 STO-3G 1.5 Angstrom fixture reproduces the expected SCF state energies,
/// reference NOCI energy and selected NOCI energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or selected NOCI energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[test]
#[serial]
fn snoci_h2_sto_3g_1_5_ang_energies() {
    let (_input, _ao, expected): (_, _, ExpectedSNOCI) = load_test("SNOCI_H2_STO-3G_1_5");
    let (got_scf, got_ref, got_snoci) = run_snoci_fixture("SNOCI_H2_STO-3G_1_5");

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
        got_snoci,
        expected.snoci_energy,
        1e-8,
        "H2 selected NOCI energy",
    );
}

/// Test that the H2 STO-3G 1.5 Angstrom fixture reproduces the expected SCF state energies,
/// reference NOCI energy and selected NOCI energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or selected NOCI energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h2_sto_3g_1_5_ang_energies_wicks() {
    let (_input, _ao, expected): (_, _, ExpectedSNOCI) = load_test("SNOCI_H2_STO-3G_1_5_WICKS");
    let (got_scf, got_ref, got_snoci) = run_snoci_fixture_wicks("SNOCI_H2_STO-3G_1_5_WICKS");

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
        got_snoci,
        expected.snoci_energy,
        1e-8,
        "H2 selected NOCI energy",
    );
}

/// Run `snoci_h2_sto_3g_1_5_ang_energies_wicks` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h2_sto_3g_1_5_ang_energies_wicks_device() {
    snoci_h2_sto_3g_1_5_ang_energies_wicks();
}

/// Test that the H2 STO-3G 1.5 Angstrom fixture agrees with and without Wick's intermediates.
/// # Panics
/// - If the number of SCF states differs between implementations.
/// - If SCF, reference NOCI or selected NOCI energy differs between implementations
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h2_sto_3g_1_5_ang_energies_agree() {
    let (got_scf, got_ref, got_snoci) = run_snoci_fixture("SNOCI_H2_STO-3G_1_5");
    let (got_scf_wicks, got_ref_wicks, got_snoci_wicks) =
        run_snoci_fixture_wicks("SNOCI_H2_STO-3G_1_5_WICKS");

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
    assert_close(
        got_snoci,
        got_snoci_wicks,
        1e-8,
        "H2 selected NOCI Wicks agreement",
    );
}

/// Run `snoci_h2_sto_3g_1_5_ang_energies_agree` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h2_sto_3g_1_5_ang_energies_agree_device() {
    snoci_h2_sto_3g_1_5_ang_energies_agree();
}

/// Test that the H4 STO-3G 1.5 Angstrom fixture reproduces the expected SCF state energies,
/// reference NOCI energy and selected NOCI energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or selected NOCI energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[test]
#[serial]
fn snoci_h4_sto_3g_1_5_ang_energies() {
    let (_input, _ao, expected): (_, _, ExpectedSNOCI) = load_test("SNOCI_H4_STO-3G_1_5");
    let (got_scf, got_ref, got_snoci) = run_snoci_fixture("SNOCI_H4_STO-3G_1_5");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H4 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H4 reference NOCI energy",
    );
    assert_close(
        got_snoci,
        expected.snoci_energy,
        1e-8,
        "H4 selected NOCI energy",
    );
}

/// Test that the H4 STO-3G 1.5 Angstrom fixture reproduces the expected SCF state energies,
/// reference NOCI energy and selected NOCI energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or selected NOCI energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h4_sto_3g_1_5_ang_energies_wicks() {
    let (_input, _ao, expected): (_, _, ExpectedSNOCI) = load_test("SNOCI_H4_STO-3G_1_5_WICKS");
    let (got_scf, got_ref, got_snoci) = run_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H4 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H4 reference NOCI energy",
    );
    assert_close(
        got_snoci,
        expected.snoci_energy,
        1e-8,
        "H4 selected NOCI energy",
    );
}

/// Run `snoci_h4_sto_3g_1_5_ang_energies_wicks` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h4_sto_3g_1_5_ang_energies_wicks_device() {
    snoci_h4_sto_3g_1_5_ang_energies_wicks();
}

/// Test that the H4 STO-3G 1.5 Angstrom fixture, doubling its selected space every iteration with
/// `snoci.growth`, reproduces the expected SCF state energies, reference NOCI energy and selected
/// NOCI energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or selected NOCI energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h4_sto_3g_1_5_ang_energies_wicks_growth() {
    let (_input, _ao, expected): (_, _, ExpectedSNOCI) =
        load_test("SNOCI_H4_STO-3G_1_5_WICKS_GROWTH");
    let (got_scf, got_ref, got_snoci) = run_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS_GROWTH");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H4 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H4 reference NOCI energy",
    );
    assert_close(
        got_snoci,
        expected.snoci_energy,
        1e-8,
        "H4 selected NOCI energy",
    );
}

/// Run `snoci_h4_sto_3g_1_5_ang_energies_wicks_growth` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h4_sto_3g_1_5_ang_energies_wicks_growth_device() {
    snoci_h4_sto_3g_1_5_ang_energies_wicks_growth();
}

/// Test that the H4 STO-3G 1.5 Angstrom disk-backed full M fixture reproduces the
/// expected SCF state energies, reference NOCI energy and selected NOCI energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or selected NOCI energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h4_sto_3g_1_5_ang_energies_wicks_full_m_disk() {
    let (_input, _ao, expected): (_, _, ExpectedSNOCI) =
        load_test("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_DISK");
    let (got_scf, got_ref, got_snoci) =
        run_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_DISK");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H4 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H4 reference NOCI energy",
    );
    assert_close(
        got_snoci,
        expected.snoci_energy,
        1e-8,
        "H4 selected NOCI energy",
    );
}

/// Run `snoci_h4_sto_3g_1_5_ang_energies_wicks_full_m_disk` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h4_sto_3g_1_5_ang_energies_wicks_full_m_disk_device() {
    snoci_h4_sto_3g_1_5_ang_energies_wicks_full_m_disk();
}

/// Test that the H4 STO-3G 1.5 Angstrom transient factor tables fixture reproduces the
/// expected SCF state energies, reference NOCI energy and selected NOCI energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or selected NOCI energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h4_sto_3g_1_5_ang_energies_wicks_factor_tables_none() {
    let (_input, _ao, expected): (_, _, ExpectedSNOCI) =
        load_test("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");
    let (got_scf, got_ref, got_snoci) =
        run_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H4 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H4 reference NOCI energy",
    );
    assert_close(
        got_snoci,
        expected.snoci_energy,
        1e-8,
        "H4 selected NOCI energy",
    );
}

/// Run `snoci_h4_sto_3g_1_5_ang_energies_wicks_factor_tables_none` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h4_sto_3g_1_5_ang_energies_wicks_factor_tables_none_device() {
    snoci_h4_sto_3g_1_5_ang_energies_wicks_factor_tables_none();
}

/// Test factorised selected NOCI with complex-valued Wick's intermediates. The real references are
/// promoted exactly, so complex scalar, AVX2 and AVX-512 runs must reproduce the real fixture.
/// # Panics
/// - If SCF, reference NOCI or selected NOCI energies differ from the real fixture.
/// - If the complex NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h4_sto_3g_1_5_ang_energies_complex_wicks_factor_tables_none() {
    let (_input, _ao, expected): (_, _, ExpectedSNOCI) =
        load_test("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");
    let (got_scf, got_ref, got_snoci) =
        run_complex_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H4 complex-path SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H4 complex-path reference NOCI energy",
    );
    assert_close(
        got_snoci,
        expected.snoci_energy,
        1e-8,
        "H4 complex-path selected NOCI energy",
    );
}

/// Run `snoci_h4_sto_3g_1_5_ang_energies_complex_wicks_factor_tables_none` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h4_sto_3g_1_5_ang_energies_complex_wicks_factor_tables_none_device() {
    snoci_h4_sto_3g_1_5_ang_energies_complex_wicks_factor_tables_none();
}

/// Test that the H4 STO-3G 1.5 Angstrom RAM-backed factor tables fixture reproduces the
/// expected SCF state energies, reference NOCI energy and selected NOCI energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or selected NOCI energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h4_sto_3g_1_5_ang_energies_wicks_factor_tables_ram() {
    let (_input, _ao, expected): (_, _, ExpectedSNOCI) =
        load_test("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_RAM");
    let (got_scf, got_ref, got_snoci) =
        run_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_RAM");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H4 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H4 reference NOCI energy",
    );
    assert_close(
        got_snoci,
        expected.snoci_energy,
        1e-8,
        "H4 selected NOCI energy",
    );
}

/// Run `snoci_h4_sto_3g_1_5_ang_energies_wicks_factor_tables_ram` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h4_sto_3g_1_5_ang_energies_wicks_factor_tables_ram_device() {
    snoci_h4_sto_3g_1_5_ang_energies_wicks_factor_tables_ram();
}

/// Test that the H4 STO-3G 1.5 Angstrom disk-backed factor tables fixture reproduces the
/// expected SCF state energies, reference NOCI energy and selected NOCI energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or selected NOCI energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h4_sto_3g_1_5_ang_energies_wicks_factor_tables_disk() {
    let (_input, _ao, expected): (_, _, ExpectedSNOCI) =
        load_test("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_DISK");
    let (got_scf, got_ref, got_snoci) =
        run_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_DISK");

    let mut want_scf = expected.scf_energies;
    want_scf.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(got_scf.len(), want_scf.len());
    for (i, (&x, &y)) in got_scf.iter().zip(want_scf.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H4 SCF state {i}"));
    }

    assert_close(
        got_ref,
        expected.reference_noci_energy,
        1e-8,
        "H4 reference NOCI energy",
    );
    assert_close(
        got_snoci,
        expected.snoci_energy,
        1e-8,
        "H4 selected NOCI energy",
    );
}

/// Run `snoci_h4_sto_3g_1_5_ang_energies_wicks_factor_tables_disk` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h4_sto_3g_1_5_ang_energies_wicks_factor_tables_disk_device() {
    snoci_h4_sto_3g_1_5_ang_energies_wicks_factor_tables_disk();
}

/// Test that the H4 STO-3G 1.5 Angstrom storage backends agree with the full-M RAM
/// Wick's fixture.
/// # Panics
/// - If the number of SCF states differs between storage backends.
/// - If SCF, reference NOCI or selected NOCI energy differs between storage backends
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h4_sto_3g_1_5_ang_storage_backends_agree() {
    let (got_scf_ram, got_ref_ram, got_snoci_ram) =
        run_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS");
    let (got_scf_full_m_disk, got_ref_full_m_disk, got_snoci_full_m_disk) =
        run_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_DISK");
    let (got_scf_factor_tables_none, got_ref_factor_tables_none, got_snoci_factor_tables_none) =
        run_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_NONE");
    let (got_scf_factor_tables_ram, got_ref_factor_tables_ram, got_snoci_factor_tables_ram) =
        run_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_RAM");
    let (got_scf_factor_tables_disk, got_ref_factor_tables_disk, got_snoci_factor_tables_disk) =
        run_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS_FULL_M_NONE_FACTOR_TABLES_DISK");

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
            &format!("H4 SCF state {i} disk-backed full M agreement"),
        );
    }
    assert_close(
        got_ref_ram,
        got_ref_full_m_disk,
        1e-8,
        "H4 reference NOCI disk-backed full M agreement",
    );
    assert_close(
        got_snoci_ram,
        got_snoci_full_m_disk,
        1e-8,
        "H4 selected NOCI disk-backed full M agreement",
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
            &format!("H4 SCF state {i} transient factor tables agreement"),
        );
    }
    assert_close(
        got_ref_ram,
        got_ref_factor_tables_none,
        1e-8,
        "H4 reference NOCI transient factor tables agreement",
    );
    assert_close(
        got_snoci_ram,
        got_snoci_factor_tables_none,
        1e-8,
        "H4 selected NOCI transient factor tables agreement",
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
            &format!("H4 SCF state {i} RAM-backed factor tables agreement"),
        );
    }
    assert_close(
        got_ref_ram,
        got_ref_factor_tables_ram,
        1e-8,
        "H4 reference NOCI RAM-backed factor tables agreement",
    );
    assert_close(
        got_snoci_ram,
        got_snoci_factor_tables_ram,
        1e-8,
        "H4 selected NOCI RAM-backed factor tables agreement",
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
            &format!("H4 SCF state {i} disk-backed factor tables agreement"),
        );
    }
    assert_close(
        got_ref_ram,
        got_ref_factor_tables_disk,
        1e-8,
        "H4 reference NOCI disk-backed factor tables agreement",
    );
    assert_close(
        got_snoci_ram,
        got_snoci_factor_tables_disk,
        1e-8,
        "H4 selected NOCI disk-backed factor tables agreement",
    );
}

/// Run `snoci_h4_sto_3g_1_5_ang_storage_backends_agree` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h4_sto_3g_1_5_ang_storage_backends_agree_device() {
    snoci_h4_sto_3g_1_5_ang_storage_backends_agree();
}

/// Test that the H4 STO-3G 1.5 Angstrom reference space agrees with and without Wick's intermediates.
/// # Panics
/// - If the number of SCF states differs between implementations.
/// - If SCF or reference NOCI energy differs between implementations outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h4_sto_3g_1_5_ang_energies_agree() {
    let (got_scf, got_ref, _got_snoci) = run_snoci_fixture("SNOCI_H4_STO-3G_1_5");
    let (got_scf_wicks, got_ref_wicks, _got_snoci_wicks) =
        run_snoci_fixture_wicks("SNOCI_H4_STO-3G_1_5_WICKS");

    assert_eq!(got_scf.len(), got_scf_wicks.len());
    for (i, (&x, &y)) in got_scf.iter().zip(got_scf_wicks.iter()).enumerate() {
        assert_close(x, y, 1e-8, &format!("H4 SCF state {i} Wicks agreement"));
    }

    assert_close(
        got_ref,
        got_ref_wicks,
        1e-8,
        "H4 reference NOCI Wicks agreement",
    );
}

/// Run `snoci_h4_sto_3g_1_5_ang_energies_agree` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h4_sto_3g_1_5_ang_energies_agree_device() {
    snoci_h4_sto_3g_1_5_ang_energies_agree();
}

/// Test an H4 double-excitation pair through ordinary and Wick's matrix builders.
/// # Panics
/// - If the selected candidates are not alpha-alpha doubles relative to their parents.
/// - If ordinary and Wick's Hamiltonian or overlap matrices disagree outside tolerance.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h4_sto_3g_1_5_ang_double_excitation_pair_wicks() {
    let (mut input, ao, _expected): (_, _, ExpectedSNOCI) = load_test("SNOCI_H4_STO-3G_1_5");

    let basis = generate_reference_noci_basis(&ao, &mut input, None, None);
    let refs: Vec<_> = basis
        .states
        .iter()
        .filter(|s| s.noci_basis)
        .cloned()
        .collect();
    let reference_space = NOCISpace::from_scf(&refs);
    let sources = (0..reference_space.len())
        .map(NOCIIndex)
        .collect::<Vec<_>>();
    let candidates = reference_space.excited_from(&sources, &input, false);
    let rank = |parent: usize, child_oa: Bits, child_ob: Bits| {
        let parent = &refs[parent];
        (
            (parent.oa & !child_oa).count_ones() as usize,
            (child_oa & !parent.oa).count_ones() as usize,
            (parent.ob & !child_ob).count_ones() as usize,
            (child_ob & !parent.ob).count_ones() as usize,
        )
    };

    let left = (0..candidates.len())
        .map(NOCIIndex)
        .find(|&index| {
            candidates.parent(index) == 0
                && rank(
                    0,
                    candidates.occupations(index).0,
                    candidates.occupations(index).1,
                ) == (2, 2, 0, 0)
        })
        .expect("missing RHF alpha-alpha double excitation");
    let right = (0..candidates.len())
        .map(NOCIIndex)
        .find(|&index| {
            candidates.parent(index) == 1
                && rank(
                    1,
                    candidates.occupations(index).0,
                    candidates.occupations(index).1,
                ) == (2, 2, 0, 0)
        })
        .expect("missing alpha-parent alpha-alpha double excitation");
    assert_eq!(
        rank(
            0,
            candidates.occupations(left).0,
            candidates.occupations(left).1
        ),
        (2, 2, 0, 0)
    );
    assert_eq!(
        rank(
            1,
            candidates.occupations(right).0,
            candidates.occupations(right).1
        ),
        (2, 2, 0, 0)
    );

    let probe = candidates.subset(&[left, right]);
    let indices = [NOCIIndex(0), NOCIIndex(1)];
    let mocache = build_mo_cache(&ao, reference_space.parents(), input.scf.d_tol);
    let data = NOCIData::new(&ao, &probe, &input, 1e-12, None).withmocache(&mocache);
    let (h, s, _dt) = build_noci_hs(&data, &indices, &indices, true);

    let (mut input_wicks, ao_wicks, _expected): (_, _, ExpectedSNOCI) =
        load_test("SNOCI_H4_STO-3G_1_5_WICKS");
    input_wicks.wicks.compare = false;
    let basis_wicks = generate_reference_noci_basis(&ao_wicks, &mut input_wicks, None, None);
    let refs_wicks: Vec<_> = basis_wicks
        .states
        .iter()
        .filter(|s| s.noci_basis)
        .cloned()
        .collect();
    let reference_space_wicks = NOCISpace::from_scf(&refs_wicks);
    let sources_wicks = (0..reference_space_wicks.len())
        .map(NOCIIndex)
        .collect::<Vec<_>>();
    let candidates_wicks = reference_space_wicks.excited_from(&sources_wicks, &input_wicks, false);
    let rank_wicks = |parent: usize, child_oa: Bits, child_ob: Bits| {
        let parent = &refs_wicks[parent];
        (
            (parent.oa & !child_oa).count_ones() as usize,
            (child_oa & !parent.oa).count_ones() as usize,
            (parent.ob & !child_ob).count_ones() as usize,
            (child_ob & !parent.ob).count_ones() as usize,
        )
    };
    let left_wicks = (0..candidates_wicks.len())
        .map(NOCIIndex)
        .find(|&index| {
            candidates_wicks.parent(index) == 0
                && rank_wicks(
                    0,
                    candidates_wicks.occupations(index).0,
                    candidates_wicks.occupations(index).1,
                ) == (2, 2, 0, 0)
        })
        .expect("missing Wicks RHF alpha-alpha double excitation");
    let right_wicks = (0..candidates_wicks.len())
        .map(NOCIIndex)
        .find(|&index| {
            candidates_wicks.parent(index) == 1
                && rank_wicks(
                    1,
                    candidates_wicks.occupations(index).0,
                    candidates_wicks.occupations(index).1,
                ) == (2, 2, 0, 0)
        })
        .expect("missing Wicks alpha-parent alpha-alpha double excitation");
    let probe_wicks = candidates_wicks.subset(&[left_wicks, right_wicks]);
    let mocache_wicks = build_mo_cache(
        &ao_wicks,
        reference_space_wicks.parents(),
        input_wicks.scf.d_tol,
    );
    let (_mpi_lock, universe) = mpi_universe();
    let world = universe.world();
    let wicks = build_wicks_shared::<f64>(
        &world,
        &ao_wicks,
        reference_space_wicks.parents(),
        1e-12,
        &input_wicks,
    );
    let data_wicks = NOCIData::new(
        &ao_wicks,
        &probe_wicks,
        &input_wicks,
        1e-12,
        Some(wicks.view()),
    )
    .withmocache(&mocache_wicks);
    let (h_wicks, s_wicks, _dt) = build_wicks_hs(&data_wicks, &wicks, &indices, &indices, true);

    assert_eq!(h.shape(), &[2, 2]);
    assert_eq!(s.shape(), &[2, 2]);
    for i in 0..2 {
        for j in 0..2 {
            assert!(h[(i, j)].is_finite());
            assert!(s[(i, j)].is_finite());
            assert_close(h[(i, j)], h[(j, i)], 1e-10, &format!("H4 H {i},{j}"));
            assert_close(s[(i, j)], s[(j, i)], 1e-10, &format!("H4 S {i},{j}"));
        }
        assert_close(s[(i, i)], 1.0, 1e-10, &format!("H4 S diagonal {i}"));
    }
    assert_wicks_naive_agree((&h_wicks, &s_wicks), (&h, &s), 1e-9, "H4 rank-two Wicks");
    assert!(h[(0, 1)].abs() > 1e-12 || s[(0, 1)].abs() > 1e-12);
}

/// Run `snoci_h4_sto_3g_1_5_ang_double_excitation_pair_wicks` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h4_sto_3g_1_5_ang_double_excitation_pair_wicks_device() {
    snoci_h4_sto_3g_1_5_ang_double_excitation_pair_wicks();
}

/// Test that the H2 3-21G 1.5 Angstrom fixture reproduces the expected SCF state energies,
/// reference NOCI energy and selected NOCI energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or selected NOCI energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[test]
#[serial]
fn snoci_h2_3_21g_1_5_ang_energies() {
    let (_input, _ao, expected): (_, _, ExpectedSNOCI) = load_test("SNOCI_H2_3-21G_1_5");
    let (got_scf, got_ref, got_snoci) = run_snoci_fixture("SNOCI_H2_3-21G_1_5");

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
        got_snoci,
        expected.snoci_energy,
        1e-8,
        "H2 selected NOCI energy",
    );
}

/// Test that the H2 3-21G 1.5 Angstrom fixture reproduces the expected SCF state energies,
/// reference NOCI energy and selected NOCI energy.
/// # Panics
/// - If the number of SCF states differs from the stored reference.
/// - If SCF, reference NOCI or selected NOCI energy differs from the known good value
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h2_3_21g_1_5_ang_energies_wicks() {
    let (_input, _ao, expected): (_, _, ExpectedSNOCI) = load_test("SNOCI_H2_3-21G_1_5_WICKS");
    let (got_scf, got_ref, got_snoci) = run_snoci_fixture_wicks("SNOCI_H2_3-21G_1_5_WICKS");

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
        got_snoci,
        expected.snoci_energy,
        1e-8,
        "H2 selected NOCI energy",
    );
}

/// Run `snoci_h2_3_21g_1_5_ang_energies_wicks` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h2_3_21g_1_5_ang_energies_wicks_device() {
    snoci_h2_3_21g_1_5_ang_energies_wicks();
}

/// Test that the H2 3-21G 1.5 Angstrom fixture agrees with and without Wick's intermediates.
/// # Panics
/// - If the number of SCF states differs between implementations.
/// - If SCF, reference NOCI or selected NOCI energy differs between implementations
///   outside tolerance.
/// - If the NOCI-PT2 GMRES solve does not converge.
#[cfg_attr(not(feature = "gpu"), test)]
#[cfg_attr(not(feature = "gpu"), serial)]
fn snoci_h2_3_21g_1_5_ang_energies_agree() {
    let (got_scf, got_ref, got_snoci) = run_snoci_fixture("SNOCI_H2_3-21G_1_5");
    let (got_scf_wicks, got_ref_wicks, got_snoci_wicks) =
        run_snoci_fixture_wicks("SNOCI_H2_3-21G_1_5_WICKS");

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
    assert_close(
        got_snoci,
        got_snoci_wicks,
        1e-8,
        "H2 selected NOCI Wicks agreement",
    );
}

/// Run `snoci_h2_3_21g_1_5_ang_energies_agree` with the GPU Wick evaluator.
/// # Panics
/// - If device evaluation fails or the fixture checks fail.
#[cfg(feature = "gpu")]
#[test]
#[serial]
fn snoci_h2_3_21g_1_5_ang_energies_agree_device() {
    snoci_h2_3_21g_1_5_ang_energies_agree();
}
