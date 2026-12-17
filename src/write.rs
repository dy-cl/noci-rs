// write.rs
// Standard library imports.
use std::fmt::Display;
use std::fs::{File as StdFile, create_dir_all};
use std::io::{BufWriter, Write};

// External crate imports.
use hdf5::File;
use hdf5::types::VarLenUnicode;
use ndarray::{Array1, Array2};

// Crate-root imports.
use crate::input::{
    ExcitationGen, InitialShift, Input, MatrixFormat, SNOCIPreconditioner, StateType, WicksStorage,
};
use crate::{AoData, NOCIScalar};

const CAMEL: &str = r#"
                                                           .:=+#%%%%%#*+:
            .-===+:                                  .:-=+#%@@@@@@@@@@@@@%*-.
  -+******#%@@@@@@%=                          :-=**#%%@@@@@@%%%%%@@@@%%%%@@@@%*+=-:.
=%@@@@@@@@@@%%%%%%%@#.                     -*%@@@@@@@@%%%%%%@@@@@@@@@@@@@%%%@@@@@@@%%*=:
+%%##%@@@@@%%%@@@@%%@%:                  -#@@@%%%%%%%%@@@@@@@@@@@@@@@@@@@@@@@%%%%%%@@@@@#-
      :=*#%@@@%@@@@@%@%-                +@@%%%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@%%%%%@@#:
           .:+@%%@@@@%%@=             -#@%%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@%%@@+
              =@@%%@@@%%@*.        :=#@@%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@%%@=
               :#@@%%@@@%@@#+==+*#%@@@%%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@%@#
                 =%@@%%@@%@@@@@@@@@%%%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@%@+%:
                  .+%@@%%%%%%%%%%%%@@@%%%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@%%%@@@@@@@@@%@+ %+
                    .=#@@@@@@@%%%%%%%%@@@%%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@%%%%%@@@@@@@@@@@@%@+ %%
                       .-+#%%@@@@@@@@@%%%@@@@@@@@@@@@@@@@@@@%%%%%%%%%%%%@@@@@%+#@%@@@@@@@%@# %@=
                            ..:::--::..  =#%%@@@@@@@@@@%%%%@@@@@@@@@@@@@%#*=:  %@%@@@@%@@@%@:*@%+.
                                           *@%@@%%%@@@@@@@@@%%%%###*+=-:.     .@@%@@@%@%%%%%#.#@@*
                                          :%%@%%@@@%@%@=::...                  #@%@@%@%@@@%%@* =##-
                                         .%@%%@@*-#@%%@*                       -@%@%@* :*%@%%@*
                                         #@%@@#:   *@%%@-                      .@%%%%.   .*@@%@#.
                                        +@%@%-      =@@%%.                     :@%%@*      -%@%@%:
                                       +@%@*.        :%@%%.                    -@%%@-       .#@%@@=
                                     .*@%%-           .%%@%.                   +@%%%.         *@%%@*
                                    :%@%%:             .%%@%.                  #@%@%           %%%%#
                                    %@@%:               -@%@*                 -@%@%-           =@%@-
                                   :%@#.                 -%@%.               .%%@+              %%%.
                                   +@#                    :%@+              .#@%-               *@%.
                                  :%%.                     .%%:            .#@%:                +@%.
                                 :%@:                       :@#           :%@%.                 =@%:
                                :%@+                         *@+         =@@%.                  =%@-
                               -%@#                          =%@:      .*@%@:                 .-%@%:
                           =**%@@#                         .:%@@-   -*#@@@%:                +%%@%%#.
                           :++***-                        =%@%%%+   =##+==:                 .:...
"#;

/// Print camel banner at the top of output.
/// # Arguments:
/// - None.
/// # Returns
/// - `()`: Prints a camel to  stdout.
fn print_banner() {
    print!("{CAMEL}");
    println!("{:^100}", "noci-rs");
    println!();
}

/// Print input options at the top of output.
/// # Arguments:
/// - `input`: User specified input options.
/// # Returns
/// - `()`: Prints the parsed input options to stdout.
pub fn print_input(input: &Input) {
    // Print the program banner and molecular specification.
    print_banner();
    let left = "=".repeat(45);
    let right = "=".repeat(46);
    println!("{}INPUT OPTIONS{}", left, right);

    println!("MOL");
    println!("BASIS: {}", input.mol.basis);
    println!("UNIT: {}", input.mol.unit);
    println!("R: {:?}", input.mol.r_list);
    println!("NGEOMS: {}", input.mol.geoms.len());
    if let Some(g0) = input.mol.geoms.first() {
        println!("GEOM[0]: {:?}", g0);
    }
    println!();

    // Print SCF convergence controls and concise branch-tracking metadata.
    println!("SCF");
    println!("MAX_CYCLE: {}", input.scf.max_cycle);
    println!("ETOL: {}", input.scf.e_tol);
    println!("FDS_SDF_TOL: {}", input.scf.fds_sdf_tol);
    println!("DTOL: {}", input.scf.d_tol);
    println!("DIIS SPACE DIM: {}", input.scf.diis.space);
    println!("IMOM: {}", input.scf.imom);
    println!();

    if let StateType::Mom(recipes) = &input.states {
        for recipe in recipes {
            println!("  LABEL: {}", recipe.label);
            println!("    HOLOMORPHIC: {}", recipe.holomorphic);
            println!("    PARTNER: {:?}", recipe.partner);
        }
    }
    println!();

    // Expand the selected state-generation model and all of its recipes.
    println!("STATES");
    match &input.states {
        StateType::Mom(recipes) => {
            println!("TYPE: MOM");
            println!("NRECIPES: {}", recipes.len());
            for (i, r) in recipes.iter().enumerate() {
                println!("RECIPE {}:", i + 1);
                println!("  LABEL: {}", r.label);
                println!("  NOCI: {}", r.noci);

                match &r.spin_bias {
                    Some(sb) => {
                        println!("  SPIN_BIAS:");
                        println!("    POL: {:.6}", sb.pol);
                        println!("    PATTERN: {:?}", sb.pattern);
                    }
                    None => println!("  SPIN_BIAS: NONE"),
                }

                match &r.spatial_bias {
                    Some(sb) => {
                        println!("  SPATIAL_BIAS:");
                        println!("    POL: {:.6}", sb.pol);
                        println!("    PATTERN: {:?}", sb.pattern);
                    }
                    None => println!("  SPATIAL_BIAS: NONE"),
                }

                match &r.scfexcitation {
                    Some(ex) => {
                        println!("  EXCIT:");
                        for (name, offsets) in [("ALPHA", ex.alpha), ("BETA", ex.beta)] {
                            match offsets {
                                Some((occ, vir)) => println!("    {name}: OCC {occ}, VIR {vir}"),
                                None => println!("    {name}: NONE"),
                            }
                        }
                    }
                    None => println!("  EXCIT: NONE"),
                }
            }
        }
        StateType::Metadynamics(m) => {
            println!("TYPE: METADYNAMICS");
            println!("NSTATES_RHF: {}", m.nstates_rhf);
            println!("NSTATES_UHF: {}", m.nstates_uhf);
            println!("SPINPOL: {:.6}", m.spinpol);
            println!("SPATIALPOL: {:.6}", m.spatialpol);
            println!("LAMBDA: {:.6}", m.lambda);
            println!("MAX_ATTEMPTS: {}", m.max_attempts);
        }
    }
    println!();

    // Print determinant-space excitation and propagation settings.
    println!("EXCIT");
    println!("LEVEL (ORDER): {:?}", input.excit.orders);
    println!("ALL: {}", input.excit.all);
    println!();

    println!("PROP");
    if let Some(prop) = input.prop.as_ref() {
        println!("DT: {}", prop.dt);
        println!("PROPAGATOR: {}", prop.propagator.as_str());
    } else {
        println!("NONE");
    }
    println!();

    // Print deterministic projector controls when enabled.
    println!("DET");
    match &input.det {
        Some(d) => {
            println!("ENABLED: true");
            println!("MAX_STEPS: {}", d.max_steps);
            println!("DYNAMIC_SHIFT: {}", d.dynamic_shift);
            println!("DYNAMIC_SHIFT_ALPHA: {}", d.dynamic_shift_alpha);
            println!("ETOL: {:}", d.e_tol);
            println!("PROJECTOR_EPS: {:}", d.projector_eps);
            println!("CANONICAL_STATES_N: {:}", d.canonical_states_n);
            println!("CANONICAL_TERMS_M: {:}", d.canonical_terms_m);
        }
        None => {
            println!("ENABLED: false");
        }
    }
    println!();

    // Print stochastic propagation, compression, and factor-storage controls.
    println!("QMC");
    match &input.qmc {
        Some(q) => {
            println!("ENABLED: true");
            println!("INITIAL_POPULATION: {}", q.initial_population);
            println!("TARGET_POPULATION: {}", q.target_population);
            match q.n_projected {
                Some(n) => println!("N_PROJECTED: {}", n),
                None => println!("N_PROJECTED: NREF"),
            }
            println!("NCYCLES: {}", q.ncycles);
            println!("NREPORTS: {}", q.nreports);
            println!("FRI_POPULATION_CUTOFF: {}", q.fri.population_cutoff);
            println!("FRI_SPAWN_CUTOFF: {}", q.fri.spawn_cutoff);
            println!(
                "FRI_PRE_OVERLAP_TARGET_NNZ_PER_RANK: {}",
                q.fri.pre_overlap_target_nnz
            );
            println!(
                "FRI_SHIFT_TANGENT_TARGET_NNZ_PER_RANK: {}",
                q.fri.shift_tangent_target_nnz
            );
            match q.initial_shift {
                InitialShift::Hf => println!("INITIAL_SHIFT: hf"),
                InitialShift::Noci => println!("INITIAL_SHIFT: noci"),
                InitialShift::Value(x) => println!("INITIAL_SHIFT: {}", x),
            }
            println!("SHIFT_DAMPING: {}", q.shift_damping);
            println!("POPULATION_RESTORING: {}", q.population_restoring);
            let excitation_gen = match q.excitation_gen {
                ExcitationGen::Uniform => "uniform",
                ExcitationGen::HeatBath => "heat-bath",
                ExcitationGen::ApproximateHeatBath => "approximate-heat-bath",
                ExcitationGen::OverlapWeighted => "overlap-weighted",
                ExcitationGen::Pchb => "pchb",
            };
            println!("EXCITATION_GEN: {}", excitation_gen);
            println!("FACTOR_TABLES: {}", q.factor_tables.as_str());
            println!("SAPPLY_FACTOR_TABLES: {}", q.sapply_factor_tables.as_str());
            println!("BAPPLY_FACTOR_TABLES: {}", q.bapply_factor_tables.as_str());
            println!("OVERLAP_WEIGHT: {}", q.overlap_weight);
            println!("OPTIMISE_OVERLAP_WEIGHT: {}", q.optimise_overlap_weight);
            println!("SEED: {:?}", q.seed);
        }
        None => {
            println!("ENABLED: false");
        }
    }
    println!();

    // Print selected-NOCI and linear-solver controls.
    println!("SNOCI");
    match &input.snoci {
        Some(s) => {
            println!("ENABLED: true");
            println!("MAX_ITER: {}", s.max_iter);
            println!("MAX_DIM: {}", s.max_dim);
            println!("MAX_ADD: {}", s.max_add);
            println!("GROWTH: {}", s.growth);
            println!("SIGMA: {}", s.sigma);
            println!("TOL: {}", s.tol);
            println!("IMAG_SHIFTS: {:?}", s.imag_shifts);
            println!("ROOTS: {:?}", s.roots);
            println!("PRECONDITIONER: {}", s.preconditioner.as_str());
            if matches!(s.preconditioner, SNOCIPreconditioner::WallChebyshev) {
                println!("CHEBYSHEV_ORDER: {}", s.chebyshev_order);
            }
            println!("FULL_M: {}", s.full_m.as_str());
            println!("FACTOR_TABLES: {}", s.factor_tables.as_str());
            println!("GMRES:");
            println!("  MAX_ITER: {}", s.gmres.max_iter);
            println!("  RESTART: {}", s.gmres.restart);
            println!("  RES_TOL: {}", s.gmres.res_tol);
        }
        None => {
            println!("ENABLED: false");
        }
    }
    println!();

    // Print the NOCC Monte Carlo enablement state.
    println!("GNOCCMC");
    match &input.gnoccmc {
        Some(n) => {
            println!("ENABLED: true");
            println!("ACTIVE_SPACE_TOL: {:e}", n.active_space_tol);
            println!("MAX_CUMULANT: {}", n.max_cumulant);
            println!("FOIS_TOL: {:e}", n.fois_tol);
            println!("MAX_MACRO: {}", n.max_macro);
            println!("RESIDUAL_TOL: {:e}", n.residual_tol);
            println!("LEVEL_SHIFT: {}", n.level_shift);
            println!("HOLOMORPHIC: {}", n.holomorphic);
            println!("NEWTON: {}", n.newton.as_str());
            println!("PRECONDITIONER: {}", n.preconditioner.as_str());
            println!("GMRES:");
            println!("  MAX_ITER: {}", n.gmres.max_iter);
            println!("  RESTART: {}", n.gmres.restart);
            println!("  RES_TOL: {:e}", n.gmres.res_tol);
        }
        None => {
            println!("ENABLED: false");
        }
    }
    println!();

    // Print the JM-NOCCMC enablement state.
    println!("JMNOCCMC");
    match &input.jmnoccmc {
        Some(j) => {
            println!("ENABLED: true");
            println!("CLUSTER_RANK: {}", j.cluster_rank);
            match j.expansion_rank {
                Some(rank) => println!("EXPANSION_RANK: {}", rank),
                None => println!("EXPANSION_RANK: all"),
            }
            println!("DT: {}", j.dt);
            match &j.det {
                Some(d) => {
                    println!("DET:");
                    println!("  MAX_STEPS: {}", d.max_steps);
                    println!("  RESIDUAL_TOL: {:e}", d.residual_tol);
                    println!("  E_TOL: {:e}", d.e_tol);
                    println!("  DYNAMIC_SHIFT: {}", d.dynamic_shift);
                    println!("  DYNAMIC_SHIFT_ALPHA: {}", d.dynamic_shift_alpha);
                    println!("  DIAGNOSTICS: {}", d.diagnostics);
                    println!("  NULL_EPS: {:e}", d.null_eps);
                    println!("  NULL_N: {}", d.null_n);
                }
                None => println!("DET: none"),
            }
            match &j.qmc {
                Some(_) => {
                    println!("QMC:");
                    println!("  MEMORY_EFFECTIVE: {}", j.memory_effective);
                }
                None => println!("QMC: none"),
            }
        }
        None => {
            println!("ENABLED: false");
        }
    }
    println!();

    // Print output and restart policy.
    println!("WRITE");
    println!("VERBOSE: {}", input.write.verbose);
    println!("WRITE_DIR: {}", input.write.write_dir);
    println!(
        "WRITE_DETERMINISTIC_COEFFS: {}",
        input.write.write_deterministic_coeffs
    );
    println!("WRITE_ORBITALS: {}", input.write.write_orbitals);
    println!(
        "WRITE_EXCITATION_HIST: {}",
        input.write.write_excitation_hist
    );
    println!("WRITE_MATRICES: {}", input.write.write_matrices);
    let matrix_format = match &input.write.matrix_format {
        MatrixFormat::Text => "text",
        MatrixFormat::Npy => "npy",
    };
    println!("MATRIX_FORMAT: {}", matrix_format);
    println!("WRITE_RESTART: {:?}", input.write.write_restart);
    println!(
        "WRITE_RESTART_INTERVAL: {:?}",
        input.write.write_restart_interval
    );
    println!("READ_RESTART: {:?}", input.write.read_restart);
    println!();

    // Print nonorthogonal-Wick comparison and storage policy.
    println!("WICKS");
    println!("ENABLED: {}", input.wicks.enabled);
    println!("COMPARE: {}", input.wicks.compare);
    let storage = match &input.wicks.storage {
        WicksStorage::RAM => "ram",
        WicksStorage::Disk => "disk",
    };
    println!("STORAGE: {}", storage);
    println!("CACHEDIR: {:?}", input.wicks.cachedir);

    println!("{}", "=".repeat(100));
}

/// Write sufficient data of an SCF state into an HDF5  file such that we can plot the orbitals in post.
/// Of course, this does not contain the geometry or basis used, but this can be provided in the input to a
/// plotting script provided we have not forgotten what was used.
/// # Arguments:
/// - `path`: Filepath for the HDF5 file.
/// - `label`: Sanitised label of the SCF state.
/// - `ao`: Contains AO integrals and metadata.
/// - `c`: Alpha and beta MO coefficient matrices `(C^alpha, C^beta)`.
/// - `e`: Alpha and beta MO energy vectors `(epsilon^alpha, epsilon^beta)`.
/// - `occ`: Alpha and beta MO occupation vectors `(n^alpha, n^beta)`.
/// - `d`: Alpha and beta AO density matrices `(D^alpha, D^beta)`.
/// # Returns
/// - `()`: Writes orbital data to the HDF5 file at `path`.
pub fn write_orbitals(
    path: &str,
    ao: &AoData,
    label: &str,
    c: (&Array2<f64>, &Array2<f64>),
    e: (&Array1<f64>, &Array1<f64>),
    occ: (&[f64], &[f64]),
    d: (&Array2<f64>, &Array2<f64>),
) {
    // Unpack spin pairs while preserving the common alpha-then-beta file convention.
    let (ca, cb) = c;
    let (ea, eb) = e;
    let (oa, ob) = occ;
    let (da, db) = d;

    // Create a fresh HDF5 container for this SCF state.
    let f = File::create(path).unwrap();

    // Store scalar/string metadata required to identify and interpret the AO basis.
    let vlabel: VarLenUnicode = label.parse().unwrap();
    f.new_dataset::<VarLenUnicode>()
        .create("label")
        .unwrap()
        .write_scalar(&vlabel)
        .unwrap();
    let labelsvlu: Vec<VarLenUnicode> = ao.labels.iter().map(|s| s.parse().unwrap()).collect();
    f.new_dataset::<VarLenUnicode>()
        .shape(labelsvlu.len())
        .create("aolabels")
        .unwrap()
        .write(&labelsvlu)
        .unwrap();

    // Store electron counts in a portable integer representation.
    let neleci64: Vec<i64> = ao.nelec.iter().copied().collect();
    f.new_dataset::<i64>()
        .shape(neleci64.len())
        .create("nelec")
        .unwrap()
        .write(&neleci64)
        .unwrap();

    // Store the AO metric and all spin-resolved orbital quantities with explicit shapes.
    let n = ao.s.ncols();
    f.new_dataset::<f64>()
        .shape((n, n))
        .create("S")
        .unwrap()
        .write(&ao.s)
        .unwrap();
    f.new_dataset::<f64>()
        .shape((n, n))
        .create("ca")
        .unwrap()
        .write(ca)
        .unwrap();
    f.new_dataset::<f64>()
        .shape((n, n))
        .create("cb")
        .unwrap()
        .write(cb)
        .unwrap();
    f.new_dataset::<f64>()
        .shape((n, n))
        .create("da")
        .unwrap()
        .write(da)
        .unwrap();
    f.new_dataset::<f64>()
        .shape((n, n))
        .create("db")
        .unwrap()
        .write(db)
        .unwrap();
    f.new_dataset::<f64>()
        .shape(ea.len())
        .create("ea")
        .unwrap()
        .write(ea)
        .unwrap();
    f.new_dataset::<f64>()
        .shape(eb.len())
        .create("eb")
        .unwrap()
        .write(eb)
        .unwrap();
    f.new_dataset::<f64>()
        .shape(oa.len())
        .create("oa")
        .unwrap()
        .write(oa)
        .unwrap();
    f.new_dataset::<f64>()
        .shape(ob.len())
        .create("ob")
        .unwrap()
        .write(ob)
        .unwrap();
}

/// Write matrix to disk.
/// # Arguments:
/// - `path`: Output path.
/// - `m`: Matrix to write.
/// # Returns:
/// - `()`: Writes matrix to disk.
pub fn write_matrix<T: Display>(
    path: &str,
    m: &Array2<T>,
) {
    let mut f = BufWriter::new(StdFile::create(path).unwrap());

    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            if j > 0 {
                write!(f, " ").unwrap();
            }
            write!(f, "{}", m[(i, j)]).unwrap();
        }
        writeln!(f).unwrap();
    }
}

/// Write a matrix to disk as a C-ordered little-endian NumPy `.npy` file, `float64` for real
/// and `complex128` for complex scalars.
/// # Arguments:
/// - `path`: Output path.
/// - `m`: Matrix to write.
/// # Returns:
/// - `()`: Writes matrix to disk.
pub fn write_npy<T: NOCIScalar>(
    path: &str,
    m: &Array2<T>,
) {
    let mut f = BufWriter::with_capacity(1 << 24, StdFile::create(path).unwrap());

    // Header dictionary, padded with spaces so the data start on a 64-byte boundary.
    let complex = std::mem::size_of::<T>() == 2 * std::mem::size_of::<f64>();
    let descr = if complex { "<c16" } else { "<f8" };
    let dict = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': ({}, {}), }}",
        m.nrows(),
        m.ncols()
    );
    let pad = (64 - (10 + dict.len() + 1) % 64) % 64;
    let header = format!("{dict}{}\n", " ".repeat(pad));

    // Magic string, version 1.0, header length and header.
    f.write_all(b"\x93NUMPY\x01\x00").unwrap();
    f.write_all(&(header.len() as u16).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();

    // Elements in row-major order, imaginary parts after real parts for complex scalars.
    for x in m.iter() {
        f.write_all(&x.re().to_le_bytes()).unwrap();
        if complex {
            f.write_all(&x.im().to_le_bytes()).unwrap();
        }
    }
}

/// Write Hamiltonian and overlap matrices to disk.
/// # Arguments:
/// - `write_dir`: Directory to write matrices into.
/// - `h`: Hamiltonian matrix.
/// - `s`: Overlap matrix.
/// - `format`: File format of the matrices.
/// # Returns:
/// - `()`: Writes `HAMI` and `OVLP`, or `HAMI.npy` and `OVLP.npy`.
pub fn write_hs_matrices<T: NOCIScalar + Display>(
    write_dir: &str,
    h: &Array2<T>,
    s: &Array2<T>,
    format: &MatrixFormat,
) {
    create_dir_all(write_dir).unwrap();
    match format {
        MatrixFormat::Text => {
            write_matrix(&format!("{}/HAMI", write_dir), h);
            write_matrix(&format!("{}/OVLP", write_dir), s);
        }
        MatrixFormat::Npy => {
            write_npy(&format!("{}/HAMI.npy", write_dir), h);
            write_npy(&format!("{}/OVLP.npy", write_dir), s);
        }
    }
}
