// input/parse.rs

// Standard library imports.
use std::fs;
use std::path::Path;

// External crate imports.
use rlua::{Lua, Table, Value};

// Crate-root imports.
use crate::{Error, Result};

// Parent/sibling imports.
use super::{
    DeterministicOptions, DiisOptions, ExcitationGen, ExcitationOptions, FriOptions, GMRESOptions,
    GNOCCMCOptions, InitialShift, Input, JMDeterministicOptions, JMNOCCMCOptions, MatrixFormat,
    Metadynamics, MolOptions, NOCCNewton, NOCCPreconditioner, PropagationOptions, Propagator,
    QMCOptions, ResHFOptions, SCFExcitation, SCFInfo, SNOCIOptions, SNOCIPreconditioner,
    SNOCIStorage, SpatialBias, Spin, SpinBias, StateRecipe, StateType, WicksOptions, WicksStorage,
    WriteOptions,
};

/// Read required table from Lua globals.
/// # Arguments:
/// - `globals`: Lua globals table.
/// - `name`: Required table name.
/// # Returns:
/// - `Table`: Parsed Lua table.
fn required_table<'lua>(
    globals: &Table<'lua>,
    name: &str,
) -> Table<'lua> {
    globals.get(name).unwrap_or_else(|_| {
        println!("Missing required table '{name}'");
        std::process::exit(1);
    })
}

/// Read integer pattern entries taking values in {-1, 0, 1}.
/// # Arguments:
/// - `pat_tbl`: Lua table containing the pattern entries.
/// # Returns:
/// - `Vec<i8>`: Parsed pattern entries.
fn read_pattern(pat_tbl: Table) -> Vec<i8> {
    pat_tbl
        .sequence_values::<i64>()
        .map(|x| x.unwrap())
        .map(|x| match x {
            -1 => -1,
            0 => 0,
            1 => 1,
            _ => {
                eprintln!("pattern entries must be -1, 0, or 1");
                std::process::exit(1);
            }
        })
        .collect()
}

/// Read SNOCI storage option `x \in {none,ram,disk}` from a Lua value.
/// # Arguments:
/// - `name`: Fully qualified input option name used in error messages.
/// - `value`: Lua value read from the input table.
/// - `default`: Default storage strategy used for nil or missing values.
/// # Returns:
/// - `SNOCIStorage`: Parsed storage strategy.
fn read_snoci_storage(
    name: &str,
    value: rlua::Result<Value>,
    default: SNOCIStorage,
) -> SNOCIStorage {
    match value {
        Ok(Value::String(s)) => s
            .to_str()
            .unwrap_or_else(|msg| {
                eprintln!("{msg}");
                std::process::exit(1);
            })
            .parse()
            .unwrap_or_else(|msg| {
                eprintln!("{name}: {msg}");
                std::process::exit(1);
            }),
        Ok(Value::Nil) | Err(_) => default,
        Ok(_) => {
            eprintln!("{name} must be one of 'none', 'ram', or 'disk'");
            std::process::exit(1);
        }
    }
}

/// Read the initial population-control shift from an optional Lua value.
/// Accepts the names `"hf"` and `"noci"` or a finite number in Hartree.
/// # Arguments:
/// - `value`: Raw Lua value for `qmc.initial_shift`.
/// - `default`: Initial shift used when the value is absent.
/// # Returns:
/// - `InitialShift`: Parsed initial shift.
fn read_initial_shift(
    value: rlua::Result<Value>,
    default: InitialShift,
) -> InitialShift {
    let message = "qmc.initial_shift must be 'hf', 'noci', or a finite number";
    let shift = match value {
        Ok(Value::String(s)) => s
            .to_str()
            .unwrap_or_else(|msg| {
                eprintln!("{msg}");
                std::process::exit(1);
            })
            .parse()
            .unwrap_or_else(|msg| {
                eprintln!("qmc.initial_shift: {msg}");
                std::process::exit(1);
            }),
        Ok(Value::Number(x)) => InitialShift::Value(x),
        Ok(Value::Integer(x)) => InitialShift::Value(x as f64),
        Ok(Value::Nil) | Err(_) => default,
        Ok(_) => {
            eprintln!("{message}");
            std::process::exit(1);
        }
    };

    // Reject non-finite user shifts before they reach the propagator.
    if let InitialShift::Value(x) = shift
        && !x.is_finite()
    {
        eprintln!("{message}");
        std::process::exit(1);
    }

    shift
}

/// Read basis state recipe from Lua table.
/// # Arguments:
/// - `t`: Lua table containing the state recipe specification.
/// # Returns:
/// - `StateRecipe`: Parsed state recipe with optional spin bias, spatial bias, and SCF excitation data.
fn read_state_recipe(t: Table) -> StateRecipe {
    // Read scalar recipe fields first, then parse the optional bias and
    // excitation tables against their own defaults.
    let defaults = StateRecipe::default();
    let label: String = t.get("label").unwrap_or(defaults.label);
    let noci: bool = t.get("noci").unwrap_or(defaults.noci);
    let holomorphic: bool = t.get("holomorphic").unwrap_or(defaults.holomorphic);
    let mom: bool = t.get("mom").unwrap_or(defaults.mom);
    let partner: Option<String> = t.get("partner").unwrap_or(defaults.partner);

    let spin_bias = t
        .get::<_, Option<Table>>("spin_bias")
        .unwrap_or(None)
        .map(|sb| {
            let defaults = SpinBias::default();
            let pol: f64 = sb.get("pol").unwrap_or(defaults.pol);
            let pat_tbl: Table = sb.get("pattern").unwrap();
            let pattern = read_pattern(pat_tbl);
            SpinBias { pattern, pol }
        });

    let spatial_bias = t
        .get::<_, Option<Table>>("spatial_bias")
        .unwrap_or(None)
        .map(|sb| {
            let defaults = SpatialBias::default();
            let pol: f64 = sb.get("pol").unwrap_or(defaults.pol);
            let pat_tbl: Table = sb.get("pattern").unwrap();
            let pattern = read_pattern(pat_tbl);
            SpatialBias { pattern, pol }
        });

    // An excitation is either separate `alpha` and `beta` tables, each `{occ, vir}`, or one
    // `{occ, vir}` applied to the channels selected by `spin`.
    let scfexcitation = t
        .get::<_, Option<Table>>("excit")
        .unwrap_or(None)
        .map(|ex| {
            let offsets = |tbl: &Table| (tbl.get("occ").unwrap_or(0), tbl.get("vir").unwrap_or(0));
            let alpha: Option<Table> = ex.get("alpha").unwrap_or(None);
            let beta: Option<Table> = ex.get("beta").unwrap_or(None);
            if alpha.is_some() || beta.is_some() {
                return SCFExcitation {
                    alpha: alpha.as_ref().map(offsets),
                    beta: beta.as_ref().map(offsets),
                };
            }

            let s: String = ex
                .get("spin")
                .unwrap_or_else(|_| Spin::default().as_str().to_string());
            let spin: Spin = s.parse().unwrap_or_else(|msg| {
                eprintln!("{msg}");
                std::process::exit(1);
            });
            let pair = offsets(&ex);
            let (alpha, beta) = match spin {
                Spin::Alpha => (true, false),
                Spin::Beta => (false, true),
                Spin::Both => (true, true),
            };
            SCFExcitation {
                alpha: alpha.then_some(pair),
                beta: beta.then_some(pair),
            }
        });

    StateRecipe {
        label,
        spin_bias,
        spatial_bias,
        scfexcitation,
        mom,
        partner,
        noci,
        holomorphic,
    }
}

/// Read molecular options from Lua table.
/// # Arguments:
/// - `mol_tbl`: Lua mol table.
/// # Returns:
/// - `MolOptions`: Parsed molecular options.
fn read_mol(mol_tbl: Table) -> MolOptions {
    // Read required basis/unit fields and normalise scalar or tabulated geometry parameters.
    let basis: String = mol_tbl.get("basis").unwrap();
    let unit: String = mol_tbl.get("unit").unwrap();
    let r_val: Value = mol_tbl.get("r").unwrap();
    let mut r_list: Vec<f64> = Vec::new();
    match r_val {
        Value::Number(x) => r_list.push(x),
        Value::Table(t) => {
            for item in t.sequence_values::<f64>() {
                let r = item.unwrap();
                r_list.push(r);
            }
        }
        _ => {
            eprintln!("Number or table required by mol.r");
            std::process::exit(1);
        }
    }

    // Expand either one static atom list or a Lua geometry function over every r value.
    let atoms_val: Value = mol_tbl.get("atoms").unwrap();
    let geoms: Vec<Vec<String>> = match atoms_val {
        Value::Table(t) => {
            let static_atoms = t
                .sequence_values::<String>()
                .map(|x| x.unwrap())
                .collect::<Vec<_>>();
            vec![static_atoms; r_list.len()]
        }
        Value::Function(f) => {
            let mut out = Vec::with_capacity(r_list.len());
            for &r in &r_list {
                let tbl: Table = f.call(r).unwrap();
                let atoms = tbl
                    .sequence_values::<String>()
                    .map(|x| x.unwrap())
                    .collect::<Vec<_>>();
                out.push(atoms);
            }
            out
        }
        _ => {
            eprintln!("Table or function required by mol.atoms");
            std::process::exit(1);
        }
    };

    // Return geometry parameters and atom lists with matching outer lengths.
    MolOptions {
        basis,
        unit,
        r_list,
        geoms,
    }
}

/// Read SCF options from optional Lua table.
/// # Arguments:
/// - `scf_tbl`: Optional Lua scf table.
/// # Returns:
/// - `SCFInfo`: Parsed SCF options.
fn read_scf(scf_tbl: Option<Table>) -> SCFInfo {
    if let Some(scf_tbl) = scf_tbl {
        let defaults = SCFInfo::default();
        let diis_defaults = DiisOptions::default();
        let diis_tbl: Option<Table> = scf_tbl.get::<_, Option<Table>>("diis").unwrap_or(None);
        let diis = if let Some(diis_tbl) = diis_tbl {
            DiisOptions {
                space: diis_tbl.get("space").unwrap_or(diis_defaults.space),
            }
        } else {
            diis_defaults
        };
        SCFInfo {
            max_cycle: scf_tbl.get("max_cycle").unwrap_or(defaults.max_cycle),
            e_tol: scf_tbl.get("e_tol").unwrap_or(defaults.e_tol),
            fds_sdf_tol: scf_tbl.get("fds_sdf_tol").unwrap_or(defaults.fds_sdf_tol),
            d_tol: scf_tbl.get("d_tol").unwrap_or(defaults.d_tol),
            diis,
            imom: scf_tbl.get("imom").unwrap_or(defaults.imom),
        }
    } else {
        SCFInfo::default()
    }
}

/// Read write options from optional Lua table.
/// # Arguments:
/// - `write_tbl`: Optional Lua write table.
/// # Returns:
/// - `WriteOptions`: Parsed write options.
fn read_write(write_tbl: Option<Table>) -> WriteOptions {
    if let Some(write_tbl) = write_tbl {
        let defaults = WriteOptions::default();

        // Check the bounded verbosity setting, then inherit defaults for
        // every other omitted write option.
        let verbose = match write_tbl.get::<_, Value>("verbose").unwrap_or(Value::Nil) {
            Value::Nil => defaults.verbose,
            Value::Integer(v) if (0..=2).contains(&v) => v as u8,
            _ => {
                eprintln!("write.verbose must be 0, 1, or 2");
                std::process::exit(1);
            }
        };
        // Check the matrix file format.
        let matrix_format = match write_tbl
            .get::<_, Option<String>>("matrix_format")
            .unwrap_or(None)
            .as_deref()
        {
            None => defaults.matrix_format,
            Some("text") => MatrixFormat::Text,
            Some("npy") => MatrixFormat::Npy,
            Some(other) => {
                eprintln!("write.matrix_format must be \"text\" or \"npy\", not \"{other}\"");
                std::process::exit(1);
            }
        };

        WriteOptions {
            verbose,
            write_deterministic_coeffs: write_tbl
                .get("write_deterministic_coeffs")
                .unwrap_or(defaults.write_deterministic_coeffs),
            write_orbitals: write_tbl
                .get("write_orbitals")
                .unwrap_or(defaults.write_orbitals),
            write_excitation_hist: write_tbl
                .get("write_excitation_hist")
                .unwrap_or(defaults.write_excitation_hist),
            write_matrices: write_tbl
                .get("write_matrices")
                .unwrap_or(defaults.write_matrices),
            matrix_format,
            write_dir: write_tbl.get("write_dir").unwrap_or(defaults.write_dir),
            write_restart: write_tbl
                .get("write_restart")
                .unwrap_or(defaults.write_restart),
            write_restart_interval: write_tbl
                .get("write_restart_interval")
                .unwrap_or(defaults.write_restart_interval),
            read_restart: write_tbl
                .get("read_restart")
                .unwrap_or(defaults.read_restart),
        }
    } else {
        WriteOptions::default()
    }
}

/// Read state search options from Lua table.
/// # Arguments:
/// - `state_tbl`: Lua states table.
/// # Returns:
/// - `StateType`: Parsed state search options.
fn read_states(state_tbl: Table) -> StateType {
    // Read mutually exclusive MOM and metadynamics state-search configurations.
    let mom_tbl: Option<Table> = state_tbl.get::<_, Option<Table>>("mom").unwrap_or(None);
    let meta_tbl: Option<Table> = state_tbl
        .get::<_, Option<Table>>("metadynamics")
        .unwrap_or(None);

    match (mom_tbl, meta_tbl) {
        (Some(_), Some(_)) => {
            eprintln!("Cannot use MOM and SCF metadynamics simultaneously.");
            std::process::exit(1);
        }
        (Some(mom_tbl), None) => {
            // Preserve Lua recipe order while applying the shared recipe parser.
            let mut recipes: Vec<StateRecipe> = Vec::new();
            for st in mom_tbl.sequence_values::<rlua::Table>() {
                let t = st.unwrap();
                recipes.push(read_state_recipe(t));
            }
            StateType::Mom(recipes)
        }
        (None, Some(meta_tbl)) => {
            // Resolve metadynamics controls and synthesize stable labels for generated states.
            let defaults = Metadynamics::default();
            let nstates_rhf: usize = meta_tbl.get("nstates_rhf").unwrap_or(defaults.nstates_rhf);
            let nstates_uhf: usize = meta_tbl.get("nstates_uhf").unwrap_or(defaults.nstates_uhf);
            let spinpol: f64 = meta_tbl.get("spinpol").unwrap_or(defaults.spinpol);
            let spatialpol: f64 = meta_tbl.get("spatialpol").unwrap_or(defaults.spatialpol);
            let lambda: f64 = meta_tbl.get("lambda").unwrap_or(defaults.lambda);
            let max_attempts: usize = meta_tbl
                .get("max_attempts")
                .unwrap_or(defaults.max_attempts);

            let labels_rhf = (1..=nstates_rhf)
                .map(|k| format!("RHF M {}", k))
                .collect::<Vec<_>>();
            let labels_uhf = (1..=nstates_uhf)
                .map(|k| {
                    let pair = k.div_ceil(2);
                    let ab = if (k % 2) == 1 { "A" } else { "B" };
                    format!("UHF M {} {}", pair, ab)
                })
                .collect::<Vec<_>>();
            let spatial_patterns_rhf = vec![None; nstates_rhf];
            let spin_patterns_uhf = vec![None; nstates_uhf];

            // Initialise pattern slots for later metadynamics search updates.
            StateType::Metadynamics(Metadynamics {
                nstates_rhf,
                nstates_uhf,
                spinpol,
                spatialpol,
                lambda,
                labels_rhf,
                labels_uhf,
                spatial_patterns_rhf,
                spin_patterns_uhf,
                max_attempts,
            })
        }
        (None, None) => {
            eprintln!("Must use either MOM or SCF metadynamics to locate SCF solutions");
            std::process::exit(1);
        }
    }
}

/// Read deterministic options from optional Lua table.
/// # Arguments:
/// - `det_tbl`: Optional Lua det table.
/// # Returns:
/// - `Option<DeterministicOptions>`: Parsed deterministic options.
fn read_det(det_tbl: Option<Table>) -> Option<DeterministicOptions> {
    det_tbl.map(|det_tbl| {
        let defaults = DeterministicOptions::default();

        // Validate positive projector and canonical-subspace parameters before
        // copying the remaining optional settings from Lua.
        let projector_eps = det_tbl
            .get("projector_eps")
            .unwrap_or(defaults.projector_eps);
        if !projector_eps.is_finite() || projector_eps <= 0.0 {
            eprintln!("det.projector_eps must be finite and positive");
            std::process::exit(1);
        }
        let canonical_states_n = det_tbl
            .get("canonical_states_n")
            .unwrap_or(defaults.canonical_states_n);
        if canonical_states_n == 0 {
            eprintln!("det.canonical_states_n must be positive");
            std::process::exit(1);
        }
        let canonical_terms_m = det_tbl
            .get("canonical_terms_m")
            .unwrap_or(defaults.canonical_terms_m);
        if canonical_terms_m == 0 {
            eprintln!("det.canonical_terms_m must be positive");
            std::process::exit(1);
        }
        DeterministicOptions {
            max_steps: det_tbl.get("max_steps").unwrap_or(defaults.max_steps),
            dynamic_shift: det_tbl
                .get("dynamic_shift")
                .unwrap_or(defaults.dynamic_shift),
            dynamic_shift_alpha: det_tbl
                .get("dynamic_shift_alpha")
                .unwrap_or(defaults.dynamic_shift_alpha),
            e_tol: det_tbl.get("e_tol").unwrap_or(defaults.e_tol),
            projector_eps,
            canonical_states_n,
            canonical_terms_m,
        }
    })
}

/// Read site-specific FRI policies from `qmc.fri`.
/// Population sampling and spawning accept only fixed cutoffs. Physical pre-overlap and
/// Range-propagator shift-tangent vectors accept only per-MPI-rank target NNZ values.
/// # Arguments:
/// - `qmc_tbl`: Lua `qmc` table containing the optional `fri` table.
/// # Returns:
/// - `Result<FriOptions, String>`: Validated FRI configuration or a clear schema error.
/// # Errors
/// - Returns an error for unsupported legacy fields, invalid FRI settings, or Lua table access failures.
fn read_fri(qmc_tbl: &Table<'_>) -> std::result::Result<FriOptions, String> {
    // Reject legacy root-level cutoffs before reading site-specific policies.
    for legacy in [
        "sampling_cutoff",
        "sampling_cutoff1",
        "sampling_cutoff2",
        "spawn_cutoff",
    ] {
        if qmc_tbl
            .contains_key(legacy)
            .map_err(|err| err.to_string())?
        {
            return Err(format!(
                "qmc.{legacy} is unsupported; configure the site-specific qmc.fri table"
            ));
        }
    }

    // The two cycle-local sites use fixed-cutoff FRI, while report-level Delta and B use
    // adaptive cutoffs selected from `M(c) = \sum_i min(1, |x_i|/c)`.
    let defaults = FriOptions::default();
    let Some(fri_tbl) = qmc_tbl
        .get::<_, Option<Table>>("fri")
        .map_err(|_| "qmc.fri must be a table".to_string())?
    else {
        return Ok(defaults);
    };

    // Validate fixed cutoffs for cycle-local population sampling and spawning.
    let population_tbl = fri_tbl
        .get::<_, Option<Table>>("population")
        .map_err(|_| "qmc.fri.population must be a table".to_string())?;
    let population_cutoff = if let Some(table) = population_tbl {
        if table
            .contains_key("target_nnz")
            .map_err(|err| err.to_string())?
        {
            return Err(
                "qmc.fri.population supports only the fixed-cutoff field 'cutoff'".to_string(),
            );
        }
        table
            .get::<_, Option<f64>>("cutoff")
            .map_err(|_| "qmc.fri.population.cutoff must be a number".to_string())?
            .unwrap_or(defaults.population_cutoff)
    } else {
        defaults.population_cutoff
    };
    if !population_cutoff.is_finite() || population_cutoff < 0.0 {
        return Err("qmc.fri.population.cutoff must be finite and non-negative".to_string());
    }

    let spawn_tbl = fri_tbl
        .get::<_, Option<Table>>("spawn")
        .map_err(|_| "qmc.fri.spawn must be a table".to_string())?;
    let spawn_cutoff = if let Some(table) = spawn_tbl {
        if table
            .contains_key("target_nnz")
            .map_err(|err| err.to_string())?
        {
            return Err("qmc.fri.spawn supports only the fixed-cutoff field 'cutoff'".to_string());
        }
        table
            .get::<_, Option<f64>>("cutoff")
            .map_err(|_| "qmc.fri.spawn.cutoff must be a number".to_string())?
            .unwrap_or(defaults.spawn_cutoff)
    } else {
        defaults.spawn_cutoff
    };
    if !spawn_cutoff.is_finite() || spawn_cutoff < 0.0 {
        return Err("qmc.fri.spawn.cutoff must be finite and non-negative".to_string());
    }

    // Validate per-rank target sizes for the two adaptive compression sites.
    let pre_overlap_tbl = fri_tbl
        .get::<_, Option<Table>>("pre_overlap")
        .map_err(|_| "qmc.fri.pre_overlap must be a table".to_string())?;
    let pre_overlap_target_nnz = if let Some(table) = pre_overlap_tbl {
        if table
            .contains_key("cutoff")
            .map_err(|err| err.to_string())?
        {
            return Err(
                "qmc.fri.pre_overlap supports only the per-rank field 'target_nnz'".to_string(),
            );
        }
        table
            .get::<_, Option<usize>>("target_nnz")
            .map_err(|_| "qmc.fri.pre_overlap.target_nnz must be an integer".to_string())?
            .unwrap_or(defaults.pre_overlap_target_nnz)
    } else {
        defaults.pre_overlap_target_nnz
    };
    if pre_overlap_target_nnz == 0 {
        return Err("qmc.fri.pre_overlap.target_nnz must be positive".to_string());
    }

    let shift_tangent_tbl = fri_tbl
        .get::<_, Option<Table>>("shift_tangent")
        .map_err(|_| "qmc.fri.shift_tangent must be a table".to_string())?;
    let shift_tangent_target_nnz = if let Some(table) = shift_tangent_tbl {
        if table
            .contains_key("cutoff")
            .map_err(|err| err.to_string())?
        {
            return Err(
                "qmc.fri.shift_tangent supports only the per-rank field 'target_nnz'".to_string(),
            );
        }
        table
            .get::<_, Option<usize>>("target_nnz")
            .map_err(|_| "qmc.fri.shift_tangent.target_nnz must be an integer".to_string())?
            .unwrap_or(defaults.shift_tangent_target_nnz)
    } else {
        defaults.shift_tangent_target_nnz
    };
    if shift_tangent_target_nnz == 0 {
        return Err("qmc.fri.shift_tangent.target_nnz must be positive".to_string());
    }

    // Preserve the validated policy in site order.
    Ok(FriOptions {
        population_cutoff,
        spawn_cutoff,
        pre_overlap_target_nnz,
        shift_tangent_target_nnz,
    })
}

/// Read QMC options from optional Lua table.
/// # Arguments:
/// - `qmc_tbl`: Optional Lua qmc table.
/// - `propagator`: Parsed propagator, used to choose range-propagator defaults.
/// # Returns:
/// - `Option<QMCOptions>`: Parsed QMC options.
fn read_qmc(
    qmc_tbl: Option<Table>,
    propagator: Option<Propagator>,
) -> Option<QMCOptions> {
    qmc_tbl.map(|qmc_tbl| {
        let defaults = QMCOptions::default();

        let fri = read_fri(&qmc_tbl).unwrap_or_else(|message| {
            eprintln!("{message}");
            std::process::exit(1);
        });

        let s_apply = matches!(propagator, Some(Propagator::SApply));
        let b_apply = matches!(propagator, Some(Propagator::BApply));

        // Reuse SApply overlap information rather than defaulting to uniform proposals.
        let default_excitation_gen = if s_apply {
            ExcitationGen::OverlapWeighted
        } else {
            defaults.excitation_gen
        };

        let excitation_gen_str: String =
            qmc_tbl
                .get("excitation_gen")
                .unwrap_or_else(|_| match default_excitation_gen {
                    ExcitationGen::Uniform => "uniform".to_string(),
                    ExcitationGen::HeatBath => "heat-bath".to_string(),
                    ExcitationGen::ApproximateHeatBath => "approximate-heat-bath".to_string(),
                    ExcitationGen::OverlapWeighted => "overlap-weighted".to_string(),
                    ExcitationGen::Pchb => "pchb".to_string(),
                });

        let excitation_gen: ExcitationGen = excitation_gen_str.parse().unwrap_or_else(|msg| {
            eprintln!("{msg}");
            std::process::exit(1);
        });

        // SApply requires the realised overlap on every sampled tangent path.
        if s_apply
            && !matches!(
                excitation_gen,
                ExcitationGen::Uniform | ExcitationGen::OverlapWeighted
            )
        {
            eprintln!(
                "SApply supports excitation_gen = \"uniform\" or \"overlap-weighted\""
            );
            std::process::exit(1);
        }

        // BApply samples parent-orthogonal connections uniformly or by precomputed heat bath.
        if b_apply
            && !matches!(
                excitation_gen,
                ExcitationGen::Uniform | ExcitationGen::Pchb
            )
        {
            eprintln!("BApply supports excitation_gen = \"uniform\" or \"pchb\"");
            std::process::exit(1);
        }

        // PCHB tables are defined only for BApply's parent-orthogonal connections.
        if !b_apply && excitation_gen == ExcitationGen::Pchb {
            eprintln!("excitation_gen = \"pchb\" is supported only by the BApply propagator");
            std::process::exit(1);
        }

        // Resolve storage choices for factorised QMC operator applications.
        let factor_tables = read_snoci_storage(
            "qmc.factor_tables",
            qmc_tbl.get::<_, Value>("factor_tables"),
            defaults.factor_tables,
        );

        let sapply_factor_tables = read_snoci_storage(
            "qmc.sapply_factor_tables",
            qmc_tbl.get::<_, Value>("sapply_factor_tables"),
            factor_tables,
        );

        let bapply_factor_tables = read_snoci_storage(
            "qmc.bapply_factor_tables",
            qmc_tbl.get::<_, Value>("bapply_factor_tables"),
            factor_tables,
        );

        if matches!(sapply_factor_tables, SNOCIStorage::None)
            && excitation_gen == ExcitationGen::OverlapWeighted
        {
            eprintln!(
                "qmc.sapply_factor_tables must be 'ram' or 'disk' with excitation_gen = \"overlap-weighted\""
            );
            std::process::exit(1);
        }

        // SApply defaults to an equal overlap/uniform mixture; validate any supplied weight.
        let default_overlap_weight =
            if s_apply && excitation_gen == ExcitationGen::OverlapWeighted {
                0.5
            } else {
                defaults.overlap_weight
            };
        let overlap_weight = qmc_tbl
            .get("overlap_weight")
            .unwrap_or(default_overlap_weight);

        if !overlap_weight.is_finite() || !(0.0..1.0).contains(&overlap_weight) {
            eprintln!("qmc.overlap_weight must satisfy 0.0 <= overlap_weight < 1.0");
            std::process::exit(1);
        }

        let optimise_overlap_weight = qmc_tbl
            .get("optimise_overlap_weight")
            .unwrap_or(defaults.optimise_overlap_weight);

        if optimise_overlap_weight && excitation_gen != ExcitationGen::OverlapWeighted {
            eprintln!("qmc.optimise_overlap_weight requires excitation_gen = \"overlap-weighted\"");
            std::process::exit(1);
        }

        // Validate population-control parameters against the selected propagator.
        let population_restoring = qmc_tbl
            .get("population_restoring")
            .unwrap_or(defaults.population_restoring);

        if !population_restoring.is_finite() || !(0.0..1.0).contains(&population_restoring) {
            eprintln!(
                "qmc.population_restoring must satisfy 0.0 <= population_restoring < 1.0"
            );
            std::process::exit(1);
        }

        // `None` is resolved from the actual number of references after basis construction.
        let n_projected = qmc_tbl
            .get::<_, Option<usize>>("n_projected")
            .unwrap_or(defaults.n_projected);

        if matches!(n_projected, Some(0)) {
            eprintln!("qmc.n_projected must be positive");
            std::process::exit(1);
        }

        QMCOptions {
            initial_population: qmc_tbl
                .get("initial_population")
                .unwrap_or(defaults.initial_population),
            target_population: qmc_tbl
                .get("target_population")
                .unwrap_or(defaults.target_population),
            n_projected,
            initial_shift: read_initial_shift(
                qmc_tbl.get::<_, Value>("initial_shift"),
                defaults.initial_shift,
            ),
            shift_damping: qmc_tbl
                .get("shift_damping")
                .unwrap_or(defaults.shift_damping),
            population_restoring,
            ncycles: qmc_tbl.get("ncycles").unwrap_or(defaults.ncycles),
            nreports: qmc_tbl.get("nreports").unwrap_or(defaults.nreports),
            excitation_gen,
            factor_tables,
            sapply_factor_tables,
            bapply_factor_tables,
            overlap_weight,
            optimise_overlap_weight,
            seed: qmc_tbl.get("seed").unwrap_or(defaults.seed),
            fri,
        }
    })
}

/// Read SNOCI options from optional Lua table.
/// # Arguments:
/// - `snoci_tbl`: Optional Lua snoci table.
/// # Returns:
/// - `Option<SNOCIOptions>`: Parsed SNOCI options.
fn read_snoci(snoci_tbl: Option<Table>) -> Option<SNOCIOptions> {
    snoci_tbl.map(|snoci_tbl| {
        let defaults = SNOCIOptions::default();
        // Storage of the projected operator, then the nested GMRES settings.
        let full_m = read_snoci_storage(
            "snoci.full_m",
            snoci_tbl.get::<_, Value>("full_m"),
            defaults.full_m,
        );
        let factor_tables = read_snoci_storage(
            "snoci.factor_tables",
            snoci_tbl.get::<_, Value>("factor_tables"),
            defaults.factor_tables,
        );
        let gmres_tbl: Option<Table> = snoci_tbl.get::<_, Option<Table>>("gmres").unwrap_or(None);
        let gmres = read_gmres(gmres_tbl.as_ref(), GMRESOptions::default());

        // Validate the preconditioner name before assembling the final options.
        let preconditioner_str: String = snoci_tbl
            .get("preconditioner")
            .unwrap_or_else(|_| defaults.preconditioner.as_str().to_string());

        let preconditioner: SNOCIPreconditioner =
            preconditioner_str.parse().unwrap_or_else(|msg| {
                eprintln!("{msg}");
                std::process::exit(1);
            });

        let chebyshev_order = match snoci_tbl.get::<_, Value>("chebyshev_order") {
            Ok(Value::Nil) => defaults.chebyshev_order,
            Ok(Value::Integer(m)) if m > 0 => m as usize,
            _ => {
                eprintln!("snoci.chebyshev_order must be a positive integer");
                std::process::exit(1);
            }
        };

        let imag_shifts: Vec<f64> = snoci_tbl
            .get::<_, Option<Table>>("imag_shift")
            .unwrap_or(None)
            .map(|t| {
                t.sequence_values::<f64>()
                    .map(|x| x.unwrap())
                    .collect::<Vec<_>>()
            })
            .unwrap_or(defaults.imag_shifts.clone());

        // Each listed NOCI state receives its own state-specific NOCI-PT2 correction.
        let roots: Vec<usize> = snoci_tbl
            .get::<_, Option<Table>>("roots")
            .unwrap_or(None)
            .map(|t| {
                t.sequence_values::<usize>()
                    .map(|x| {
                        x.unwrap_or_else(|_| {
                            eprintln!("snoci.roots entries must be non-negative integers");
                            std::process::exit(1);
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or(defaults.roots.clone());

        if roots.is_empty() {
            eprintln!("snoci.roots must list at least one NOCI state");
            std::process::exit(1);
        }

        let follow = snoci_tbl
            .get::<_, Option<bool>>("follow")
            .unwrap_or(None)
            .unwrap_or(defaults.follow);

        SNOCIOptions {
            sigma: snoci_tbl.get("sigma").unwrap_or(defaults.sigma),
            tol: snoci_tbl.get("tol").unwrap_or(defaults.tol),
            imag_shifts,
            roots,
            follow,
            max_iter: snoci_tbl.get("max_iter").unwrap_or(defaults.max_iter),
            max_add: snoci_tbl.get("max_add").unwrap_or(defaults.max_add),
            growth: snoci_tbl.get("growth").unwrap_or(defaults.growth),
            max_dim: snoci_tbl.get("max_dim").unwrap_or(defaults.max_dim),
            preconditioner,
            chebyshev_order,
            gmres,
            full_m,
            factor_tables,
        }
    })
}

/// Read ResHF options from optional Lua table. The number of determinants must be positive, the
/// weights must be non-empty, numeric, non-negative and sum to one, and the cutoff must be
/// positive.
/// # Arguments:
/// - `reshf_tbl`: Optional Lua reshf table.
/// - `excited`: Whether an `excit` table was given.
/// # Returns:
/// - `Option<ResHFOptions>`: Parsed ResHF options.
fn read_reshf(
    reshf_tbl: Option<Table>,
    excited: bool,
) -> Option<ResHFOptions> {
    reshf_tbl.map(|reshf_tbl| {
        let defaults = ResHFOptions::default();
        let n: usize = reshf_tbl.get("n").unwrap_or(defaults.n);
        let weights: Vec<f64> = reshf_tbl
            .get::<_, Option<Table>>("weights")
            .unwrap_or(None)
            .map(|t| {
                t.sequence_values::<f64>()
                    .map(|x| {
                        x.unwrap_or_else(|_| {
                            eprintln!("reshf.weights entries must be numbers");
                            std::process::exit(1);
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or(defaults.weights);
        let cutoff: f64 = reshf_tbl.get("cutoff").unwrap_or(defaults.cutoff);

        // Validate the number of determinants, the state average and the floor.
        if n == 0 {
            eprintln!("reshf.n must be positive");
            std::process::exit(1);
        }
        let total: f64 = weights.iter().sum();
        if weights.is_empty() || weights.iter().any(|&w| w < 0.0) || (total - 1.0).abs() > 1e-12 {
            eprintln!("reshf.weights must be non-empty, non-negative and sum to 1, not {total}");
            std::process::exit(1);
        }
        if cutoff.is_nan() || cutoff <= 0.0 {
            eprintln!("reshf.cutoff must be positive");
            std::process::exit(1);
        }

        ResHFOptions {
            n,
            excited,
            weights,
            cutoff,
        }
    })
}

/// Read GNOCCMC options from optional Lua table.
/// # Arguments:
/// - `gnoccmc_tbl`: Optional Lua gnoccmc table.
/// # Returns:
/// - `Option<GNOCCMCOptions>`: Parsed GNOCCMC options.
fn read_gnoccmc(gnoccmc_tbl: Option<Table>) -> Option<GNOCCMCOptions> {
    gnoccmc_tbl.map(|t| {
        let defaults = GNOCCMCOptions::default();

        // Validate the Newton solver and preconditioner names before assembling the options.
        let newton_str: String = t
            .get("newton")
            .unwrap_or_else(|_| defaults.newton.as_str().to_string());
        let newton: NOCCNewton = newton_str.parse().unwrap_or_else(|msg| {
            eprintln!("{msg}");
            std::process::exit(1);
        });
        let preconditioner_str: String = t
            .get("preconditioner")
            .unwrap_or_else(|_| defaults.preconditioner.as_str().to_string());
        let preconditioner: NOCCPreconditioner = preconditioner_str.parse().unwrap_or_else(|msg| {
            eprintln!("{msg}");
            std::process::exit(1);
        });

        GNOCCMCOptions {
            active_space_tol: t
                .get("active_space_tol")
                .unwrap_or(defaults.active_space_tol),
            max_cumulant: t.get("max_cumulant").unwrap_or(defaults.max_cumulant),
            fois_tol: t.get("fois_tol").unwrap_or(defaults.fois_tol),
            max_macro: t.get("max_macro").unwrap_or(defaults.max_macro),
            residual_tol: t.get("residual_tol").unwrap_or(defaults.residual_tol),
            level_shift: t.get("level_shift").unwrap_or(defaults.level_shift),
            // A missing key reads as `nil`, which a plain `bool` would take as `false`.
            holomorphic: t
                .get::<_, Option<bool>>("holomorphic")
                .ok()
                .flatten()
                .unwrap_or(defaults.holomorphic),
            newton,
            preconditioner,
            gmres: read_gmres(
                t.get::<_, Option<Table>>("gmres").ok().flatten().as_ref(),
                defaults.gmres,
            ),
        }
    })
}

/// Read JM-NOCCMC options from optional Lua table. As for NOCIQMC, nested `det` and `qmc` tables
/// select deterministic and stochastic propagation, and both may be present.
/// # Arguments:
/// - `jmnoccmc_tbl`: Optional Lua jmnoccmc table.
/// # Returns:
/// - `Option<JMNOCCMCOptions>`: Parsed JM-NOCCMC options.
fn read_jmnoccmc(jmnoccmc_tbl: Option<Table>) -> Option<JMNOCCMCOptions> {
    jmnoccmc_tbl.map(|t| {
        let defaults = JMNOCCMCOptions::default();

        // The single-reference terms need the expansion up to two ranks above the clusters.
        let cluster_rank: usize = t.get("cluster_rank").unwrap_or(defaults.cluster_rank);
        let expansion_rank = t.get::<_, Option<usize>>("expansion_rank").ok().flatten();
        if let Some(rank) = expansion_rank
            && rank < cluster_rank + 2
        {
            eprintln!(
                "jmnoccmc.expansion_rank = {rank} is below cluster_rank + 2 = {}",
                cluster_rank + 2
            );
            std::process::exit(1);
        }

        // Stochastic propagation samples connections uniformly.
        let qmc_tbl = t.get::<_, Option<Table>>("qmc").ok().flatten();
        let memory_effective = qmc_tbl
            .as_ref()
            .and_then(|q| q.get("memory_effective").ok())
            .unwrap_or(defaults.memory_effective);
        if memory_effective < 1.0 {
            eprintln!(
                "jmnoccmc.qmc.memory_effective = {memory_effective} must be at least one report \
                 block"
            );
            std::process::exit(1);
        }
        let qmc = read_qmc(qmc_tbl, None);
        if let Some(qmc) = qmc.as_ref()
            && qmc.excitation_gen != ExcitationGen::Uniform
        {
            eprintln!("jmnoccmc.qmc supports excitation_gen = \"uniform\" only");
            std::process::exit(1);
        }

        // Only reference-determinant trials give the JM-NOCCMC energy, since `H^e = S^eG` holds on
        // the reference rows but the invariance residuals do not vanish on excited determinants.
        if qmc.as_ref().is_some_and(|qmc| qmc.n_projected.is_some()) {
            eprintln!("jmnoccmc.qmc projects onto the reference NOCI trial only; omit n_projected");
            std::process::exit(1);
        }

        JMNOCCMCOptions {
            cluster_rank,
            expansion_rank,
            dt: t.get("dt").unwrap_or(defaults.dt),
            det: read_jm_det(t.get::<_, Option<Table>>("det").ok().flatten()),
            qmc,
            memory_effective,
        }
    })
}

/// Read deterministic JM-NOCCMC options from the optional nested `jmnoccmc.det` table.
/// # Arguments:
/// - `det_tbl`: Optional Lua jmnoccmc.det table.
/// # Returns:
/// - `Option<JMDeterministicOptions>`: Parsed deterministic JM-NOCCMC options.
fn read_jm_det(det_tbl: Option<Table>) -> Option<JMDeterministicOptions> {
    det_tbl.map(|t| {
        let defaults = JMDeterministicOptions::default();
        JMDeterministicOptions {
            max_steps: t.get("max_steps").unwrap_or(defaults.max_steps),
            residual_tol: t.get("residual_tol").unwrap_or(defaults.residual_tol),
            e_tol: t.get("e_tol").unwrap_or(defaults.e_tol),
            dynamic_shift: t
                .get::<_, Option<bool>>("dynamic_shift")
                .ok()
                .flatten()
                .unwrap_or(defaults.dynamic_shift),
            dynamic_shift_alpha: t
                .get("dynamic_shift_alpha")
                .unwrap_or(defaults.dynamic_shift_alpha),
            diagnostics: t
                .get::<_, Option<bool>>("diagnostics")
                .ok()
                .flatten()
                .unwrap_or(defaults.diagnostics),
            null_eps: t.get("null_eps").unwrap_or(defaults.null_eps),
            null_n: t.get("null_n").unwrap_or(defaults.null_n),
        }
    })
}

/// Read GMRES options from an optional nested Lua table, keeping the given defaults for missing
/// keys.
/// # Arguments:
/// - `gmres_tbl`: Optional Lua gmres table.
/// - `defaults`: Method-specific default GMRES options.
/// # Returns:
/// - `GMRESOptions`: Parsed GMRES options.
fn read_gmres(
    gmres_tbl: Option<&Table>,
    defaults: GMRESOptions,
) -> GMRESOptions {
    match gmres_tbl {
        Some(t) => GMRESOptions {
            max_iter: t.get("max_iter").unwrap_or(defaults.max_iter),
            restart: t.get("restart").unwrap_or(defaults.restart),
            res_tol: t.get("res_tol").unwrap_or(defaults.res_tol),
        },
        None => defaults,
    }
}

/// Read excitation options from optional Lua table.
/// # Arguments:
/// - `excit_tbl`: Optional Lua excit table.
/// # Returns:
/// - `ExcitationOptions`: Parsed excitation options.
fn read_excit(excit_tbl: Option<Table>) -> ExcitationOptions {
    if let Some(excit_tbl) = excit_tbl {
        let defaults = ExcitationOptions::default();

        // Read an explicit order list separately from the `all` shortcut so
        // their incompatible combination can be rejected below.
        let orders: Option<Vec<usize>> = match excit_tbl.get::<_, Value>("orders") {
            Ok(Value::Nil) => None,
            Ok(_) => Some(excit_tbl.get("orders").unwrap_or_else(|msg| {
                eprintln!("{msg}");
                std::process::exit(1);
            })),
            Err(msg) => {
                eprintln!("{msg}");
                std::process::exit(1);
            }
        };

        let all: bool = match excit_tbl.get::<_, Value>("all") {
            Ok(Value::Nil) => defaults.all,
            Ok(_) => excit_tbl.get("all").unwrap_or_else(|msg| {
                eprintln!("{msg}");
                std::process::exit(1);
            }),
            Err(msg) => {
                eprintln!("{msg}");
                std::process::exit(1);
            }
        };

        // `all` and an explicit order list select incompatible excitation sets.
        if all && orders.is_some() {
            eprintln!("Cannot specify both excit.orders and excit.all = true");
            std::process::exit(1);
        }

        ExcitationOptions {
            orders: if all {
                Vec::new()
            } else {
                orders.unwrap_or(defaults.orders)
            },
            all,
        }
    } else {
        ExcitationOptions::default()
    }
}

/// Read propagation options from optional Lua table.
/// # Arguments:
/// - `prop_tbl`: Optional Lua prop table.
/// # Returns:
/// - `Option<PropagationOptions>`: Parsed propagation options.
fn read_prop(prop_tbl: Option<Table>) -> Option<PropagationOptions> {
    prop_tbl.map(|prop_tbl| {
        let defaults = PropagationOptions::default();

        let propagator_str: String = prop_tbl
            .get("propagator")
            .unwrap_or_else(|_| defaults.propagator.as_str().to_string());
        let propagator: Propagator = propagator_str.parse().unwrap_or_else(|msg| {
            eprintln!("{msg}");
            std::process::exit(1);
        });
        PropagationOptions {
            dt: prop_tbl.get("dt").unwrap_or(defaults.dt),
            propagator,
        }
    })
}

/// Read Wick's theorem options from optional Lua table.
/// # Arguments:
/// - `wicks_tbl`: Optional Lua wicks table.
/// # Returns:
/// - `WicksOptions`: Parsed Wick's theorem options.
/// # Panics
/// - Panics if `wicks.storage` has an unsupported value or invalid Lua type.
fn read_wicks(wicks_tbl: Option<Table>) -> WicksOptions {
    if let Some(wicks_tbl) = wicks_tbl {
        let defaults = WicksOptions::default();
        let storage = match wicks_tbl.get::<_, Option<String>>("storage").unwrap() {
            Some(s) => match s.to_lowercase().as_str() {
                "ram" => WicksStorage::RAM,
                "disk" => WicksStorage::Disk,
                other => panic!("Unknown wicks.storage value: {other}. Use 'ram' or 'disk'."),
            },
            None => defaults.storage,
        };
        WicksOptions {
            compare: wicks_tbl.get("compare").unwrap_or(defaults.compare),
            enabled: wicks_tbl.get("enabled").unwrap_or(defaults.enabled),
            storage,
            cachedir: wicks_tbl.get("cachedir").unwrap_or(defaults.cachedir),
        }
    } else {
        WicksOptions::default()
    }
}

/// Read input parameters from lua file and assign to Input object.
/// # Arguments
/// - `path`: File path to input file.
/// # Returns:
/// - `Result<Input>`: Parsed input options.
/// # Errors
/// - Returns an error if the file cannot be read or the Lua script fails to execute.
pub fn load_input(path: impl AsRef<Path>) -> Result<Input> {
    let path = path.as_ref();
    let src = fs::read_to_string(path)
        .map_err(|source| Error::io("failed to read input", path, source))?;

    let lua = Lua::new();

    let ctx = lua;
    ctx.load(&src).exec()?;

    let globals = ctx.globals();

    let mol_tbl = required_table(&globals, "mol");
    let state_tbl = required_table(&globals, "states");

    let scf_tbl: Option<Table> = globals.get::<_, Option<Table>>("scf").unwrap_or(None);
    let write_tbl: Option<Table> = globals.get::<_, Option<Table>>("write").unwrap_or(None);
    let excit_tbl: Option<Table> = globals.get::<_, Option<Table>>("excit").unwrap_or(None);
    let prop_tbl: Option<Table> = globals.get::<_, Option<Table>>("prop").unwrap_or(None);
    let wicks_tbl: Option<Table> = globals.get::<_, Option<Table>>("wicks").unwrap_or(None);
    let det_tbl: Option<Table> = globals.get::<_, Option<Table>>("det").unwrap_or(None);
    let qmc_tbl: Option<Table> = globals.get::<_, Option<Table>>("qmc").unwrap_or(None);
    let snoci_tbl: Option<Table> = globals.get::<_, Option<Table>>("snoci").unwrap_or(None);
    let reshf_tbl: Option<Table> = globals.get::<_, Option<Table>>("reshf").unwrap_or(None);
    let gnoccmc_tbl: Option<Table> = globals.get::<_, Option<Table>>("gnoccmc").unwrap_or(None);
    let jmnoccmc_tbl: Option<Table> = globals.get::<_, Option<Table>>("jmnoccmc").unwrap_or(None);

    // QMC defaults depend on the propagator, so parse `prop -> qmc` rather than constructing the
    // two option structures independently.
    let prop = read_prop(prop_tbl);
    let qmc = read_qmc(qmc_tbl, prop.as_ref().map(|options| options.propagator));

    // Restarts are written at the end of a report, so the interval is a whole number of reports
    // of either stochastic method.
    let write = read_write(write_tbl);
    let jmnoccmc = read_jmnoccmc(jmnoccmc_tbl);
    let jmqmc = jmnoccmc.as_ref().and_then(|options| options.qmc.as_ref());
    for qmc in [qmc.as_ref(), jmqmc].into_iter().flatten() {
        if let Some(interval) = write.write_restart_interval
            && (interval == 0 || interval % qmc.ncycles != 0)
        {
            eprintln!("write_restart_interval must be a positive multiple of qmc.ncycles");
            std::process::exit(1);
        }
    }

    if snoci_tbl.is_some()
        && qmc.is_none()
        && jmqmc.is_none()
        && write.write_restart_interval == Some(0)
    {
        eprintln!("write_restart_interval must be a positive number of GMRES cycles");
        std::process::exit(1);
    }

    // ResHF optimises real SCF states only, so it cannot follow holomorphic recipes. It builds its
    // determinants from a single ground state.
    let states = read_states(state_tbl);
    let reshf = read_reshf(reshf_tbl, excit_tbl.is_some());
    if reshf.is_some()
        && matches!(&states, StateType::Mom(recipes) if recipes.iter().any(|r| r.holomorphic))
    {
        eprintln!("reshf cannot be combined with holomorphic state recipes");
        std::process::exit(1);
    }
    if reshf.is_some()
        && matches!(&states, StateType::Mom(recipes) if recipes.iter().filter(|r| r.noci).count() != 1)
    {
        eprintln!("reshf needs exactly one state with noci = true, its ground state");
        std::process::exit(1);
    }

    // An optimised excitation space is the whole NOCI basis, so no method may expand it again.
    if reshf.as_ref().is_some_and(|options| options.excited)
        && (det_tbl.is_some()
            || qmc.is_some()
            || snoci_tbl.is_some()
            || gnoccmc_tbl.is_some()
            || jmnoccmc.is_some())
    {
        eprintln!(
            "reshf with an excit table cannot be combined with det, qmc, snoci, gnoccmc or jmnoccmc"
        );
        std::process::exit(1);
    }

    let mol = read_mol(mol_tbl);
    if snoci_tbl.is_some()
        && qmc.is_none()
        && jmqmc.is_none()
        && mol.r_list.len() > 1
        && (write.read_restart.is_some() || write.write_restart_interval.is_some())
    {
        eprintln!("SNOCI restarts require a single geometry per input");
        std::process::exit(1);
    }

    Ok(Input {
        mol,
        scf: read_scf(scf_tbl),
        write,
        states,
        det: read_det(det_tbl),
        qmc,
        snoci: read_snoci(snoci_tbl),
        gnoccmc: read_gnoccmc(gnoccmc_tbl),
        jmnoccmc,
        excit: read_excit(excit_tbl),
        prop,
        wicks: read_wicks(wicks_tbl),
        reshf,
    })
}
