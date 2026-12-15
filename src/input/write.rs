// input/write.rs

/// File format of the Hamiltonian and overlap matrices written by `write_matrices`.
pub enum MatrixFormat {
    /// Plain text, one matrix row per line, written to `HAMI` and `OVLP`.
    Text,
    /// NumPy `.npy` binary, written to `HAMI.npy` and `OVLP.npy`.
    Npy,
}

pub struct WriteOptions {
    /// Output verbosity: 0 = minimal/results, 1 = normal progress/debug, 2 = raw numerical diagnostics.
    pub verbose: u8,
    /// Whether to write deterministic coefficients.
    pub write_deterministic_coeffs: bool,
    /// Whether to write orbital coefficients.
    pub write_orbitals: bool,
    /// Whether to write excitation history.
    pub write_excitation_hist: bool,
    /// Whether to write matrix data.
    pub write_matrices: bool,
    /// File format of the written matrices.
    pub matrix_format: MatrixFormat,
    /// Output directory.
    pub write_dir: String,
    /// Optional restart output path.
    pub write_restart: Option<String>,
    /// Stochastic iterations or completed GMRES cycles between restart writes.
    pub write_restart_interval: Option<usize>,
    /// Optional restart input path.
    pub read_restart: Option<String>,
}

impl Default for WriteOptions {
    /// Return default output options.
    /// # Returns:
    /// - `Self`: Output options with all optional writes disabled.
    fn default() -> Self {
        Self {
            verbose: 1,
            write_deterministic_coeffs: false,
            write_orbitals: false,
            write_excitation_hist: false,
            write_matrices: false,
            matrix_format: MatrixFormat::Text,
            write_dir: "data".to_string(),
            write_restart: None,
            write_restart_interval: None,
            read_restart: None,
        }
    }
}
