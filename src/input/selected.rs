// input/selected.rs

// Standard library imports.
use std::str::FromStr;

// Parent/sibling imports.
use super::gmres::GMRESOptions;

#[derive(Clone, Copy)]
pub enum SNOCIStorage {
    /// Do not store this object.
    None,
    /// Store this object in RAM.
    RAM,
    /// Store this object in a disk-backed memory map.
    Disk,
}

impl SNOCIStorage {
    /// Return SNOCI storage strategy as input string.
    /// # Arguments:
    /// - `self`: Storage strategy.
    /// # Returns:
    /// - `&'static str`: String representation used in input parsing and printing.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::RAM => "ram",
            Self::Disk => "disk",
        }
    }
}

impl FromStr for SNOCIStorage {
    type Err = String;

    /// Parse SNOCI storage strategy from input string.
    /// # Arguments:
    /// - `s`: String specifying SNOCI storage.
    /// # Returns:
    /// - `Result`: Parsed storage strategy if valid string, otherwise error message.
    /// # Errors
    /// - Returns an error if `s` does not name a supported storage strategy.
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "none" => Ok(Self::None),
            "ram" => Ok(Self::RAM),
            "disk" => Ok(Self::Disk),
            _ => Err(format!("invalid SNOCI storage: {s}")),
        }
    }
}

#[derive(Clone, Copy)]
pub enum SNOCIPreconditioner {
    /// Do not precondition the GMRES linear system.
    None,
    /// Apply the inverse diagonal of the projected NOCI-PT2 operator.
    Diag,
    /// Apply the diagonal plus rank-2 Woodbury projection correction.
    Woodbury,
    /// Follow the Fock-scaled Woodbury inverse with a wall-Chebyshev metric correction.
    WallChebyshev,
}

impl SNOCIPreconditioner {
    /// Return SNOCI preconditioner as input string.
    /// # Arguments:
    /// - `self`: Preconditioner selection.
    /// # Returns:
    /// - `&'static str`: String representation used in input parsing.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Diag => "diag",
            Self::Woodbury => "woodbury",
            Self::WallChebyshev => "wall-chebyshev",
        }
    }
}

impl FromStr for SNOCIPreconditioner {
    type Err = String;

    /// Parse SNOCI preconditioner from input string.
    /// # Arguments:
    /// - `s`: String specifying the SNOCI preconditioner.
    /// # Returns:
    /// - `Result`: Parsed preconditioner if valid string, otherwise error message.
    /// # Errors
    /// - Returns an error if `s` does not name a supported preconditioner.
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "none" => Ok(Self::None),
            "diag" => Ok(Self::Diag),
            "woodbury" => Ok(Self::Woodbury),
            "wall-chebyshev" => Ok(Self::WallChebyshev),
            _ => Err(format!("invalid SNOCI preconditioner: {s}")),
        }
    }
}

impl Default for SNOCIPreconditioner {
    /// Return default SNOCI preconditioner.
    /// # Returns:
    /// - `Self`: Default SNOCI preconditioner.
    fn default() -> Self {
        Self::Woodbury
    }
}

pub struct SNOCIOptions {
    /// Selection denominator shift.
    pub sigma: f64,
    /// Candidate residual tolerance.
    pub tol: f64,
    /// Imaginary shifts for complex SNOCI.
    pub imag_shifts: Vec<f64>,
    /// NOCI states to correct, counted from the lowest at zero. The first drives selection.
    pub roots: Vec<usize>,
    /// Whether later geometries and iterations correct the NOCI states overlapping most with
    /// those corrected before, rather than the same `roots` by energy order.
    pub follow: bool,
    /// Maximum SNOCI macro-iterations.
    pub max_iter: usize,
    /// Determinants added per iteration, unless `growth` asks for more.
    pub max_add: usize,
    /// Fraction of the selected space added per iteration, so that each iteration adds
    /// `\max(\text{max\_add}, \lceil \text{growth}\, N_{\text{sel}} \rceil)` determinants.
    pub growth: f64,
    /// Maximum adaptive-space dimension.
    pub max_dim: usize,
    /// Linear-solve preconditioner.
    pub preconditioner: SNOCIPreconditioner,
    /// Wall polynomial order `m`, requiring `m - 1` projected overlap products.
    pub chebyshev_order: usize,
    /// Inner GMRES options.
    pub gmres: GMRESOptions,
    /// Storage strategy for the full candidate-candidate shifted Fock matrix.
    pub full_m: SNOCIStorage,
    /// Storage strategy for spin-factorised one-body factor tables.
    pub factor_tables: SNOCIStorage,
}

impl Default for SNOCIOptions {
    /// Return default SNOCI options.
    /// # Returns:
    /// - `Self`: SNOCI options with default selection and GMRES parameters.
    fn default() -> Self {
        Self {
            sigma: 1e-6,
            tol: 1e-8,
            imag_shifts: vec![0.0],
            roots: vec![0],
            follow: true,
            max_iter: 100,
            max_add: 1,
            growth: 0.0,
            max_dim: 100,
            preconditioner: SNOCIPreconditioner::default(),
            chebyshev_order: 3,
            gmres: GMRESOptions::default(),
            full_m: SNOCIStorage::None,
            factor_tables: SNOCIStorage::RAM,
        }
    }
}
