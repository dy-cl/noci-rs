// input/reshf.rs

/// Options of resonating Hartree-Fock (ResHF) reference optimisation.
pub struct ResHFOptions {
    /// Number of determinants: the ground state and its `n - 1` lowest excitations.
    pub n: usize,
    /// Whether an `excit` table was given, so that every excitation of the `n` determinants is
    /// optimised as well.
    pub excited: bool,
    /// State weights `w_I` of `E_{\text{SA}} = \sum_I w_I E_I`, lowest root first.
    pub weights: Vec<f64>,
    /// Relative floor on the singular values of each occupied orbital overlap matrix
    /// (ResHF-cutoff).
    pub cutoff: f64,
}

impl Default for ResHFOptions {
    /// Return default ResHF options: the ground state determinant alone, no excitation space, the
    /// ground state weight alone and a floor of `10^{-8}`.
    /// # Returns:
    /// - `Self`: Default ResHF options.
    fn default() -> Self {
        Self {
            n: 1,
            excited: false,
            weights: vec![1.0],
            cutoff: 1e-8,
        }
    }
}
