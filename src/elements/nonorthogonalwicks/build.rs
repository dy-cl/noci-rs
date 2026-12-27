// elements/nonorthogonalwicks/build.rs
//! Ordered reference pairs, spin branches and scalar metadata shared by the two Wick builds.

// External crate imports.
use ndarray::Array2;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::ParentDeterminant;
use crate::input::Spin;

// Parent/sibling imports.
use super::pairing::{SpinBranch, SpinPair};
use super::types::{
    DiffSpinMeta, DiffSpinOffset, PairBranches, PairMeta, PairOffset, SameSpinMeta, SameSpinOffset,
};

/// Same-spin contributions still needed by the mixed-spin build.
pub(super) struct SameSpinBuild<F, M> {
    /// Static factors shared with the Fock update in assignment order.
    pub(super) factors: Vec<F>,
    /// Coulomb matrices retained before subtracting exchange.
    pub(super) coulomb: Vec<M>,
}

/// Construct the Wick intermediates at the offsets assigned to each spin branch.
/// Both backends write the large tensors directly into their evaluator storage.
pub(super) trait WicksBuild<T: NOCIScalar> {
    /// Factors and Coulomb matrices reused by the opposite spin.
    type Spin;
    /// A failed device operation discards the partial build. The host build is infallible.
    type Error;

    /// Construct the one- and two-body terms of one spin branch.
    /// # Arguments:
    /// - `self`: Integrals, workspace and destination slab.
    /// - `pair`: Occupied orbitals shared by every branch of this spin.
    /// - `branch`: Weights and projectors for one near-zero assignment.
    /// - `off`: Same-spin offsets.
    /// # Returns
    /// - Scalar metadata and the factors required by the mixed-spin build.
    /// # Errors
    /// - If the backend cannot complete the contractions.
    fn write_same_spin(
        &mut self,
        pair: &SpinPair<T>,
        branch: &SpinBranch<T>,
        off: &SameSpinOffset,
    ) -> Result<(SameSpinMeta<T>, Self::Spin), Self::Error>;

    /// Construct the two-body terms of one combination of spin branches.
    /// # Arguments:
    /// - `self`: Integrals, workspace and destination slab.
    /// - `aa`, `bb`: Same-spin factors of the two branches.
    /// - `off`: Different-spin offsets.
    /// # Returns
    /// - `DiffSpinMeta<T>`: Scalar terms in both spin orders.
    /// # Errors
    /// - If the backend cannot complete the contractions.
    fn write_diff_spin(
        &mut self,
        aa: &Self::Spin,
        bb: &Self::Spin,
        off: &DiffSpinOffset,
    ) -> Result<DiffSpinMeta<T>, Self::Error>;

    /// Combine the one-body, same-spin and different-spin Hamiltonian columns.
    /// # Arguments:
    /// - `self`: Destination slab.
    /// - `off`: Pair offsets with both combined columns allocated.
    /// # Returns
    /// - `()`: Writes both spin columns.
    /// # Errors
    /// - If the backend cannot write the columns.
    fn write_hcol0(
        &mut self,
        off: &PairOffset,
    ) -> Result<(), Self::Error>;

    /// Retain the factors needed by selected NOCI after the mixed-spin contractions.
    /// # Arguments:
    /// - `self`: Optional Fock cache.
    /// - `at`: First Fock column of this spin branch.
    /// - `spin`: Completed same-spin contractions.
    /// # Returns
    /// - `()`: Releases the Coulomb matrices and any uncached factors.
    fn cache_factors(
        &mut self,
        at: usize,
        spin: Self::Spin,
    );

    /// Build every ordered pair, reusing each spin branch across all opposite-spin branches.
    /// # Arguments:
    /// - `self`: Integrals, workspace and destination slab.
    /// - `s`: AO overlap.
    /// - `parents`: Reference frames in evaluator order.
    /// - `tol`: Zero-overlap tolerance.
    /// - `layout`: Offsets and near-zero branch counts in the common slab layout.
    /// - `rank`: MPI world rank reporting progress.
    /// # Returns
    /// - `Vec<PairMeta<T>>`: Scalar metadata indexed by the same offsets as the tensors.
    /// # Errors
    /// - Propagates the first failed contraction so the caller can rebuild the entire slab.
    fn build_pairs(
        &mut self,
        s: &Array2<f64>,
        parents: &[ParentDeterminant<T>],
        tol: f64,
        layout: (&[PairOffset], &[PairBranches]),
        rank: i32,
    ) -> Result<Vec<PairMeta<T>>, Self::Error> {
        let (off, branches) = layout;
        let mut meta = vec![PairMeta::default(); off.len()];
        for (idx, branch) in branches.iter().enumerate() {
            let (i, j) = (idx / parents.len(), idx % parents.len());
            println!(
                "Building intermediates for reference pair: {}, {} on world rank {}",
                i, j, rank
            );

            // One Löwdin rotation supplies every near-zero corner of a spin sector.
            let alpha = |ia| &off[branch.index(idx, ia, 0)].aa;
            let beta = |ib| &off[branch.index(idx, 0, ib)].bb;
            let mut build = |is_alpha, count| {
                let spin = if is_alpha { Spin::Alpha } else { Spin::Beta };
                let pair = SpinPair::new(s, &parents[j], &parents[i], spin, tol);
                (0..count)
                    .map(|k| {
                        let at = if is_alpha { alpha(k) } else { beta(k) };
                        self.write_same_spin(&pair, &pair.branch(k), at)
                    })
                    .collect::<Result<Vec<_>, _>>()
            };
            let aa = build(true, branch.na)?;
            let bb = build(false, branch.nb)?;

            // Only the mixed-spin terms depend on both branch indices.
            for (ia, (a, left)) in aa.iter().enumerate() {
                for (ib, (b, right)) in bb.iter().enumerate() {
                    let k = branch.index(idx, ia, ib);
                    let ab = self.write_diff_spin(left, right, &off[k].ab)?;
                    if off[k].aa.hcol0 != usize::MAX {
                        self.write_hcol0(&off[k])?;
                    }
                    meta[k] = PairMeta {
                        aa: a.clone(),
                        bb: b.clone(),
                        ab,
                    };
                }
            }

            for (ia, (_, spin)) in aa.into_iter().enumerate() {
                self.cache_factors(alpha(ia).ff[0][0], spin);
            }
            for (ib, (_, spin)) in bb.into_iter().enumerate() {
                self.cache_factors(beta(ib).ff[0][0], spin);
            }
        }
        Ok(meta)
    }
}

impl<T: NOCIScalar> SameSpinMeta<T> {
    /// Combine the reduced overlap with the reference Hamiltonian terms of one branch.
    /// # Arguments:
    /// - `pair`: Paired orbitals and phase.
    /// - `branch`: Near-zero weights and exact zero count.
    /// - `f0h`, `v0`: Scalar one- and two-body Hamiltonian terms.
    /// # Returns
    /// - `Self`: Root-independent metadata before the first Fock update.
    pub(super) fn new(
        pair: &SpinPair<T>,
        branch: &SpinBranch<T>,
        f0h: [T; 2],
        v0: [T; 3],
    ) -> Self {
        Self {
            tilde_s_prod: branch.tilde_s_prod,
            phase: pair.phase,
            m: branch.m,
            nmo: pair.rowc.ncols(),
            nocc: branch.scaled.ncols(),
            f0h,
            f0f: [T::zero(); 2],
            v0,
        }
    }
}
