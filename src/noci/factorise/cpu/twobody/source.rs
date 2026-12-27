// noci/factorise/cpu/twobody/source.rs
//! Sparse Slater-Condon action in the orthonormal frame of each selected ket.

// External crate imports.
use itertools::Itertools;
use ndarray::Array1;
use rayon::prelude::*;

// Crate-root imports.
use crate::NOCIScalar;
use crate::config::MAXEXCIT;
use crate::determinant::{
    Bits, DeterminantData, NOCIIndex, NOCISpinStringIndex, SpinStringData, SpinStringState,
};
use crate::elements::{FockData, NOCIData, xw_fock_orthogonal, xw_hamiltonian_orthogonal};
use crate::hash::FastMap;

/// One parent owns the output rows of all its selected and candidate determinants.
struct SourceFrame<'a, T> {
    /// Kets in selected order with their coefficients in canonical occupation order.
    selected: Vec<(NOCIIndex, T)>,
    /// Sparse lookup from the two spin strings to the row of `[H C, F C]`.
    rows: FastMap<(NOCISpinStringIndex, NOCISpinStringIndex), &'a mut [T; 2]>,
}

impl<T: NOCIScalar> SourceFrame<'_, T> {
    /// Scatter the columns of `H_{PP}` and `F_{PP}` weighted by the selected coefficients.
    /// # Arguments:
    /// - `self`: Selected kets and distinct output rows of one frame.
    /// - `parent`: Orbital frame `P`.
    /// - `data`: Hamiltonian integrals, nuclear energy and determinant space.
    /// - `fock`: Fock integrals for this state.
    /// # Returns
    /// - `Option<()>`: `None` if the frame is unsuitable or any connected bra is missing.
    fn apply(
        mut self,
        parent: usize,
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
    ) -> Option<()> {
        let h = data.mocache?.get(parent)?;
        let f = fock.fock_mocache.get(parent)?;
        if !h.orthogonal_slater_condon || !f.orthogonal_slater_condon {
            return None;
        }

        let strings = data.space.parent_spin_strings(parent);
        let identity = SpinStringData::between(Bits::EMPTY, Bits::EMPTY);
        let mut singles_a = Vec::new();
        let mut singles_b = Vec::new();
        for (ket, c) in self.selected {
            let pair = data.space.spin_string_pair(ket);
            let a = strings.alpha(pair.aid);
            let b = strings.beta(pair.bid);
            let occ = (a.occupation, b.occupation);

            // Each connection is measured from the ket. Its phase already maps between
            // canonical occupations and the diagonal Hamiltonian includes `E_{\mathrm{nuc}}`.
            let mut add = |aid, bid, alpha, beta| {
                let row = self.rows.get_mut(&(aid, bid))?;
                let link = DeterminantData { alpha, beta };
                row[0] += xw_hamiltonian_orthogonal(data.ao, h, occ, &link) * c;
                if alpha.cache.rank + beta.cache.rank <= 1 {
                    row[1] += xw_fock_orthogonal(f, occ, &link) * c;
                }
                Some(())
            };
            add(pair.aid, pair.bid, identity, identity)?;
            same_spin(a, &strings.aids, &mut singles_a, |aid, alpha| {
                add(aid, pair.bid, alpha, identity)
            })?;
            same_spin(b, &strings.bids, &mut singles_b, |bid, beta| {
                add(pair.aid, bid, identity, beta)
            })?;

            // Reuse the single replacements for the mixed doubles, one pair at a time.
            for &(aid, alpha) in &singles_a {
                for &(bid, beta) in &singles_b {
                    add(aid, bid, alpha, beta)?;
                }
            }
        }
        Some(())
    }
}

/// Form `[H_{PP} C_P, C_P, F_{PP} C_P]` for every parent `P` before cross-frame projection.
/// The full action of a two-body operator requires every single and double from each ket,
/// including those outside the output rows owned by the current MPI rank.
/// # Arguments:
/// - `data`: Global determinant space and Hamiltonian data.
/// - `fock`: Fock matrices for the current state.
/// - `selected`: Selected kets as global determinant indices.
/// - `coeffs`: Coefficients in selected order.
/// # Returns
/// - `Option<[Vec<T>; 3]>`: Vectors in global determinant order or `None` if the complete
///   action cannot be represented uniquely in this space.
pub(super) fn apply_two_body_orthogonal<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    fock: &FockData<'_, T>,
    selected: &[NOCIIndex],
    coeffs: &Array1<T>,
) -> Option<[Vec<T>; 3]> {
    if MAXEXCIT < 2 || selected.len() != coeffs.len() {
        return None;
    }

    // Reserve only the actual spin-string pairs of each parent.
    let space = data.space;
    let mut counts = vec![0; space.parents().len()];
    for pair in &space.pairs {
        counts[pair.parent] += 1;
    }
    let mut frames = Vec::with_capacity(counts.len());
    for count in counts {
        let mut rows = FastMap::default();
        rows.try_reserve(count).ok()?;
        frames.push(SourceFrame {
            selected: Vec::new(),
            rows,
        });
    }
    for (&ket, &c) in selected.iter().zip(coeffs) {
        let parent = space.pairs.get(ket.0)?.parent;
        frames[parent].selected.push((ket, c));
    }

    // Partition mutable rows by frame so each worker can scatter in selected order.
    let mut out = Vec::new();
    out.try_reserve_exact(space.len()).ok()?;
    out.resize(space.len(), [T::from_real(0.0); 2]);
    for (pair, row) in space.pairs.iter().zip(&mut out) {
        let rows = &mut frames[pair.parent].rows;
        if rows.insert((pair.aid, pair.bid), row).is_some() {
            return None;
        }
    }
    frames
        .into_par_iter()
        .enumerate()
        .try_for_each(|(parent, frame)| frame.apply(parent, data, fock))?;

    // The overlap is the identity. Expand C after releasing the occupation maps.
    let (hc, fc) = out.into_iter().map(|[h, f]| (h, f)).unzip();
    let mut c = vec![T::from_real(0.0); space.len()];
    for (&ket, &value) in selected.iter().zip(coeffs) {
        c[ket.0] += value;
    }
    Some([hc, c, fc])
}

/// Visit the single and double replacements of one spin, once per distinct occupation.
/// # Arguments:
/// - `ket`: Source spin string.
/// - `ids`: Parent-local indices by occupation.
/// - `singles`: Reusable single replacements for the opposite-spin products.
/// - `add`: Accumulate one connection measured from `ket`.
/// # Returns
/// - `Option<()>`: `None` if any resulting string or determinant is absent.
fn same_spin(
    ket: &SpinStringState,
    ids: &FastMap<Bits, NOCISpinStringIndex>,
    singles: &mut Vec<(NOCISpinStringIndex, SpinStringData)>,
    mut add: impl FnMut(NOCISpinStringIndex, SpinStringData) -> Option<()>,
) -> Option<()> {
    singles.clear();
    for &i in &ket.occupied {
        let removed = ket.occupation ^ Bits::bit(i);
        for &a in &ket.virtuals {
            let bra = removed | Bits::bit(a);
            let id = *ids.get(&bra)?;
            let link = SpinStringData::between(ket.occupation, bra);
            singles.push((id, link));
            add(id, link)?;
        }
    }

    // Ordered pairs `i < j` and `a < b` match the antisymmetrised integral convention.
    for (&i, &j) in ket.occupied.iter().tuple_combinations() {
        let removed = ket.occupation ^ Bits::bit(i) ^ Bits::bit(j);
        for (&a, &b) in ket.virtuals.iter().tuple_combinations() {
            let bra = removed | Bits::bit(a) | Bits::bit(b);
            add(
                *ids.get(&bra)?,
                SpinStringData::between(ket.occupation, bra),
            )?;
        }
    }
    Some(())
}
