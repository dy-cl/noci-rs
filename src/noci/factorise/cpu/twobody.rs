// noci/factorise/cpu/twobody.rs
//! Apply a two-body operator in each orthonormal source frame before projecting
//! its full action onto the requested non-orthogonal determinants.

#[cfg(feature = "gpu")]
#[path = "../gpu/twobody.rs"]
mod device;
#[path = "twobody/source.rs"]
mod source;

// External crate imports.
use ndarray::Array1;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{Bits, NOCIIndex};
use crate::elements::{FockData, NOCIData};

// Parent/sibling imports.
#[cfg(feature = "gpu")]
use self::device::apply_two_body_factorised_device;
use self::source::apply_two_body_orthogonal;
use super::onebody::{
    OneBodyContraction, OneBodyLayout, contract_spin, group_spin_strings, pack_coefficients,
    unpack_coefficients,
};
use super::overlap::build_spin_overlap_factors;
use super::{SpinFactorisation, ordered_parent_pair};

/// Maximum entries per transient matrix. A real plane occupies at most 32 MiB.
const CELLS: usize = 4096 * 1024;

/// Contract `H C`, `S C` and `F C` by inserting the complete determinant identity of
/// each source frame `P`. The two-body action has support only on the selected
/// determinants and their single and double substitutions in `P`. A determinant
/// outside the local output rows can still contribute through a different frame.
/// # Arguments:
/// - `data`: Global determinant space, integrals and Wick intermediates.
/// - `fock`: Generalised Fock matrices for this root.
/// - `selected`: Selected kets in coefficient order.
/// - `candidates`: Candidate bras assigned to this rank.
/// - `coeffs`: Variational coefficients.
/// # Returns:
/// - `Option<[Vec<T>; 4]>`: Selected Fock rows, then candidate Fock, Hamiltonian
///   and overlap rows. `None` requests the direct matrix-element contraction.
pub(in crate::noci) fn factorised_couplings<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    fock: &FockData<'_, T>,
    selected: &[NOCIIndex],
    candidates: &[NOCIIndex],
    coeffs: &Array1<T>,
) -> Option<[Vec<T>; 4]> {
    let space = data.space;
    let pairs = coupling_pairs(data, selected, candidates)?;
    let mut vectors = apply_two_body_orthogonal(data, fock, selected, coeffs)?;
    let mut spin = SpinFactorisation::new(data);

    // Keep every source column. Compact only the bras when MPI partitions the pool.
    let mut targets: Vec<_> = (0..spin.nparents()).collect();
    if selected.len() + candidates.len() != space.len() {
        let mut local = vec![false; space.len()];
        for &i in selected.iter().chain(candidates) {
            local[i.0] = true;
        }
        for (q, target) in targets.iter_mut().enumerate() {
            let frame = &spin.parents[q];
            let rows = frame.factor_subset(frame.entries.iter().copied().filter(|e| local[e.det]));
            *target = spin.nparents();
            spin.parents.push(rows);
        }
    }

    // The diagonal parent blocks are already in `vectors`. The two directions
    // of each cross-frame product can have different rank-local targets.
    let blocks: Vec<_> = pairs
        .into_iter()
        .map(|(q, p)| {
            let wick = ordered_parent_pair(&spin, q, p);
            OneBodyLayout::new(&spin, targets[q], p, wick)
        })
        .collect();
    let blocks = group_spin_strings(&mut spin, &blocks, CELLS);
    let host = |vectors: &mut [Vec<T>; 3]| {
        apply_two_body_factorised(data, &spin, &blocks, vectors);
    };

    #[cfg(feature = "gpu")]
    if data.device.is_some() {
        if let Err(e) = apply_two_body_factorised_device(data, &spin, &blocks, &mut vectors) {
            println!("  GPU unavailable for the coupling projection ({e}), using the host.");
            host(&mut vectors);
        }
    } else {
        host(&mut vectors);
    }
    #[cfg(not(feature = "gpu"))]
    host(&mut vectors);

    let [h, s, f] = vectors;
    let rows = |indices: &[NOCIIndex], x: &[T]| indices.iter().map(|i| x[i.0]).collect();
    Some([
        rows(selected, &f),
        rows(candidates, &f),
        rows(candidates, &h),
        rows(candidates, &s),
    ])
}

/// Choose directed frame pairs `(Q,P)` for the factorised action. Compare the
/// number of cross-frame determinant pairs with the number of spin overlaps
/// before splitting into groups. This estimate only chooses the contraction order.
/// # Arguments:
/// - `data`: Orbital frames, determinant space and requested excitation orders.
/// - `selected`: Variational determinants, also required as Fock bras on each rank.
/// - `candidates`: Candidate bras assigned to this rank.
/// # Returns:
/// - `Option<Vec<(usize, usize)>>`: Products to project, or `None` for direct rows.
fn coupling_pairs<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    selected: &[NOCIIndex],
    candidates: &[NOCIIndex],
) -> Option<Vec<(usize, usize)>> {
    let space = data.space;
    let excit = &data.input.excit;
    if data.wicks.is_none()
        || data.input.wicks.compare
        || !(excit.all || (excit.orders.contains(&1) && excit.orders.contains(&2)))
    {
        return None;
    }

    // A square orthonormal MO frame spans the full one-particle space. The source
    // action checks orthonormality and the presence of every connected determinant.
    let shape = (data.ao.n, data.ao.n);
    let oa = Bits::below(data.ao.nelec[0] as usize);
    let ob = Bits::below(data.ao.nelec[1] as usize);
    if space
        .parents
        .iter()
        .any(|p| p.ca.dim() != shape || p.cb.dim() != shape || p.oa != oa || p.ob != ob)
    {
        return None;
    }

    // Only the selected kets contribute. Each rank needs all selected Fock rows.
    let n = space.parents.len();
    let mut kets = vec![0u128; n];
    for &i in selected {
        kets[space.parent(i)] += 1;
    }
    let mut bras = kets.clone();
    for &i in candidates {
        bras[space.parent(i)] += 1;
    }

    // The Wick distribution of zero overlaps uses a bit mask for the
    // combined order. The source can now be two substitutions above a ket.
    let ranks: Vec<_> = space
        .spin_strings
        .iter()
        .map(|p| {
            [&p.alpha, &p.beta].map(|strings| {
                strings
                    .iter()
                    .map(|s| u32::from(s.data.cache.rank))
                    .max()
                    .unwrap_or(0)
            })
        })
        .collect();

    let mut directions = Vec::new();
    let mut pairs = 0;
    let mut factors = 0;
    for (p, &count) in kets.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let columns = space.parent_spin_strings(p);
        for (q, &rows) in bras.iter().enumerate() {
            if q != p && rows != 0 {
                if (0..2).any(|s| ranks[p][s] + ranks[q][s] >= u64::BITS) {
                    return None;
                }
                directions.push((q, p));
                pairs += count * rows;
                let rows = space.parent_spin_strings(q);
                factors += columns.na() as u128 * rows.na() as u128
                    + columns.nb() as u128 * rows.nb() as u128;
            }
        }
    }
    (factors != 0 && pairs >= factors).then_some(directions)
}

/// Apply `Y^Q \mathrel{+}= A^{QP} W^P (B^{QP})^T` with `W^P` drawn successively from
/// `H^{PP} C^P`, `C^P` and `F^{PP} C^P`. Both tables already have the target bra
/// on the left, so the transpose is ordinary even for complex orbitals.
/// # Arguments:
/// - `data`: Wick intermediates for the original orbital frames.
/// - `spin`: Compact source and target spin layouts.
/// - `blocks`: Directed products for this rank's requested rows.
/// - `vectors`: Same-parent actions in global determinant order.
/// # Returns:
/// - `()`: Adds the cross-parent contributions to all three vectors.
/// # Panics:
/// - If the factorisation was constructed without Wick intermediates.
fn apply_two_body_factorised<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    spin: &SpinFactorisation,
    blocks: &[OneBodyLayout],
    vectors: &mut [Vec<T>; 3],
) {
    let wicks = data.wicks.expect("spin factors require Wick intermediates");
    let mut result = vectors.clone();
    let mut factors = Vec::new();
    let mut rect = Vec::new();
    let mut temp = Vec::new();

    for block in blocks {
        let (x, w, left) = block.wick;
        let pair = wicks.pair(x, w);
        let source = &spin.parents[block.source_parent];
        let target = &spin.parents[block.target_parent];
        let alpha = matches!(block.contraction, OneBodyContraction::AFirst);
        let [s1, s2, t1, t2] = block.dimensions(spin);

        // Both spins use the same ordered Wick pair and excitation phases.
        factors.resize(t1 * s1 + t2 * s2, T::from_real(0.0));
        let (first, second) = factors.split_at_mut(t1 * s1);
        for (a, table) in [(alpha, &mut *first), (!alpha, &mut *second)] {
            let (rows, columns) = if a {
                (&target.areps, &source.a_sources)
            } else {
                (&target.breps, &source.b_sources)
            };
            build_spin_overlap_factors(&pair, (rows, columns), 0..rows.len(), left, a, table);
        }

        // Keep the original source for subsequent blocks and reuse the packed
        // rectangle after the first product. Gather only requested target entries.
        rect.resize((s1 * s2).max(t1 * t2), T::from_real(0.0));
        temp.resize(t1 * s2, T::from_real(0.0));
        for (input, output) in vectors.iter().zip(&mut result) {
            pack_coefficients(source, !alpha, input, s2, false, &mut rect[..s1 * s2]);
            contract_spin(first, &rect[..s1 * s2], s1, &mut temp, false);
            contract_spin(&temp, second, s2, &mut rect[..t1 * t2], true);
            unpack_coefficients(target, alpha, t2, &rect[..t1 * t2], output);
        }
    }
    *vectors = result;
}
