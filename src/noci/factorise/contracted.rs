// noci/factorise/contracted.rs
//! Same-spin one-body and overlap products for determinants with at most two replacements.
//! For each reference pair the ket occupied orbitals are made biorthogonal to the bra ones.
//! Both virtual spaces are reduced to their remainders outside the occupied spaces. The
//! orthogonal one-body rules then apply to whole amplitude vectors by orbital-indexed matrix
//! products. Near-zero occupied overlaps are handled by deformation and interpolation.
//! The NOCI-PT2 one-body operator and the QMC overlap products share this construction.

#[cfg(feature = "gpu")]
mod device;

// Restricted type re-exports.
#[cfg(feature = "gpu")]
pub(super) use device::{
    ContractionSize, DeviceContractedKernels, DeviceContractedPairs, DeviceContractedScratch,
    STAGING,
};

// Standard library imports.
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

// External crate imports.
use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, Array2, Array3, ArrayView2, Axis, Zip, s};
use ndarray_linalg::{Determinant, Inverse};
use rayon::prelude::*;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::Bits;
use crate::elements::nonorthogonalwicks::{SINGULARTOL, SameSpinBuild};
use crate::elements::{FockData, NOCIData};
use crate::hash::FastMap;
use crate::maths::adjoint;

// Parent/sibling imports.
use super::{SpinFactorisation, StringSlot};

/// Largest same-spin replacement rank applied in contraction form.
pub(super) const CONTRACTRANK: usize = 2;
/// Extrapolation points `\epsilon` for deformed near-zero occupied overlaps.
pub(super) const EPSNODES: [f64; 6] = [1.0, -1.0, 2.0, -2.0, 3.0, -3.0];
/// Minimum number of target determinants per Rayon task when one spin string's products are split.
pub(super) const DOTCHUNK: usize = 64;
/// Class-3 columns applied together as one batch per Rayon task.
const COLCHUNK: usize = 64;
/// Maximum number of scalars in one occupied-index work array, allowing at least one virtual pair.
const OCCBLOCK: usize = 1 << 17;

/// Double replacements of a target spin, grouped by occupied pair.
type TargetDoubles = Arc<[Vec<(usize, usize, usize)>]>;

/// Both successful and singular transformations are shared within one Fock operator.
type SpinPoints<T> = OnceLock<Option<Arc<[ContractionPoint<T>]>>>;

/// Orbitals are determined by the two ordered spin occupations in their original frames.
/// String order and fermionic phases belong to the actual target, including its other spin.
pub(super) struct ContractionCache<'a, T: NOCIScalar> {
    /// Frame-local spin identities shared with the memory planner.
    ids: &'a [[usize; 2]],
    /// One transformation per spin and ordered pair of spin identities.
    points: FastMap<[usize; 3], SpinPoints<T>>,
    /// One list of target doubles per spin of each target.
    doubles: Vec<[OnceLock<TargetDoubles>; 2]>,
}

/// Parent pair `QP`, same-parent or not, applied in contraction form: every same-spin factor is
/// applied to whole amplitude vectors through orbital-indexed matrices, never element by element.
pub(super) struct ContractedPair<T: NOCIScalar> {
    /// Target parent `Q`, the bra.
    pub(super) target_parent: usize,
    /// Source parent `P`, the ket.
    pub(super) source_parent: usize,
    /// Alpha extrapolation points of `F^\alpha` and `S^\alpha`.
    alpha: Arc<[ContractionPoint<T>]>,
    /// Beta extrapolation points of `F^\beta` and `S^\beta`.
    beta: Arc<[ContractionPoint<T>]>,
    /// Whether the pair is a same-parent pair of an orthonormal parent, whose biorthogonal frame
    /// is the identity, `G = I`, `\alpha = \beta = 0` and `Q = I`, and whose overlap is
    /// `S^{PP} = I` on the parent's strings.
    identity: bool,
    /// `F^\alpha` and `S^\alpha` applied to the ket alpha reference, at every target alpha string.
    reference_alpha: (Vec<T>, Vec<T>),
    /// `F^\beta` and `S^\beta` applied to the ket beta reference, at every target beta string.
    reference_beta: (Vec<T>, Vec<T>),
    /// Target alpha double replacements grouped by packed hole pair `p = j(j-1)/2 + i` of
    /// `i < j`, each with its string index and particle positions `a < b`.
    doubles_alpha: TargetDoubles,
    /// Target beta double replacements grouped as `doubles_alpha`.
    doubles_beta: TargetDoubles,
}

/// One spin at one deformation point. The bra is `x` and the ket is `w`.
/// Tildes denote Löwdin-paired occupied orbitals. Bars denote the dual orbital
/// sets with `\langle{}^x\bar\psi_p|{}^w\bar\psi_q\rangle = \delta_{pq}`.
pub(super) struct ContractionPoint<T: NOCIScalar> {
    /// Lagrange weight times the reference overlap `{}^{xw}S = \det {}^{xw}S_{oo}`.
    scale: T,
    /// `G = ({}^{xw}S_{oo})^{-1}`, giving `{}^w\bar C_o = {}^w C_o G`.
    g: Array2<T>,
    /// `\alpha_{ib} = \langle{}^x\psi_i|{}^w\psi_b\rangle`.
    alpha: Array2<T>,
    /// `\beta_{ai} = \langle{}^x\psi_a|{}^w\bar\psi_i\rangle`.
    beta: Array2<T>,
    /// `Q_{ab} = \langle{}^x\bar\psi_a|{}^w q_b\rangle`.
    q: Array2<T>,
    /// `\bar f_{pq} = \langle{}^x\bar\psi_p|\hat f|{}^w\bar\psi_q\rangle`,
    /// absent for overlap-only products.
    bar_f: Option<Array2<T>>,
}

/// Same-spin amplitudes over the strings of one parent with at most two replacements, as
/// in-place replacements of occupied positions by virtual positions, for a batch of `N` vectors
/// applied together: `C_0`, `C_{ia}` and the antisymmetric `C_{ijab}`, held only for a single
/// vector and absent when every double is zero. Applied amplitudes hold their doubles only at
/// the target strings.
struct StringAmplitudes<R: NOCIScalar> {
    /// Reference amplitudes `C^n_0`, one per vector.
    c0: Array1<R>,
    /// Single replacement amplitudes `C^n_{ia}`, indexed `[i, n, a]` so that products over the
    /// occupied or the virtual index act on the whole batch at once.
    c1: Array3<R>,
    /// Double replacement amplitudes `C_{ijab}` of a single vector, indexed `[a, b, p]` by the
    /// virtual pair and the packed occupied pair `p = j(j-1)/2 + i` of `i < j`.
    c2: Option<Array3<R>>,
    /// Applied double replacement amplitudes of a single vector at every target string, by string
    /// index, empty when not requested.
    d2: Vec<R>,
}

impl<'a, T: NOCIScalar> ContractionCache<'a, T> {
    /// Allocate shared slots only for the pairs assigned to this worker.
    /// # Arguments:
    /// - `ids`: Unique spin labels in each generator's original orbital frame.
    /// - `rows`: Ordered sources per target.
    /// # Returns:
    /// - An empty slot for every distinct transformation used on this rank.
    pub(super) fn new(
        ids: &'a [[usize; 2]],
        rows: &[Vec<usize>],
    ) -> Self {
        let mut points = FastMap::default();
        for (t, row) in rows.iter().enumerate() {
            for &s in row {
                for k in 0..2 {
                    points.entry([k, ids[t][k], ids[s][k]]).or_default();
                }
            }
        }
        Self {
            ids,
            points,
            doubles: vec![Default::default(); rows.len()],
        }
    }
}

impl<T: NOCIScalar> ContractedPair<T> {
    /// Count the point matrices copied to the device for this pair.
    /// # Arguments:
    /// - `self`: Stored pair in the original reference frame.
    /// # Returns:
    /// - `(usize, usize)`: Alpha and beta interpolation counts.
    pub(super) fn point_counts(&self) -> (usize, usize) {
        (self.alpha.len(), self.beta.len())
    }

    /// Prepare the contraction form of one ordered parent pair `QP`, when `contractible` holds and
    /// every near-zero occupied overlap can be extrapolated.
    /// # Arguments:
    /// - `parents`: Target parent `Q` and source parent `P`.
    /// - `spin`: Shared determinant-space factorisation.
    /// - `data`: Shared NOCI data holding the parent orbitals, the AO overlap and the zero-overlap
    ///   tolerance.
    /// - `fock`: Current generalised Fock matrices in the AO basis, `None` for overlap products.
    /// # Returns
    /// - `Option<Self>`: The contracted block, or `None` when the pair keeps the factor rows.
    pub(super) fn new(
        parents: (usize, usize),
        spin: &SpinFactorisation,
        data: &NOCIData<'_, T>,
        fock: Option<&FockData<'_, T>>,
    ) -> Option<Self> {
        Self::build(parents, spin, data, fock, None)
    }

    /// Construct the same pair with optional sharing across local references.
    /// # Arguments:
    /// - `parents`: Target and source indices.
    /// - `spin`: String slots of the references.
    /// - `data`: Parent orbitals and AO overlap.
    /// - `fock`: Fixed generalised Fock operator, when needed.
    /// - `cache`: Per-operator spin transformations shared by the selected determinants.
    /// # Returns:
    /// - The pair, or `None` for an unsupported transformation.
    pub(super) fn build(
        parents: (usize, usize),
        spin: &SpinFactorisation,
        data: &NOCIData<'_, T>,
        fock: Option<&FockData<'_, T>>,
        cache: Option<&ContractionCache<'_, T>>,
    ) -> Option<Self> {
        if !contractible(spin, parents) {
            return None;
        }
        let (target_parent, source_parent) = parents;
        let (bra, ket) = (
            &data.space.parents()[target_parent],
            &data.space.parents()[source_parent],
        );

        let points = |k: usize| {
            let build = || {
                let (x, w, f) = if k == 0 {
                    (
                        (bra.ca.as_ref(), bra.oa),
                        (ket.ca.as_ref(), ket.oa),
                        fock.map(|f| f.fa),
                    )
                } else {
                    (
                        (bra.cb.as_ref(), bra.ob),
                        (ket.cb.as_ref(), ket.ob),
                        fock.map(|f| f.fb),
                    )
                };
                ContractionPoint::build(x, w, (&data.ao.s, f), data.tol).map(Arc::from)
            };
            if let Some(cache) = cache {
                let key = [k, cache.ids[target_parent][k], cache.ids[source_parent][k]];
                cache.points[&key].get_or_init(build).clone()
            } else {
                build()
            }
        };
        let alpha = points(0)?;
        let beta = points(1)?;

        // A same-parent pair of an orthonormal parent has the identity frame.
        let identity = target_parent == source_parent
            && data
                .mocache
                .is_some_and(|mocache| mocache[target_parent].orthogonal_slater_condon);

        let n = ket.ca.ncols();
        let target = &spin.parents[target_parent];

        // Target double replacements of each spin grouped by packed hole pair, so each occupied
        // pair of an apply reads its own strings.
        let doubles = |occupation: Bits, slots: &[StringSlot]| {
            let nocc = occupation.count_ones() as usize;
            let mut grouped = vec![Vec::new(); nocc * nocc.saturating_sub(1) / 2];
            for (k, slot) in slots.iter().enumerate().filter(|(_, slot)| slot.rank == 2) {
                let ([i, j], [a, b]) = (slot.holes, slot.particles);
                grouped[j * (j - 1) / 2 + i].push((k, a, b));
            }

            grouped
        };
        let target_doubles = |k: usize, occ, slots: &[StringSlot]| -> TargetDoubles {
            let build = || Arc::from(doubles(occ, slots));
            match cache {
                Some(c) => c.doubles[target_parent][k].get_or_init(build).clone(),
                None => build(),
            }
        };
        let doubles_alpha = target_doubles(0, bra.oa, &target.aslots);
        let doubles_beta = target_doubles(1, bra.ob, &target.bslots);

        // The factors of each reference string do not depend on the amplitudes, so they are
        // applied once here and kept at every target string.
        let reference = |points: &[ContractionPoint<T>],
                         slots: &[StringSlot],
                         grouped: &[Vec<(usize, usize, usize)>],
                         source_occ: Bits| {
            // The ket reference string alone, `C_0 = 1`, through every point.
            let nocc = source_occ.count_ones() as usize;
            let mut r = StringAmplitudes::zeros((nocc, n - nocc), 1, false);
            r.c0[0] = T::one();
            let (f, s) = ContractionPoint::apply(points, &r, true, grouped);

            // `F C_0` and `S C_0` at every target string.
            let at = |amp: &StringAmplitudes<T>| {
                slots
                    .iter()
                    .enumerate()
                    .map(|(k, slot)| amp.read(slot, 0, k))
                    .collect::<Vec<_>>()
            };
            (at(&f), at(&s))
        };

        let reference_alpha = reference(&alpha, &target.aslots, &doubles_alpha, ket.oa);
        let reference_beta = reference(&beta, &target.bslots, &doubles_beta, ket.ob);

        Some(Self {
            target_parent,
            source_parent,
            alpha,
            beta,
            identity,
            reference_alpha,
            reference_beta,
            doubles_alpha,
            doubles_beta,
        })
    }

    /// Contributions to `Y^Q = (F + \lambda S)^{QP} x^P` of this parent pair, with
    /// `F^{QP} = F^\alpha D (S^\beta)^T + S^\alpha D (F^\beta)^T` and
    /// `S^{QP} = S^\alpha D (S^\beta)^T` for the source amplitudes `D_{ab}` over alpha and beta
    /// strings, whose determinants have at most two replacements in total. In the identity frame
    /// an overlap-only product is `S^{PP} = I` on the parent's strings and reduces to occupation
    /// matching. Otherwise `D` is split by excitation class and, by linearity, no string-by-string
    /// factor block is formed:
    /// 1. the beta-reference column `D_{a0}`: one alpha apply, times the beta factors of the
    ///    beta reference;
    /// 2. the alpha-reference row `D_{0b}` over excited beta strings: one beta apply, times the
    ///    alpha factors of the alpha reference;
    /// 3. the alpha-single by beta-single block `D^{11}`, with columns `c` over beta singles.
    ///    Targets with the beta reference receive the alpha applies of `D^{11} w` with
    ///    `w_c = S^\beta_{0c}` or `F^\beta_{0c}`; targets with the alpha reference the beta
    ///    applies of the reference rows `(F^\alpha D^{11})_{0c}` and `(S^\alpha D^{11})_{0c}`;
    ///    single-single targets the product of the single rows of `F^\alpha D^{11}` and
    ///    `S^\alpha D^{11}` with those of `S^\beta` and `F^\beta`.
    /// # Arguments:
    /// - `spin`: Shared determinant-space factorisation.
    /// - `data`: Shared NOCI data holding the parent occupations.
    /// - `sources`: Source alpha and beta string IDs with their amplitude.
    /// - `targets`: Target output index with its alpha and beta string IDs.
    /// - `lambda`: Apply `F + \lambda S` for `Some`, or just `S` for `None`.
    /// # Returns
    /// - `Vec<(usize, R)>`: Target output index and the value to add to it.
    pub(super) fn apply_pair<R>(
        &self,
        spin: &SpinFactorisation,
        data: &NOCIData<'_, T>,
        sources: &[(usize, usize, R)],
        targets: &[(usize, usize, usize)],
        lambda: Option<R>,
    ) -> Vec<(usize, R)>
    where
        R: NOCIScalar + From<T>,
    {
        // In the identity frame the overlap is `S^{PP} = I` on the parent's strings, so an
        // overlap-only product reduces to occupation matching: every target receives the source
        // amplitudes with the same alpha and beta strings. The string phases cancel in pairs.
        if self.identity && lambda.is_none() {
            let mut matched: HashMap<(usize, usize), R> = HashMap::new();
            for &(a, b, value) in sources {
                *matched.entry((a, b)).or_insert(R::from_real(0.0)) += value;
            }
            return targets
                .par_iter()
                .with_min_len(DOTCHUNK)
                .filter_map(|&(out, a, b)| matched.get(&(a, b)).map(|&value| (out, value)))
                .collect();
        }

        let fock = lambda.is_some();
        let (source, target) = (
            &spin.parents[self.source_parent],
            &spin.parents[self.target_parent],
        );
        let ket = &data.space.parents()[self.source_parent];

        // Occupied and virtual orbital counts of each spin.
        let n = ket.ca.ncols();
        let (na, nb) = (ket.oa.count_ones() as usize, ket.ob.count_ones() as usize);
        let (adims, bdims) = ((na, n - na), (nb, n - nb));

        // Doubles are applied only at the target strings of each spin.
        let (alpha_targets, beta_targets) = (&self.doubles_alpha, &self.doubles_beta);

        // Amplitudes of a single vector over the source strings of one spin.
        let amplitudes =
            |dims: (usize, usize), slots: &[StringSlot], values: Vec<(usize, R)>, doubles: bool| {
                let values = values
                    .into_iter()
                    .map(|(id, value)| (0, id, value))
                    .collect();
                StringAmplitudes::gather(dims, slots, 1, values, doubles)
            };

        // One pass over the sources splits them by class: the beta-reference column, the
        // alpha-reference row over excited beta strings, and the single-single block grouped by
        // beta single in string order, so every sum runs in the same order on every call.
        let mut column = Vec::new();
        let mut row = Vec::new();
        let mut grouped: Vec<Vec<(usize, R)>> = vec![Vec::new(); source.bslots.len()];
        for &(a, b, value) in sources {
            match (source.aslots[a].rank, source.bslots[b].rank) {
                (_, 0) => column.push((a, value)),
                (0, _) => row.push((b, value)),
                (1, 1) => grouped[b].push((a, value)),
                _ => {}
            }
        }
        let grouped = grouped
            .into_iter()
            .enumerate()
            .filter(|(_, entries)| !entries.is_empty())
            .collect::<Vec<_>>();
        let ncol = grouped.len();

        // Class 1: the beta-reference column, with the beta factors of the beta reference, which
        // are kept from construction.
        let class1 = || {
            let c = amplitudes(adims, &source.aslots, column, true);
            ContractionPoint::apply(&self.alpha, &c, fock, alpha_targets)
        };

        // Class 2: the alpha-reference row over excited beta strings, with the alpha factors of
        // the alpha reference.
        let class2 = || {
            let c = amplitudes(bdims, &source.bslots, row, true);
            ContractionPoint::apply(&self.beta, &c, fock, beta_targets)
        };

        // Class 3: one column of `D^{11}` per beta single. Each column needs only the reference and
        // single-replacement outputs of its alpha apply and of the beta factors of its single, so
        // every column is applied in one batch per spin. Chunks of `COLCHUNK` columns run
        // concurrently, column `c` of a chunk as its vector `c`.
        let chunks = if grouped.is_empty() {
            vec![&grouped[..]]
        } else {
            grouped.chunks(COLCHUNK).collect::<Vec<_>>()
        };
        let class3 = || {
            chunks
                .par_iter()
                .map(|chunk| {
                    // Alpha amplitudes: the alpha singles of every column.
                    let values = chunk
                        .iter()
                        .enumerate()
                        .flat_map(|(c, (_, column))| {
                            column.iter().map(move |&(a, value)| (c, a, value))
                        })
                        .collect();
                    let alpha =
                        StringAmplitudes::gather(adims, &source.aslots, chunk.len(), values, false);

                    // Beta amplitudes: the beta single of every column, with unit amplitude.
                    let values = chunk
                        .iter()
                        .enumerate()
                        .map(|(c, (b, _))| (c, *b, R::one()))
                        .collect();
                    let beta =
                        StringAmplitudes::gather(bdims, &source.bslots, chunk.len(), values, false);

                    // One batched apply per spin, reference and single outputs only.
                    let alpha = ContractionPoint::apply(&self.alpha, &alpha, fock, &[]);
                    let beta = ContractionPoint::apply(&self.beta, &beta, fock, &[]);

                    (alpha, beta)
                })
                .collect::<Vec<_>>()
        };

        // The three classes are independent, so they run concurrently, letting idle threads take
        // part of a long pair.
        let (((fa1, sa1), (fb2, sb2)), applied) =
            rayon::join(|| rayon::join(class1, class2), class3);

        // The class-3 outputs of every chunk, by spin and operator.
        let mut fa3 = Vec::with_capacity(applied.len());
        let mut sa3 = Vec::with_capacity(applied.len());
        let mut fb3 = Vec::with_capacity(applied.len());
        let mut sb3 = Vec::with_capacity(applied.len());
        for ((fa, sa), (fb, sb)) in applied {
            fa3.push(fa);
            sa3.push(sa);
            fb3.push(fb);
            sb3.push(sb);
        }

        // Reference output of column `c`, vector `c % COLCHUNK` of chunk `c / COLCHUNK`, read in
        // place.
        let reference =
            |chunks: &[StringAmplitudes<R>], c: usize| chunks[c / COLCHUNK].c0[c % COLCHUNK];

        // Beta-reference targets: alpha applies of `D^{11} w^S` and `D^{11} w^F`.
        let weighted = |w: &(dyn Fn(usize) -> R + Sync)| {
            let values = grouped
                .iter()
                .enumerate()
                .flat_map(|(c, (_, column))| {
                    let wc = w(c);
                    column.iter().map(move |&(a, value)| (a, value * wc))
                })
                .collect();
            amplitudes(adims, &source.aslots, values, false)
        };

        // Alpha-reference targets: beta applies of the reference rows of `F^\alpha D^{11}` and
        // `S^\alpha D^{11}`.
        let reference_row = |pick: &(dyn Fn(usize) -> R + Sync)| {
            let values = grouped
                .iter()
                .enumerate()
                .map(|(c, (b, _))| (*b, pick(c)))
                .collect();
            amplitudes(bdims, &source.bslots, values, false)
        };

        // Overlap alone uses only the two rows weighted by S.
        let (((fws, sws), swf), (suf, (fus, sus))) = rayon::join(
            || {
                rayon::join(
                    || {
                        let w = weighted(&|c| reference(&sb3, c));
                        ContractionPoint::apply(&self.alpha, &w, fock, alpha_targets)
                    },
                    || {
                        fock.then(|| {
                            let w = weighted(&|c| reference(&fb3, c));
                            ContractionPoint::apply(&self.alpha, &w, false, alpha_targets).1
                        })
                    },
                )
            },
            || {
                rayon::join(
                    || {
                        fock.then(|| {
                            let row = reference_row(&|c| reference(&fa3, c));
                            ContractionPoint::apply(&self.beta, &row, false, beta_targets).1
                        })
                    },
                    || {
                        let row = reference_row(&|c| reference(&sa3, c));
                        ContractionPoint::apply(&self.beta, &row, fock, beta_targets)
                    },
                )
            },
        );

        // Single-single targets: `Y^F = X^F (S^\beta)^T + X^S (F^\beta)^T` and
        // `Y^S = X^S (S^\beta)^T`, with one row per target single and one column per beta single.
        // `rows` maps every target string to its row, `usize::MAX` for strings that are not
        // singles.
        let singles = |slots: &[StringSlot], chunks: &[StringAmplitudes<R>]| {
            let ids = (0..slots.len())
                .filter(|&k| slots[k].rank == 1)
                .collect::<Vec<_>>();
            let mut rows = vec![usize::MAX; slots.len()];
            for (r, &k) in ids.iter().enumerate() {
                rows[k] = r;
            }

            // Each matrix is filled as its transpose, one column at a time, so the reads run along
            // the stored singles of one column.
            let mt = Array2::from_shape_fn((ncol, ids.len()), |(c, r)| {
                chunks[c / COLCHUNK].read(&slots[ids[r]], c % COLCHUNK, ids[r])
            });
            (mt, rows)
        };

        let (xs, arows) = singles(&target.aslots, &sa3);
        let (bs, brows) = singles(&target.bslots, &sb3);
        let ys = xs.t().dot(&bs);
        let cast = |x: T| <R as From<T>>::from(x);

        // For a metric product the three classes need only the overlap components.
        let Some(lambda) = lambda else {
            return targets
                .par_iter()
                .with_min_len(DOTCHUNK)
                .map(|&(out, i, j)| {
                    let (a, b) = (&target.aslots[i], &target.bslots[j]);
                    let mut s = sa1.read(a, 0, i) * cast(self.reference_beta.1[j])
                        + cast(self.reference_alpha.1[i]) * sb2.read(b, 0, j);
                    s += match (a.rank, b.rank) {
                        (_, 0) => sws.read(a, 0, i),
                        (0, _) => sus.read(b, 0, j),
                        (1, 1) => ys[(arows[i], brows[j])],
                        _ => R::from_real(0.),
                    };
                    (out, s)
                })
                .collect();
        };

        // Both products, side by side for each target pair so one read serves both.
        let (xf, _) = singles(&target.aslots, &fa3);
        let (bf, _) = singles(&target.bslots, &fb3);
        let yf = xf.t().dot(&bs) + xs.t().dot(&bf);
        let y = Array2::from_shape_fn(yf.dim(), |(r, c)| [yf[(r, c)], ys[(r, c)]]);

        // Every class at the target strings, packed per string so a target reads one record per
        // spin: alpha `[F_1, S_1, F_0, S_0, F_{ws}, S_{ws}, S_{wf}]` and beta
        // `[F_0, S_0, F_2, S_2, S_{uf}, F_{us}, S_{us}]`.
        let (swf, suf) = (swf.unwrap(), suf.unwrap());
        let alpha = (0..target.aslots.len())
            .map(|k| {
                let read = |amp: &StringAmplitudes<R>| amp.read(&target.aslots[k], 0, k);
                [
                    read(&fa1),
                    read(&sa1),
                    cast(self.reference_alpha.0[k]),
                    cast(self.reference_alpha.1[k]),
                    read(&fws),
                    read(&sws),
                    read(&swf),
                ]
            })
            .collect::<Vec<_>>();

        let beta = (0..target.bslots.len())
            .map(|k| {
                let read = |amp: &StringAmplitudes<R>| amp.read(&target.bslots[k], 0, k);
                [
                    cast(self.reference_beta.0[k]),
                    cast(self.reference_beta.1[k]),
                    read(&fb2),
                    read(&sb2),
                    read(&suf),
                    read(&fus),
                    read(&sus),
                ]
            })
            .collect::<Vec<_>>();

        // `Y^Q_{\bar a\bar b} = F_{\bar a\bar b} + \lambda S_{\bar a\bar b}` at every target
        // determinant: classes 1 and 2 everywhere, class 3 by target class.
        targets
            .par_iter()
            .with_min_len(DOTCHUNK)
            .map(|&(out, i, j)| {
                let [fa1, sa1, fa0, sa0, fws, sws, swf] = alpha[i];
                let [fb0, sb0, fb2, sb2, suf, fus, sus] = beta[j];

                // Classes 1 and 2.
                let mut f = fa1 * sb0 + sa1 * fb0 + fa0 * sb2 + sa0 * fb2;
                let mut s = sa1 * sb0 + sa0 * sb2;

                // Class 3 by target class.
                match (target.aslots[i].rank, target.bslots[j].rank) {
                    (_, 0) => {
                        f += fws + swf;
                        s += sws;
                    }
                    (0, _) => {
                        f += suf + fus;
                        s += sus;
                    }
                    (1, 1) => {
                        let [yf, ys] = y[(arows[i], brows[j])];
                        f += yf;
                        s += ys;
                    }
                    _ => {}
                }

                (out, f + lambda * s)
            })
            .collect()
    }
}

impl<T: NOCIScalar> ContractionPoint<T> {
    /// Pair the occupied orbitals of the bra `x` and ket `w` by
    /// `{}^{xw}S_{oo} = U \,\mathrm{diag}(s_k)\, V^\dagger`. Deform each ket
    /// column `j` by `\epsilon \sum_{k\in\mathcal Z} |{}^x\tilde\psi_k\rangle V_{jk}^*`.
    /// Here `\mathcal Z` also includes small singular values below `\mathtt{SINGULARTOL}`.
    /// Only values at or below `\mathtt{tol}` are set to zero, as in the Wick kernels.
    /// For `m = |\mathcal Z|` the determinant is a polynomial of degree at most `m`.
    /// Recover its action at zero by Lagrange interpolation at `m+1` nonsingular points.
    /// # Arguments:
    /// - `bra`: Bra orbitals and occupation of this spin.
    /// - `ket`: Ket orbitals and occupation of this spin.
    /// - `operators`: AO overlap matrix and, unless only overlaps are needed, the one-body
    ///   operator of this spin.
    /// - `tol`: Singular values at or below this are exact zeros.
    /// # Returns
    /// - `Option<Vec<Self>>`: The points, or `None` when the pair cannot be extrapolated.
    fn build(
        bra: (&Array2<T>, Bits),
        ket: (&Array2<T>, Bits),
        operators: (&Array2<f64>, Option<&Array2<T>>),
        tol: f64,
    ) -> Option<Vec<Self>> {
        let (s, f) = operators;

        // Occupied and virtual orbitals of both references, each in ascending orbital order.
        let split = |c: &Array2<T>, occupation: Bits| {
            let n = c.ncols();
            let pick = |occupied: bool| {
                let columns = (0..n)
                    .filter(|&k| occupation.contains(k) == occupied)
                    .collect::<Vec<_>>();
                c.select(Axis(1), &columns)
            };
            (pick(true), pick(false))
        };
        let (x_occ, x_virt) = split(bra.0, bra.1);
        let (w_occ, w_virt) = split(ket.0, ket.1);
        let o = x_occ.ncols();
        if w_occ.ncols() != o || o == 0 || x_virt.ncols() == 0 {
            return None;
        }

        // The shared SVD returns the paired ket before the paired bra.
        // `V^\dagger = ({}^w\tilde C_o)^\dagger S {}^w C_o` for orthonormal ket orbitals.
        let (sv, w_tilde, x_tilde, _) =
            SameSpinBuild::perform_ortho_and_svd_and_rotate(s, &x_occ, &w_occ);
        let st = s.mapv(T::from_real);
        let vh = adjoint(&w_tilde).dot(&st).dot(&w_occ);
        let small = (0..o).filter(|&k| sv[k] < SINGULARTOL).collect::<Vec<_>>();
        if small.len() >= EPSNODES.len() {
            return None;
        }

        // Occupied ket orbitals at `\epsilon`: `{}^w C_o + B + \epsilon E`, where `B` moves each
        // deformed pair to its value at zero and `E` lifts it by `\epsilon`.
        let mut base = Array2::<T>::zeros(w_occ.raw_dim());
        let mut lift = Array2::<T>::zeros(w_occ.raw_dim());
        for &k in &small {
            let (a, b) = (x_tilde.column(k), vh.row(k));
            let outer = Array2::from_shape_fn(w_occ.raw_dim(), |(mu, j)| a[mu] * b[j]);
            let target = if sv[k] <= tol { 0.0 } else { sv[k] };

            base.scaled_add(T::from_real(target - sv[k]), &outer);
            lift += &outer;
        }

        // One point per extrapolation node, weighted by its Lagrange weight at `\epsilon = 0`.
        let points: &[f64] = if small.is_empty() {
            &[0.0]
        } else {
            &EPSNODES[..=small.len()]
        };
        points
            .iter()
            .map(|&e| {
                let weight = points
                    .iter()
                    .filter(|&&p| p != e)
                    .map(|&p| p / (p - e))
                    .product::<f64>();
                let w_occ = &w_occ + &base + &lift.mapv(|z| z * T::from_real(e));
                Self::new((&x_occ, &x_virt), (&w_occ, &w_virt), (&st, f), weight)
            })
            .collect()
    }

    /// Form one biorthogonal frame. Remove `\alpha` from the ket virtuals and
    /// `\beta` from the bra virtuals, then transform the ket remainders with `Q^{-1}`.
    /// # Arguments:
    /// - `bra`: Bra occupied and virtual orbitals.
    /// - `ket`: Ket occupied and virtual orbitals.
    /// - `operators`: AO overlap matrix and, when present, the one-body operator.
    /// - `weight`: Lagrange weight of this point.
    /// # Returns
    /// - `Option<Self>`: The intermediates, or `None` for a singular `{}^{xw}S_{oo}` or `Q`.
    fn new(
        bra: (&Array2<T>, &Array2<T>),
        ket: (&Array2<T>, &Array2<T>),
        operators: (&Array2<T>, Option<&Array2<T>>),
        weight: f64,
    ) -> Option<Self> {
        let ((x_occ, x_virt), (w_occ, w_virt), (s, f)) = (bra, ket, operators);
        let (o, v) = (x_occ.ncols(), x_virt.ncols());
        let x_occ_h = adjoint(x_occ);

        // Biorthogonal ket occupied orbitals, `|{}^w\bar\psi_k\rangle = \sum_j |{}^w\psi_j\rangle G_{jk}`.
        let s_oo = x_occ_h.dot(s).dot(w_occ);
        let d = s_oo.det().ok()?;
        let g = s_oo.inv().ok()?;
        let w_bar_occ = w_occ.dot(&g);

        // `|{}^w q_b\rangle = |{}^w\psi_b\rangle - \sum_i |{}^w\bar\psi_i\rangle \alpha_{ib}`.
        // `\langle{}^x\bar\psi_a| = \langle{}^x\psi_a| - \sum_i \beta_{ai}\langle{}^x\psi_i|`.
        let alpha = x_occ_h.dot(s).dot(w_virt);
        let beta = adjoint(x_virt).dot(s).dot(&w_bar_occ);
        let w_q = w_virt - &w_bar_occ.dot(&alpha);
        let x_bar_virt_h = adjoint(&(x_virt - &x_occ.dot(&adjoint(&beta))));

        // Biorthogonal ket virtual remainders, `{}^w\bar C_v = {}^w q Q^{-1}`.
        let q = x_bar_virt_h.dot(s).dot(&w_q);
        let w_bar_virt = w_q.dot(&q.inv().ok()?);

        // One-body operator in the biorthogonal frame, blocks `[[bar_f_oo, bar_f_ov], [bar_f_vo, bar_f_vv]]`.
        let bar_f = f.map(|f| {
            let mut bar_f = Array2::<T>::zeros((o + v, o + v));
            bar_f
                .slice_mut(s![..o, ..o])
                .assign(&x_occ_h.dot(f).dot(&w_bar_occ));
            bar_f
                .slice_mut(s![..o, o..])
                .assign(&x_occ_h.dot(f).dot(&w_bar_virt));
            bar_f
                .slice_mut(s![o.., ..o])
                .assign(&x_bar_virt_h.dot(f).dot(&w_bar_occ));
            bar_f
                .slice_mut(s![o.., o..])
                .assign(&x_bar_virt_h.dot(f).dot(&w_bar_virt));
            bar_f
        });

        Some(Self {
            scale: d * T::from_real(weight),
            g,
            alpha,
            beta,
            q,
            bar_f,
        })
    }

    /// Apply a spin factor to a batch of source vectors `C`. Transform the occupied
    /// indices first, `(C')_k^a = \sum_i G_{ik} C_i^a` and
    /// `(C')_{kl}^{ab} = \sum_{ij} G_{ik} G_{jl} C_{ij}^{ab}`. Lower the rank
    /// through `\alpha` and transform virtual indices with `Q` to obtain `\bar C`.
    /// Apply the orthogonal one-body rules with `\bar f` to form `\bar\sigma`.
    /// The bra transformation through `\beta` and multiplication by `{}^{xw}S`
    /// recover the original action. The overlap product uses `\bar C` in place of `\bar\sigma`.
    ///
    /// Occupied and virtual products on doubles commute. Pass A transforms the two
    /// occupied indices successively and applies the occupied part of `\bar\sigma`. Pass B transforms
    /// each virtual tile by `Q`, adds the virtual part and reads only the target doubles.
    /// # Arguments:
    /// - `points`: Extrapolation points of one spin and parent pair.
    /// - `c`: Ket string amplitudes of every vector.
    /// - `fock`: Whether `F C` is needed; when false it stays zero.
    /// - `doubles`: Target double replacements grouped by packed hole pair, each with its string
    ///   index and particle positions; empty when no double-replacement output is needed.
    /// # Returns
    /// - `(StringAmplitudes<R>, StringAmplitudes<R>)`: `F C` and `S C`.
    fn apply<R>(
        points: &[Self],
        c: &StringAmplitudes<R>,
        fock: bool,
        doubles: &[Vec<(usize, usize, usize)>],
    ) -> (StringAmplitudes<R>, StringAmplitudes<R>)
    where
        R: NOCIScalar + From<T>,
    {
        let (o, nb, v) = c.c1.dim();
        let zero = R::from_real(0.0);
        let one = R::one();
        let half = R::from_real(0.5);

        // Occupied pairs `k < l` in packed order `p = l(l-1)/2 + k`.
        let pairs = (0..o)
            .flat_map(|l| (0..l).map(move |k| (k, l)))
            .collect::<Vec<_>>();
        let npair = pairs.len();

        // Outputs, with their doubles indexed by target string up to the last double. Each group
        // lists its strings in ascending order, so the last double ends one of the groups.
        let ntarget = doubles
            .iter()
            .filter_map(|group| group.last())
            .map(|&(k, _, _)| k + 1)
            .max()
            .unwrap_or(0);

        let mut sf = StringAmplitudes::zeros((o, v), nb, false);
        let mut ss = StringAmplitudes::zeros((o, v), nb, false);
        sf.d2 = vec![zero; ntarget];
        ss.d2 = vec![zero; ntarget];

        // `\sum_{kb} x_{knb} m_{kb}` for every vector `n`.
        let traced = |x: &Array3<R>, m: &Array2<R>| {
            Array1::from_shape_fn(nb, |n| {
                x.index_axis(Axis(1), n)
                    .iter()
                    .zip(m.iter())
                    .fold(zero, |acc, (&xi, &mi)| acc + xi * mi)
            })
        };

        // `x_{knb} \leftarrow \sum_j m_{jk} x_{jnb}` as one product over the batch.
        let left = |m: &Array2<R>, x: &Array3<R>| {
            m.t()
                .dot(&x.view().into_shape((o, nb * v)).unwrap())
                .into_shape((o, nb, v))
                .unwrap()
        };

        // `x_{knb} \leftarrow \sum_c x_{knc} m_{bc}` as one product over the batch.
        let right = |x: &Array3<R>, m: &Array2<R>| {
            x.view()
                .into_shape((o * nb, v))
                .unwrap()
                .dot(&m.t())
                .into_shape((o, nb, v))
                .unwrap()
        };

        // `P(ij)P(ab)\, x_{ia} y_{bj} = x_{ia}y_{bj} - x_{ja}y_{bi} - x_{ib}y_{aj} + x_{jb}y_{ai}`.
        let outer =
            |x: ArrayView2<R>, y: &Array2<R>, (i, j): (usize, usize), (a, b): (usize, usize)| {
                x[(i, a)] * y[(b, j)] - x[(j, a)] * y[(b, i)] - x[(i, b)] * y[(a, j)]
                    + x[(j, b)] * y[(a, i)]
            };

        for point in points {
            let cast = |a: ArrayView2<T>| a.mapv(<R as From<T>>::from);
            let (g, alpha, beta, q) = (
                cast(point.g.view()),
                cast(point.alpha.view()),
                cast(point.beta.view()),
                cast(point.q.view()),
            );

            // Operator blocks, for points with a one-body operator when `F C` is needed.
            let blocks = point.bar_f.as_ref().filter(|_| fock).map(|f| {
                let bar_f_oo = cast(f.slice(s![..o, ..o]));
                let bar_f_ov = cast(f.slice(s![..o, o..]));
                let bar_f_vo = cast(f.slice(s![o.., ..o]));
                let bar_f_vv = cast(f.slice(s![o.., o..]));
                let bar_e0 = bar_f_oo.diag().sum();

                (bar_f_oo, bar_f_ov, bar_f_vo, bar_f_vv, bar_e0)
            });

            // Ket singles: `G` on the occupied index, `(C')_{knb} = \sum_j G_{jk} C_{jnb}`.
            let mut c1_prime = left(&g, &c.c1);

            // Pass A. The occupied part of `\bar\sigma_{ij}^{ab}` commutes with the
            // virtual transformations by `Q`, so apply it to `(C')_{ij}^{ab}` here.
            let occupied = blocks
                .as_ref()
                .map(|(bar_f_oo, _, _, _, bar_e0)| (bar_f_oo, *bar_e0));
            let (c2_prime, m2) = c.occupied_doubles(&pairs, &g, occupied);

            // `z_{ka} = \sum_{lb} (C')_{klab}\alpha_{lb}` and, for `F C`, the contraction of
            // `\bar C_{klcd}` with `\bar f_{ov}` through `\bar f_{ov}Q`, as one product
            // `\sum_{bp} (C')_{abp} (E_p x_b)_k` with `x = \alpha` and `x = (\bar f_{ov}Q)`.
            // Here `E_p` is the antisymmetric unit matrix for the occupied pair `p=(k,l)`.
            let contracted = c2_prime.as_ref().map(|c2_prime| {
                let bar_f_ov_q = blocks
                    .as_ref()
                    .map(|(_, bar_f_ov, _, _, _)| bar_f_ov.dot(&q));
                let width = if bar_f_ov_q.is_some() { 2 * o } else { o };

                // Row `(b, p)` holds `E_p x_b`: `x_{lb}` at `k` and `-x_{kb}` at `l`.
                let mut e = Array2::from_elem((v * npair, width), zero);
                for b in 0..v {
                    for (p, &(k, l)) in pairs.iter().enumerate() {
                        let mut row = e.row_mut(b * npair + p);
                        row[k] = alpha[(l, b)];
                        row[l] = -alpha[(k, b)];
                        if let Some(ft) = &bar_f_ov_q {
                            row[o + k] = ft[(l, b)];
                            row[o + l] = -ft[(k, b)];
                        }
                    }
                }

                c2_prime.view().into_shape((v, v * npair)).unwrap().dot(&e)
            });

            // Ket: lower the rank through `\alpha`, then carry the virtual index through `Q`,
            // `\bar C_{knd} = \sum_b ((C')_{knb} + z_{kb}) Q_{db}`, with `z` for the single vector.
            let mut bar_c0 = &c.c0 + &traced(&c1_prime, &alpha);
            if let Some(zy) = &contracted {
                let z = zy.slice(s![.., ..o]).t().to_owned();
                bar_c0[0] += half * (&z * &alpha).sum();
                c1_prime.index_axis_mut(Axis(1), 0).scaled_add(one, &z);
            }

            let bar_c1 = right(&c1_prime, &q);

            // Apply the Slater-Condon rules of `elements::orthogonal` to whole batches.
            // `\bar\sigma^n_0 = \bar e_0 \bar C^n_0 + \sum_{kc} \bar f_{kc} \bar C_{knc}`,
            // `\bar\sigma_{ina} = \bar f_{ai} \bar C^n_0 + \bar e_0 \bar C_{ina}
            //  + \sum_c \bar f_{ac} \bar C_{inc} - \sum_k \bar f_{ki} \bar C_{kna}
            //  + [n=0] \sum_{kc} \bar f_{kc} \bar C_{ikac}`, with the last term from pass A
            // as `\sum_{b} Q_{ab} \sum_{kc} (C')_{ikbc} (\bar f_{ov}Q)_{kc}`.
            let bar_sigma =
                blocks
                    .as_ref()
                    .map(|(bar_f_oo, bar_f_ov, bar_f_vo, bar_f_vv, bar_e0)| {
                        let bar_sigma0 = bar_c0.mapv(|z| *bar_e0 * z) + traced(&bar_c1, bar_f_ov);
                        let mut bar_sigma1 = Array3::from_shape_fn((o, nb, v), |(i, n, a)| {
                            bar_f_vo[(a, i)] * bar_c0[n]
                        }) + bar_c1.mapv(|z| z * *bar_e0)
                            + right(&bar_c1, bar_f_vv)
                            - left(bar_f_oo, &bar_c1);

                        if let Some(zy) = &contracted {
                            let y = zy.slice(s![.., o..]).t().dot(&q.t());
                            bar_sigma1.index_axis_mut(Axis(1), 0).scaled_add(one, &y);
                        }

                        (bar_sigma0, bar_sigma1)
                    });

            // Back-transform the bra and include `{}^{xw}S` in the interpolation weight.
            // `{}^{xw}\sigma_i^a = {}^{xw}S (\bar\sigma_i^a + \beta_{ai}\bar\sigma_0)`.
            // Use the same transformation with `\bar C` for the overlap.
            let scale = <R as From<T>>::from(point.scale);
            let raise = |out: &mut StringAmplitudes<R>, x0: &Array1<R>, x1: &Array3<R>| {
                out.c0.scaled_add(scale, x0);
                Zip::indexed(&mut out.c1)
                    .and(x1)
                    .for_each(|(i, n, a), c, &x| *c += scale * (x + beta[(a, i)] * x0[n]));
            };

            if let Some((bar_sigma0, bar_sigma1)) = &bar_sigma {
                raise(&mut sf, bar_sigma0, bar_sigma1);
            }
            raise(&mut ss, &bar_c0, &bar_c1);

            if doubles.is_empty() {
                continue;
            }

            // Pass B, one hole pair `ij` at a time: `\bar C_{ij} = Q (C')_{ij} Q^T`, and for `F C`
            // `\bar\sigma_{ij} = Q m_{ij} Q^T + V - V^T + P(ij)P(ab) \bar C_{ia} \bar f_{bj}` with
            // `V = \bar C_{ij} \bar f_{vv}^T`. Each tile is raised,
            // `w_{ijab} = x_{ijab} + P(ij)P(ab) x_{ia}\beta_{bj}
            //  + x_0 (\beta_{ai}\beta_{bj} - \beta_{aj}\beta_{bi})`,
            // and read at the target strings with holes `ij`.
            let bar_c1 = bar_c1.index_axis(Axis(1), 0);
            let bar_sigma01 = bar_sigma
                .as_ref()
                .map(|(bar_sigma0, bar_sigma1)| (bar_sigma0[0], bar_sigma1.index_axis(Axis(1), 0)));

            // Tiles reused for every pair.
            let mut half_tile = Array2::from_elem((v, v), zero);
            let mut bar_c2 = Array2::from_elem((v, v), zero);
            let mut qm = Array2::from_elem((v, v), zero);
            let mut vv = Array2::from_elem((v, v), zero);
            for (p, group) in doubles.iter().enumerate() {
                if group.is_empty() {
                    continue;
                }

                let (i, j) = pairs[p];

                // The tiles, zero when the ket has no doubles.
                if let Some(c2_prime) = &c2_prime {
                    let tp = c2_prime.slice(s![.., .., p]);
                    general_mat_mul(one, &q, &tp, zero, &mut half_tile);
                    general_mat_mul(one, &half_tile, &q.t(), zero, &mut bar_c2);
                }
                if let (Some(m2), Some((_, _, _, bar_f_vv, _))) = (&m2, &blocks) {
                    let mp = m2.slice(s![.., .., p]);
                    general_mat_mul(one, &q, &mp, zero, &mut half_tile);
                    general_mat_mul(one, &half_tile, &q.t(), zero, &mut qm);
                    general_mat_mul(one, &bar_c2, &bar_f_vv.t(), zero, &mut vv);
                }

                // Raised tiles at the target strings.
                for &(k, a, b) in group {
                    let pair = beta[(a, i)] * beta[(b, j)] - beta[(a, j)] * beta[(b, i)];
                    let ws =
                        bar_c2[(a, b)] + outer(bar_c1, &beta, (i, j), (a, b)) + bar_c0[0] * pair;
                    ss.d2[k] += scale * ws;

                    if let (Some((bar_sigma0, bar_sigma1)), Some((_, _, bar_f_vo, _, _))) =
                        (&bar_sigma01, &blocks)
                    {
                        let wf = qm[(a, b)] + vv[(a, b)] - vv[(b, a)]
                            + outer(bar_c1, bar_f_vo, (i, j), (a, b))
                            + outer(bar_sigma1.view(), &beta, (i, j), (a, b))
                            + *bar_sigma0 * pair;
                        sf.d2[k] += scale * wf;
                    }
                }
            }
        }

        (sf, ss)
    }
}

impl<R: NOCIScalar> StringAmplitudes<R> {
    /// Zero amplitudes for a batch of vectors, with room for doubles when requested.
    /// # Arguments:
    /// - `dims`: Numbers of occupied and virtual orbitals.
    /// - `batch`: Number of vectors `N`.
    /// - `doubles`: Whether double replacements are held, for a single vector only.
    /// # Returns
    /// - `Self`: Zero amplitudes.
    fn zeros(
        dims: (usize, usize),
        batch: usize,
        doubles: bool,
    ) -> Self {
        let (o, v) = dims;
        let zero = R::from_real(0.0);
        let npair = o * o.saturating_sub(1) / 2;

        Self {
            c0: Array1::from_elem(batch, zero),
            c1: Array3::from_elem((o, batch, v), zero),
            c2: doubles.then(|| Array3::from_elem((v, v, npair), zero)),
            d2: Vec::new(),
        }
    }

    /// Collect amplitudes given per vector and parent-local string ID. The determinant of a string
    /// differs from the in-place replacements of its parent reference by the string's phase.
    /// # Arguments:
    /// - `dims`: Numbers of occupied and virtual orbitals.
    /// - `slots`: Slots of the parent's spin strings.
    /// - `batch`: Number of vectors `N`.
    /// - `values`: Vector index, string ID and amplitude.
    /// - `doubles`: Whether double replacements may be present, for a single vector only.
    /// # Returns
    /// - `Self`: Amplitudes in tensor form.
    fn gather(
        dims: (usize, usize),
        slots: &[StringSlot],
        batch: usize,
        values: Vec<(usize, usize, R)>,
        doubles: bool,
    ) -> Self {
        let mut out = Self::zeros(dims, batch, doubles);

        for (k, id, value) in values {
            let slot = &slots[id];
            let value = value * R::from_real(slot.phase);
            let ([i, j], [a, b]) = (slot.holes, slot.particles);
            match slot.rank {
                0 => out.c0[k] += value,
                1 => out.c1[(i, k, a)] += value,
                _ => {
                    let c2 = out
                        .c2
                        .as_mut()
                        .expect("doubles requested for double replacements");
                    let p = j * (j - 1) / 2 + i;
                    c2[(a, b, p)] += value;
                    c2[(b, a, p)] -= value;
                }
            }
        }

        out
    }

    /// Transform the occupied indices of `C_{ij}^{ab}` successively,
    /// `(C')_{kl}^{ab} = \sum_j G_{jl} \sum_i G_{ik} C_{ij}^{ab}`.
    /// For a one-body product also form the occupied contribution to `\bar\sigma`
    /// before transforming either virtual index,
    /// `m_{ij}^{ab} = \bar e_0 (C')_{ij}^{ab}
    /// - \sum_k [\bar f_{ki}(C')_{kj}^{ab} + \bar f_{kj}(C')_{ik}^{ab}]`.
    /// These occupied contractions cost `\mathcal O(o^3v^2)` for one spin.
    /// The virtual transformations by `Q` add `\mathcal O(o^2v^3)`.
    /// # Arguments:
    /// - `self`: Ket amplitudes with the occupied pairs packed in the last dimension.
    /// - `pairs`: Occupied indices `i < j` in packed order.
    /// - `g`: Inverse occupied overlap `G = ({}^{xw}S_{oo})^{-1}`.
    /// - `fock`: The block `\bar f_{oo}` and its trace `\bar e_0`, absent for overlap products.
    /// # Returns
    /// - The transformed doubles and optional one-body contribution, both indexed by
    ///   `[a, b, p]` with `p = j(j-1)/2 + i`. Both are absent if the ket has no doubles.
    fn occupied_doubles(
        &self,
        pairs: &[(usize, usize)],
        g: &Array2<R>,
        fock: Option<(&Array2<R>, R)>,
    ) -> (Option<Array3<R>>, Option<Array3<R>>) {
        let Some(c2) = &self.c2 else {
            return (None, None);
        };
        let (o, v) = (g.nrows(), c2.dim().0);
        if pairs.is_empty() || v < 2 {
            return (None, None);
        }

        // Only `a < b` is independent. Keep the virtual pair between the two occupied
        // indices so each contraction can flatten the other two axes into one.
        let virtuals = (0..v)
            .flat_map(|a| (a + 1..v).map(move |b| (a, b)))
            .collect::<Vec<_>>();
        let mut c2_prime = Array3::<R>::zeros(c2.raw_dim());
        let mut m2 = fock.map(|_| Array3::<R>::zeros(c2.raw_dim()));
        let (one, zero) = (R::one(), R::from_real(0.0));

        for block in virtuals.chunks((OCCBLOCK / (o * o)).max(1)) {
            let n = block.len();
            let mut c = Array3::<R>::zeros((o, n, o));
            for (u, &(a, b)) in block.iter().enumerate() {
                for (p, &(i, j)) in pairs.iter().enumerate() {
                    let value = c2[(a, b, p)];
                    c[(i, u, j)] = value;
                    c[(j, u, i)] = -value;
                }
            }

            // `(C')^{ab} = G^T C^{ab} G`. Both transposes below are ordinary
            // transposes, including for complex orbitals.
            let mut work = g.t().dot(&c.view().into_shape((o, n * o)).unwrap());
            general_mat_mul(
                one,
                &work.view().into_shape((o * n, o)).unwrap(),
                g,
                zero,
                &mut c.view_mut().into_shape((o * n, o)).unwrap(),
            );

            // Reuse the first product for `W_{ij}^{ab} = \sum_k \bar f_{ki} (C')_{kj}^{ab}`.
            // Antisymmetry gives the second occupied term as `+W_{ji}^{ab}`.
            if let Some((bar_f_oo, _)) = fock {
                general_mat_mul(
                    one,
                    &bar_f_oo.t(),
                    &c.view().into_shape((o, n * o)).unwrap(),
                    zero,
                    &mut work,
                );
            }

            // Restore `(C')_{ij}^{ba} = -(C')_{ij}^{ab}` for the virtual contractions.
            let work = work.into_shape((o, n, o)).unwrap();
            for (u, &(a, b)) in block.iter().enumerate() {
                for (p, &(i, j)) in pairs.iter().enumerate() {
                    let value = c[(i, u, j)];
                    c2_prime[(a, b, p)] = value;
                    c2_prime[(b, a, p)] = -value;
                    if let (Some((_, bar_e0)), Some(m)) = (fock, &mut m2) {
                        let occupied = bar_e0 * value - work[(i, u, j)] + work[(j, u, i)];
                        m[(a, b, p)] = occupied;
                        m[(b, a, p)] = -occupied;
                    }
                }
            }
        }

        (Some(c2_prime), m2)
    }

    /// Read the applied amplitude of one target string of one vector in the determinant convention
    /// of the spin strings. Double replacements are read from the target-string doubles.
    /// # Arguments:
    /// - `slot`: Slot of the string to read.
    /// - `k`: Vector in the batch.
    /// - `id`: Its index among the target strings.
    /// # Returns
    /// - `R`: Its amplitude.
    fn read(
        &self,
        slot: &StringSlot,
        k: usize,
        id: usize,
    ) -> R {
        let (i, a) = (slot.holes[0], slot.particles[0]);
        let value = match slot.rank {
            0 => self.c0[k],
            1 => self.c1[(i, k, a)],
            _ => self.d2[id],
        };

        value * R::from_real(slot.phase)
    }
}

/// Whether an ordered parent pair `QP` can be applied in contraction form: both parents' determinants
/// have at most `CONTRACTRANK` replacements in total. A same-parent pair is the special case whose
/// frame is the parent's own: for orthonormal orbitals `{}^{xw}S_{oo} = I`, so `G = I`, `\alpha = \beta = 0`,
/// `Q = I` and a single point, and the orthogonal one-body rules apply directly.
/// # Arguments:
/// - `spin`: Shared determinant-space factorisation.
/// - `parents`: Target parent `Q` and source parent `P`.
/// # Returns
/// - `bool`: Whether the class decomposition of the contraction form covers the pair.
pub(super) fn contractible(
    spin: &SpinFactorisation,
    parents: (usize, usize),
) -> bool {
    let (target_parent, source_parent) = parents;
    let within = |p: usize| {
        let parent = &spin.parents[p];
        parent
            .entries
            .iter()
            .all(|e| parent.aslots[e.a].rank + parent.bslots[e.b].rank <= CONTRACTRANK)
    };
    within(target_parent) && within(source_parent)
}
