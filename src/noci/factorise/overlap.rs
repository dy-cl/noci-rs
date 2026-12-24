// noci/factorise/overlap.rs

// Standard library imports.
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

// External crate imports.
use rayon::prelude::*;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{
    AuxiliaryIndex, AuxiliarySpace, AuxiliarySpinStringIndex, NOCIIndex, SpinStringData,
    SpinStringPair,
};
use crate::elements::nonorthogonalwicks::{
    OverlapFactor, SpinFactorRow, SpinStringSources, WickScratchSpin, WicksPairView,
    xw_spin_factor_row,
};
use crate::elements::{DetPair, NOCIData, Overlap, calculate_pairs};
use crate::input::SNOCIStorage;
use crate::maths::dot_f64;

// Parent/sibling imports.
use super::contracted::{CONTRACTRANK, ContractedPair};
use super::storage::{OverlapFactorStorage, OverlapStoragePlan};
use super::{SpinFactorisation, ordered_parent_pair};

#[derive(Clone, Copy)]
struct SpinUpdate {
    /// Active source a position for this sparse entry.
    apos: usize,
    /// Active source b position for this sparse entry.
    bpos: usize,
    /// `Sparse pre-overlap update value \Delta_\Omega.`
    dn: f64,
}

struct ParentUpdates {
    /// `Source parent P for all sparse D^P_{ab} entries.`
    parent: usize,
    /// `Sparse non-zero entries of D^P_{ab}.`
    entries: Vec<SpinUpdate>,
    /// Retained determinant identities aligned one-to-one with `entries`.
    dets: Vec<usize>,
    /// Active source a spin-string IDs for this application.
    aids: Vec<usize>,
    /// Active source b spin-string IDs for this application.
    bids: Vec<usize>,
    /// Source-parent a ID to active position map.
    apos: Vec<usize>,
    /// Source-parent b ID to active position map.
    bpos: Vec<usize>,
}

struct AuxiliaryParentUpdates {
    /// Parent `P` whose MO basis defines every auxiliary determinant.
    parent: usize,
    /// Sparse `\chi^P_{ab}` entries using active source spin-string positions.
    entries: Vec<SpinUpdate>,
    /// Canonical parent-local alpha spin-string IDs for active sources.
    aids: Vec<usize>,
    /// Canonical parent-local beta spin-string IDs for active sources.
    bids: Vec<usize>,
    /// Canonical alpha spin-string ID to active source position.
    apos: Vec<usize>,
    /// Canonical beta spin-string ID to active source position.
    bpos: Vec<usize>,
}

/// Borrowed sparse numerical source used by blocked overlap contractions.
#[derive(Clone, Copy)]
struct FactorisedSource<'a> {
    /// Sparse amplitudes and active spin-string positions.
    entries: &'a [SpinUpdate],
    /// Number of active alpha source spin strings.
    nalpha: usize,
    /// Number of active beta source spin strings.
    nbeta: usize,
}

#[derive(Clone, Copy)]
struct FactorisedFactors<'a> {
    /// Row-major alpha overlap factors.
    alpha: &'a [f64],
    /// Row-major beta overlap factors.
    beta: &'a [f64],
    /// Number of source columns in the alpha factor table.
    alpha_stride: usize,
    /// Number of source columns in the beta factor table.
    beta_stride: usize,
    /// Optional persistent target alpha spin-string IDs.
    target_alpha_ids: Option<&'a [usize]>,
    /// Optional persistent target beta spin-string IDs.
    target_beta_ids: Option<&'a [usize]>,
    /// Optional persistent source alpha spin-string IDs.
    source_alpha_ids: Option<&'a [usize]>,
    /// Optional persistent source beta spin-string IDs.
    source_beta_ids: Option<&'a [usize]>,
}

impl FactorisedFactors<'_> {
    /// Return `A^{QP}_{\bar a a}` for active target and source positions.
    /// # Arguments:
    /// - `self`: Factor-table view.
    /// - `target`: Active target alpha position.
    /// - `source`: Active source alpha position.
    /// # Returns
    /// - `f64`: Selected alpha overlap factor.
    #[inline(always)]
    fn alpha(
        &self,
        target: usize,
        source: usize,
    ) -> f64 {
        let target = self.target_alpha_ids.map_or(target, |ids| ids[target]);
        let source = self.source_alpha_ids.map_or(source, |ids| ids[source]);
        self.alpha[target * self.alpha_stride + source]
    }

    /// Return `B^{QP}_{\bar b b}` for active target and source positions.
    /// # Arguments:
    /// - `self`: Factor-table view.
    /// - `target`: Active target beta position.
    /// - `source`: Active source beta position.
    /// # Returns
    /// - `f64`: Selected beta overlap factor.
    #[inline(always)]
    fn beta(
        &self,
        target: usize,
        source: usize,
    ) -> f64 {
        let target = self.target_beta_ids.map_or(target, |ids| ids[target]);
        let source = self.source_beta_ids.map_or(source, |ids| ids[source]);
        self.beta[target * self.beta_stride + source]
    }

    /// Contract one active beta row with a contiguous intermediate vector.
    /// # Arguments:
    /// - `self`: Factor-table view.
    /// - `target`: Active target beta position.
    /// - `values`: Intermediate vector indexed by active source position.
    /// # Returns
    /// - `f64`: Dot product `sum_b B^{QP}_{\bar b b}U_b`.
    #[inline(always)]
    fn dot_beta(
        &self,
        target: usize,
        values: &[f64],
    ) -> f64 {
        if self.source_beta_ids.is_none() && self.target_beta_ids.is_none() {
            return dot_f64(
                values,
                &self.beta[target * self.beta_stride..(target + 1) * self.beta_stride],
            );
        }
        (0..values.len())
            .map(|source| values[source] * self.beta(target, source))
            .sum()
    }

    /// Contract one active alpha row with a contiguous intermediate vector.
    /// # Arguments:
    /// - `self`: Factor-table view.
    /// - `target`: Active target alpha position.
    /// - `values`: Intermediate vector indexed by active source position.
    /// # Returns
    /// - `f64`: Dot product `sum_a A^{QP}_{\bar a a}T_a`.
    #[inline(always)]
    fn dot_alpha(
        &self,
        target: usize,
        values: &[f64],
    ) -> f64 {
        if self.source_alpha_ids.is_none() && self.target_alpha_ids.is_none() {
            return dot_f64(
                &self.alpha[target * self.alpha_stride..(target + 1) * self.alpha_stride],
                values,
            );
        }
        (0..values.len())
            .map(|source| self.alpha(target, source) * values[source])
            .sum()
    }
}

#[derive(Clone, Copy)]
struct LocalTarget {
    /// `Rank-local population row receiving \delta N_w.`
    local: usize,
    /// Global determinant index w.
    det: usize,
    /// `Target-parent local a spin-string ID a_w.`
    a: usize,
    /// `Target-parent local b spin-string ID b_w.`
    b: usize,
}

#[derive(Clone, Copy)]
struct OrthogonalTarget {
    /// Rank-local population row for an orthogonal same-parent target.
    local: usize,
    /// Product of target determinant spin phases.
    phase: f64,
}

struct OrthogonalTargetGroup {
    /// Targets sharing this occupation pair.
    targets: Vec<OrthogonalTarget>,
}

struct LocalParentBlock {
    /// Target parent Q for all local rows in this block.
    parent: usize,
    /// Rank-local target rows in this parent block.
    targets: Vec<LocalTarget>,
    /// First rank-local row when target rows are contiguous.
    first_local: usize,
    /// Whether target local rows are consecutive in `populations`.
    contiguous_locals: bool,
    /// Active target a spin-string IDs.
    aids: Vec<usize>,
    /// Active target b spin-string IDs.
    bids: Vec<usize>,
    /// Target-parent a ID to active position map.
    apos: Vec<usize>,
    /// Target-parent b ID to active position map.
    bpos: Vec<usize>,
    /// Same-parent orthogonal occupation groups.
    orthogonal: Vec<OrthogonalTargetGroup>,
    /// Parent-local spin-string pair to target same-parent group position.
    opos: HashMap<(usize, usize), usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OverlapContraction {
    /// Factorise each target row before looping over sparse source updates.
    FactorisedRows,
    /// `Form T_{\bar a b} before applying B^{QP}_{\bar b_w b}.`
    AFirst,
    /// `Form U_{a\bar b} before applying A^{QP}_{\bar a_w a}.`
    BFirst,
}

/// Persistent same-spin overlap factors for one ordered cross-parent block `QP`.
pub(crate) struct OverlapFactorBlock {
    /// Number of target alpha-spin strings.
    pub(super) nta: usize,
    /// Number of target beta-spin strings.
    pub(super) ntb: usize,
    /// Number of source alpha-spin strings.
    pub(super) nsa: usize,
    /// Number of source beta-spin strings.
    pub(super) nsb: usize,
    /// Initial retained alpha factor-column count.
    retained_nsa: usize,
    /// Initial retained beta factor-column count.
    retained_nsb: usize,
    /// Raw overlap factor and optional proposal-CDF backing.
    factors: OverlapFactorStorage,
    /// Persistent alpha factor-column storage indexed by physical auxiliary spin-string ID.
    alpha_columns: Vec<usize>,
    /// Persistent beta factor-column storage indexed by physical auxiliary spin-string ID.
    beta_columns: Vec<usize>,
}

/// Representation of one ordered parent pair `QP` in the overlap products, chosen as for the
/// one-body operator.
enum OverlapBlock {
    /// Same-parent pair outside the contraction form, evaluated by the orthogonal or direct rules.
    Orthogonal,
    /// Cross-parent pair whose factors are regenerated on demand.
    Transient,
    /// Cross-parent pair with persistent factor tables.
    Factorised(OverlapFactorBlock),
    /// Pair in contraction form, same-parent or not, with factor tables only when proposal CDFs or
    /// auxiliary columns need them. A same-parent pair of an orthonormal parent has the identity
    /// frame and is applied by occupation matching.
    Contracted(Box<ContractedPair<f64>>, Option<OverlapFactorBlock>),
}

/// Cross-parent overlap factors indexed by ordered parent pair `QP`.
pub(crate) struct OverlapFactors {
    /// Parent-pair representations indexed as `Q * nparent + P`.
    blocks: Vec<OverlapBlock>,
}

struct OverlapContractionScratch {
    /// Temporary `A^{QP}_{\bar a a}` factor table.
    afac: Vec<f64>,
    /// Temporary `B^{QP}_{\bar b b}` factor table.
    bfac: Vec<f64>,
    /// Temporary blocked contraction table `T` or `U`.
    intermediate: Vec<f64>,
    /// Temporary per-target output values for one parent block.
    values: Vec<f64>,
    /// Reusable persistent alpha factor columns for active source spin strings.
    source_alpha_columns: Vec<usize>,
    /// Reusable persistent beta factor columns for active source spin strings.
    source_beta_columns: Vec<usize>,
    /// Cached target slice pointer used to validate reusable target blocks.
    cached_targets_ptr: *const usize,
    /// Cached target slice length used to validate reusable target blocks.
    cached_targets_len: usize,
    /// Reusable target-parent blocks for a fixed rank-local target list.
    target_blocks: Vec<LocalParentBlock>,
}

/// Reusable storage for one application of `S\Delta`.
pub(crate) struct OverlapScratch {
    /// Sparse retained updates grouped by source parent.
    updates: Vec<ParentUpdates>,
    /// Source parents touched by the current retained update list.
    active_parents: Vec<usize>,
    /// Shared target grouping and blocked-contraction workspace.
    contraction: OverlapContractionScratch,
}

/// Reusable BApply storage for exact sparse `B^\dagger\chi` application.
pub(crate) struct AuxiliaryOverlapScratch {
    /// Sparse auxiliary sources grouped by defining parent.
    updates: Vec<AuxiliaryParentUpdates>,
    /// Sources outside the retained single and double replacements, grouped by parent.
    remainder: Vec<AuxiliaryParentUpdates>,
    /// Sources within the retained single and double replacements, as alpha and beta string IDs
    /// with their amplitude, grouped by parent.
    retained: Vec<Vec<(usize, usize, f64)>>,
    /// Source parents touched by the current auxiliary residual.
    active_parents: Vec<usize>,
    /// Shared target grouping and blocked-contraction workspace.
    contraction: OverlapContractionScratch,
}

impl OverlapFactors {
    /// Count additional persistent factor columns materialised for BApply sources.
    /// # Arguments:
    /// - `self`: Persistent cross-parent overlap factors.
    /// # Returns:
    /// - `(usize, usize)`: Used additional alpha and beta columns across factor blocks.
    pub(crate) fn added_components(&self) -> (usize, usize) {
        (0..self.blocks.len()).filter_map(|k| self.tables(k)).fold(
            (0, 0),
            |(alpha, beta), block| {
                (
                    alpha + block.nsa - block.retained_nsa,
                    beta + block.nsb - block.retained_nsb,
                )
            },
        )
    }
    /// Measure the actual overlap-factor and proposal-CDF backing.
    /// # Arguments:
    /// - `self`: Persistent cross-parent factor blocks.
    /// # Returns:
    /// - `(usize, usize)`: Factor and CDF backing bytes, counting each block once.
    pub(crate) fn storage_bytes(&self) -> (usize, usize) {
        (0..self.blocks.len()).filter_map(|k| self.tables(k)).fold(
            (0, 0),
            |(tables, cdfs), block| {
                let (alpha, beta, acdf, bcdf) = block.factors.factors();
                (
                    tables + (alpha.len() + beta.len()) * std::mem::size_of::<f64>(),
                    cdfs + (acdf.len() + bcdf.len()) * std::mem::size_of::<f64>(),
                )
            },
        )
    }

    /// Return the persistent factor block for ordered parent pair `QP`.
    /// # Arguments:
    /// - `self`: Persistent overlap factors.
    /// - `nparent`: Number of parent references in the spin factorisation.
    /// - `target_parent`: Target parent `Q`.
    /// - `source_parent`: Source parent `P`.
    /// # Returns:
    /// - `Option<&OverlapFactorBlock>`: Cross-parent factor block when present.
    pub(crate) fn block(
        &self,
        nparent: usize,
        target_parent: usize,
        source_parent: usize,
    ) -> Option<&OverlapFactorBlock> {
        self.tables(target_parent * nparent + source_parent)
    }

    /// Return the contraction form of ordered parent pair `QP`.
    /// # Arguments:
    /// - `self`: Overlap factors.
    /// - `nparent`: Number of parent references in the spin factorisation.
    /// - `target_parent`: Target parent `Q`.
    /// - `source_parent`: Source parent `P`.
    /// # Returns
    /// - `Option<&ContractedPair<f64>>`: The contracted pair when the pair is in contraction form.
    fn contracted(
        &self,
        nparent: usize,
        target_parent: usize,
        source_parent: usize,
    ) -> Option<&ContractedPair<f64>> {
        match &self.blocks[target_parent * nparent + source_parent] {
            OverlapBlock::Contracted(pair, _) => Some(pair),
            _ => None,
        }
    }

    /// Return the factor tables of one parent pair, whether held alone or beside its contraction
    /// form.
    /// # Arguments:
    /// - `self`: Overlap factors.
    /// - `pair`: Parent-pair index `Q * nparent + P`.
    /// # Returns
    /// - `Option<&OverlapFactorBlock>`: The factor tables when present.
    fn tables(
        &self,
        pair: usize,
    ) -> Option<&OverlapFactorBlock> {
        match &self.blocks[pair] {
            OverlapBlock::Factorised(tables) | OverlapBlock::Contracted(_, Some(tables)) => {
                Some(tables)
            }
            _ => None,
        }
    }

    /// Return the mutable persistent factor block for ordered parent pair `QP`.
    /// # Arguments:
    /// - `self`: Persistent overlap factors.
    /// - `nparent`: Number of parent references in the spin factorisation.
    /// - `target_parent`: Target parent `Q`.
    /// - `source_parent`: Source parent `P`.
    /// # Returns
    /// - `Option<&mut OverlapFactorBlock>`: Mutable factor block when present.
    pub(crate) fn block_mut(
        &mut self,
        nparent: usize,
        target_parent: usize,
        source_parent: usize,
    ) -> Option<&mut OverlapFactorBlock> {
        match &mut self.blocks[target_parent * nparent + source_parent] {
            OverlapBlock::Factorised(tables) | OverlapBlock::Contracted(_, Some(tables)) => {
                Some(tables)
            }
            _ => None,
        }
    }
}

impl OverlapFactorBlock {
    /// Return `Z_A^{QP}(a_x)` from the source-major alpha CDF.
    /// # Arguments:
    /// - `self`: Ordered parent-pair factor block.
    /// - `source_a`: Source alpha spin string `a_x`.
    /// # Returns:
    /// - `f64`: Absolute alpha-column sum.
    pub(crate) fn alpha_total(
        &self,
        source_a: usize,
    ) -> f64 {
        let (_, _, acdf, _) = self.factors.factors();
        if acdf.is_empty() {
            0.0
        } else {
            acdf[source_a * self.nta + self.nta - 1]
        }
    }

    /// Return `Z_B^{QP}(b_x)` from the source-major beta CDF.
    /// # Arguments:
    /// - `self`: Ordered parent-pair factor block.
    /// - `source_b`: Source beta spin string `b_x`.
    /// # Returns:
    /// - `f64`: Absolute beta-column sum.
    pub(crate) fn beta_total(
        &self,
        source_b: usize,
    ) -> f64 {
        let (_, _, _, bcdf) = self.factors.factors();
        if bcdf.is_empty() {
            0.0
        } else {
            bcdf[source_b * self.ntb + self.ntb - 1]
        }
    }

    /// Return `|A^{QP}_{a_w a_x}B^{QP}_{b_w b_x}|`.
    /// # Arguments:
    /// - `self`: Ordered parent-pair factor block.
    /// - `target_a`: Target alpha spin string `a_w`.
    /// - `target_b`: Target beta spin string `b_w`.
    /// - `source_a`: Source alpha spin string `a_x`.
    /// - `source_b`: Source beta spin string `b_x`.
    /// # Returns:
    /// - `f64`: Absolute factorised determinant overlap.
    pub(crate) fn factor_abs(
        &self,
        target_a: usize,
        target_b: usize,
        source_a: usize,
        source_b: usize,
    ) -> f64 {
        let (afac, bfac, _, _) = self.factors.factors();
        (afac[target_a * self.nsa + source_a] * bfac[target_b * self.nsb + source_b]).abs()
    }

    /// Sample a target alpha spin string from one source-major CDF row.
    /// # Arguments:
    /// - `self`: Ordered parent-pair factor block.
    /// - `source_a`: Source alpha spin string `a_x`.
    /// - `draw`: Uniform draw in `[0,Z_A)`.
    /// # Returns:
    /// - `usize`: Sampled target alpha spin string.
    pub(crate) fn sample_alpha(
        &self,
        source_a: usize,
        draw: f64,
    ) -> usize {
        let (_, _, acdf, _) = self.factors.factors();
        let row = &acdf[source_a * self.nta..(source_a + 1) * self.nta];
        row.partition_point(|&value| value <= draw)
            .min(self.nta - 1)
    }

    /// Sample a target beta spin string from one source-major CDF row.
    /// # Arguments:
    /// - `self`: Ordered parent-pair factor block.
    /// - `source_b`: Source beta spin string `b_x`.
    /// - `draw`: Uniform draw in `[0,Z_B)`.
    /// # Returns:
    /// - `usize`: Sampled target beta spin string.
    pub(crate) fn sample_beta(
        &self,
        source_b: usize,
        draw: f64,
    ) -> usize {
        let (_, _, _, bcdf) = self.factors.factors();
        let row = &bcdf[source_b * self.ntb..(source_b + 1) * self.ntb];
        row.partition_point(|&value| value <= draw)
            .min(self.ntb - 1)
    }
}

impl SpinFactorisation {
    /// Construct persistent cross-parent factors for factorised overlap application.
    /// The factor tables store `S_{wx} = A^{QP}_{a_w a_x}B^{QP}_{b_w b_x}` inputs once for
    /// every ordered cross-parent block, and optionally build source-major CDFs for excitation
    /// generation.
    /// # Arguments:
    /// - `self`: Immutable sparse overlap action plan.
    /// - `data`: Shared NOCI data containing fixed Wick intermediates.
    /// - `cache`: Directory for persistent file-backed factor blocks.
    /// - `rank`: MPI rank used in factor-cache filenames.
    /// - `storage`: Requested persistent factor-table storage backend.
    /// - `uses`: Whether the tables also serve overlap-weighted proposal CDFs, which are then
    ///   built, and BApply auxiliary columns. Pairs in contraction form need tables only for these.
    /// # Returns:
    /// - `OverlapFactors`: Persistent cross-parent factor tables, or transient markers for `none`,
    ///   and the pairs in contraction form.
    pub(crate) fn build_overlap_factors(
        &self,
        data: &NOCIData<'_, f64>,
        cache: &Path,
        rank: i32,
        storage: SNOCIStorage,
        uses: (bool, bool),
    ) -> OverlapFactors {
        let (build_cdfs, auxiliary) = uses;
        let nparent = self.parents.len();

        // Pairs within single and double replacements, same-parent or not, are applied in
        // contraction form.
        let contracted = (0..nparent * nparent)
            .map(|k| ContractedPair::new((k / nparent, k % nparent), self, data, None))
            .collect::<Vec<_>>();

        // Allocate one optional factor block per ordered parent pair and select its backend.
        let mut factor_blocks = (0..nparent * nparent).map(|_| None).collect::<Vec<_>>();
        let mut storage_plan = OverlapStoragePlan::new(cache, rank, storage);
        // Persistent tables require enabled Wick intermediates and a RAM or disk backend.
        if !matches!(storage, SNOCIStorage::None)
            && data.input.wicks.enabled
            && let Some(wicks) = data.wicks
        {
            // Build every nonempty ordered cross-parent block `Q <- P` independently.
            for target_parent in 0..nparent {
                let target = &self.parents[target_parent];
                if target.entries.is_empty() {
                    continue;
                }

                for source_parent in 0..nparent {
                    // Equal-parent overlaps are occupation matches and need no factor table, nor do
                    // contracted pairs unless the tables serve sampling or auxiliary columns.
                    let pair = target_parent * nparent + source_parent;
                    if target_parent == source_parent
                        || (contracted[pair].is_some() && !build_cdfs && !auxiliary)
                    {
                        continue;
                    }

                    let source = &self.parents[source_parent];
                    if source.entries.is_empty() {
                        continue;
                    }

                    // Resolve spin-string dimensions, Wick orientation, and checked storage sizes.
                    let nta = target.areps.len();
                    let ntb = target.breps.len();
                    let nsa = source.areps.len();
                    let nsb = source.breps.len();
                    let (lp, gp, target_left) =
                        ordered_parent_pair(self, target_parent, source_parent);
                    let pair = wicks.pair(lp, gp);
                    let na = nta
                        .checked_mul(nsa)
                        .expect("alpha overlap factor length overflow");
                    let nb = ntb
                        .checked_mul(nsb)
                        .expect("beta overlap factor length overflow");
                    let mut factors =
                        storage_plan.allocate(target_parent, source_parent, na, nb, build_cdfs);

                    // Materialise `A^{QP}` for all retained alpha target/source spin strings.
                    {
                        let (afac, _, _, _) = factors.factors_mut();
                        build_spin_overlap_factors(
                            &pair,
                            (target.areps.as_slice(), &source.a_sources),
                            0..nta,
                            target_left,
                            true,
                            afac,
                        );
                    }
                    factors.flush();

                    // Materialise the corresponding retained beta table `B^{QP}`.
                    {
                        let (_, bfac, _, _) = factors.factors_mut();
                        build_spin_overlap_factors(
                            &pair,
                            (target.breps.as_slice(), &source.b_sources),
                            0..ntb,
                            target_left,
                            false,
                            bfac,
                        );
                    }
                    factors.flush();

                    // Convert source columns into cumulative `|A|` and `|B|` proposal weights.
                    if build_cdfs {
                        let (afac, bfac, acdf, bcdf) = factors.factors_mut();
                        for sa in 0..nsa {
                            let mut sum = 0.0;
                            for ta in 0..nta {
                                sum += afac[ta * nsa + sa].abs();
                                acdf[sa * nta + ta] = sum;
                            }
                        }

                        for sb in 0..nsb {
                            let mut sum = 0.0;
                            for tb in 0..ntb {
                                sum += bfac[tb * nsb + sb].abs();
                                bcdf[sb * ntb + tb] = sum;
                            }
                        }
                    }
                    factors.flush();

                    // Publish dimensions, storage, and identity maps for retained source columns.
                    factor_blocks[target_parent * nparent + source_parent] =
                        Some(OverlapFactorBlock {
                            nta,
                            ntb,
                            nsa,
                            nsb,
                            retained_nsa: nsa,
                            retained_nsb: nsb,
                            factors,
                            alpha_columns: Vec::new(),
                            beta_columns: Vec::new(),
                        });
                }
            }
        }

        // Combine the contraction form and the tables into one representation per pair.
        let blocks = contracted
            .into_iter()
            .zip(factor_blocks)
            .enumerate()
            .map(|(k, block)| match block {
                (Some(pair), tables) => OverlapBlock::Contracted(Box::new(pair), tables),
                _ if k / nparent == k % nparent => OverlapBlock::Orthogonal,
                (None, Some(tables)) => OverlapBlock::Factorised(tables),
                (None, None) => OverlapBlock::Transient,
            })
            .collect();

        OverlapFactors { blocks }
    }

    /// Materialise persistent factor columns for active auxiliary source spin strings.
    /// For persistent `ram` or `disk` storage, each new physical spin string is evaluated once;
    /// `none` leaves construction to the transient active-factor path.
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `factors`: Persistent overlap-factor blocks selected by `SNOCIStorage`.
    /// - `auxiliary`: Canonical auxiliary spin-string topology and numerical spin payloads.
    /// - `target_parent`: Target parent `Q`.
    /// - `source`: Auxiliary source block belonging to parent `P`.
    /// - `context`: Ordered Wick pair and left-reference flag.
    /// # Returns
    /// - `Option<&OverlapFactorBlock>`: Persistent factor block after materialisation, when present.
    fn intern_auxiliary_source_columns<'a>(
        &self,
        factors: &'a mut OverlapFactors,
        auxiliary: &AuxiliarySpace,
        target_parent: usize,
        source: &AuxiliaryParentUpdates,
        context: (&WicksPairView<'_, f64>, bool),
    ) -> Option<&'a OverlapFactorBlock> {
        // Resolve the persistent parent-pair block and canonical spin-string spaces.
        let (pair, target_left) = context;
        let source_parent = source.parent;
        let nparent = self.parents.len();
        let block = factors.block_mut(nparent, target_parent, source_parent)?;
        let target_areps = self.parents[target_parent].areps.as_slice();
        let target_breps = self.parents[target_parent].breps.as_slice();
        let strings = auxiliary.parent_spin_strings(source_parent);

        // Initialise physical spin-string to stored-column maps with retained columns as identity.
        if block.alpha_columns.is_empty() {
            block.alpha_columns.resize(strings.na(), usize::MAX);
            for id in 0..block.retained_nsa {
                block.alpha_columns[id] = id;
            }
        }
        if block.beta_columns.is_empty() {
            block.beta_columns.resize(strings.nb(), usize::MAX);
            for id in 0..block.retained_nsb {
                block.beta_columns[id] = id;
            }
        }

        // Identify, batch-evaluate, and transpose previously unseen alpha source columns.
        let mut missing_alpha = source
            .aids
            .iter()
            .copied()
            .filter(|&id| block.alpha_columns[id] == usize::MAX)
            .collect::<Vec<_>>();
        missing_alpha.sort_unstable();
        let mut alpha_columns = Vec::with_capacity(missing_alpha.len());
        if !missing_alpha.is_empty() {
            let source_reps = SpinStringSources::new(
                &missing_alpha
                    .iter()
                    .map(|&id| strings.alpha(AuxiliarySpinStringIndex(id)).data)
                    .collect::<Vec<_>>(),
            );
            let mut table = vec![0.0; target_areps.len() * source_reps.len()];
            table
                .par_chunks_mut(source_reps.len())
                .zip(target_areps.par_iter())
                .for_each_init(WickScratchSpin::new, |wick, (row, &target_rep)| {
                    xw_spin_factor_row(
                        &OverlapFactor,
                        &pair.aa,
                        SpinFactorRow {
                            target: target_rep,
                            sources: &source_reps,
                            target_left,
                            out: [row],
                        },
                        &mut wick.aa,
                    );
                });
            for column in 0..source_reps.len() {
                alpha_columns.push(
                    (0..target_areps.len())
                        .map(|row| table[row * source_reps.len() + column])
                        .collect(),
                );
            }
        }

        // Repeat the same materialisation for beta source spin strings.
        let mut missing_beta = source
            .bids
            .iter()
            .copied()
            .filter(|&id| block.beta_columns[id] == usize::MAX)
            .collect::<Vec<_>>();
        missing_beta.sort_unstable();
        let mut beta_columns = Vec::with_capacity(missing_beta.len());
        if !missing_beta.is_empty() {
            let source_reps = SpinStringSources::new(
                &missing_beta
                    .iter()
                    .map(|&id| strings.beta(AuxiliarySpinStringIndex(id)).data)
                    .collect::<Vec<_>>(),
            );
            let mut table = vec![0.0; target_breps.len() * source_reps.len()];
            table
                .par_chunks_mut(source_reps.len())
                .zip(target_breps.par_iter())
                .for_each_init(WickScratchSpin::new, |wick, (row, &target_rep)| {
                    xw_spin_factor_row(
                        &OverlapFactor,
                        &pair.bb,
                        SpinFactorRow {
                            target: target_rep,
                            sources: &source_reps,
                            target_left,
                            out: [row],
                        },
                        &mut wick.bb,
                    );
                });
            for column in 0..source_reps.len() {
                beta_columns.push(
                    (0..target_breps.len())
                        .map(|row| table[row * source_reps.len() + column])
                        .collect(),
                );
            }
        }

        // Append new columns atomically, persist them, and publish their stable column indices.
        if !alpha_columns.is_empty() || !beta_columns.is_empty() {
            block.factors.append_source_columns(
                block.nta,
                block.ntb,
                block.nsa,
                block.nsb,
                &alpha_columns,
                &beta_columns,
            );
            block.factors.flush();
            for (column, &id) in missing_alpha.iter().enumerate() {
                block.alpha_columns[id] = block.nsa + column;
            }
            for (column, &id) in missing_beta.iter().enumerate() {
                block.beta_columns[id] = block.nsb + column;
            }
            block.nsa += alpha_columns.len();
            block.nsb += beta_columns.len();
        }

        Some(block)
    }

    /// Construct reusable storage shared by retained and auxiliary overlap contractions.
    /// # Arguments:
    /// - `self`: Immutable determinant-space factorisation defining target topology.
    /// # Returns
    /// - `OverlapContractionScratch`: Empty numerical workspace with no source-space state.
    fn overlap_contraction_scratch(&self) -> OverlapContractionScratch {
        OverlapContractionScratch {
            afac: Vec::new(),
            bfac: Vec::new(),
            intermediate: Vec::new(),
            values: Vec::new(),
            source_alpha_columns: Vec::new(),
            source_beta_columns: Vec::new(),
            cached_targets_ptr: std::ptr::null(),
            cached_targets_len: 0,
            target_blocks: Vec::new(),
        }
    }

    /// Construct reusable storage for one full application of `S\Delta`.
    /// # Arguments:
    /// - `self`: Immutable sparse overlap action plan.
    /// # Returns
    /// - `OverlapScratch`: Empty retained-source and shared contraction storage.
    pub(crate) fn overlap_scratch(&self) -> OverlapScratch {
        let nparent = self.parents.len();
        let mut updates = Vec::with_capacity(nparent);

        for parent in 0..nparent {
            updates.push(ParentUpdates::new(parent, self.ma, self.mb));
        }

        OverlapScratch {
            updates,
            active_parents: Vec::new(),
            contraction: self.overlap_contraction_scratch(),
        }
    }

    /// Construct reusable storage for exact sparse `B^\dagger\chi` application.
    /// # Arguments:
    /// - `self`: Immutable sparse overlap action plan.
    /// # Returns
    /// - `AuxiliaryOverlapScratch`: Empty auxiliary-source and shared contraction storage.
    pub(crate) fn auxiliary_overlap_scratch(&self) -> AuxiliaryOverlapScratch {
        let updates = (0..self.parents.len())
            .map(AuxiliaryParentUpdates::new)
            .collect();

        AuxiliaryOverlapScratch {
            updates,
            remainder: (0..self.parents.len())
                .map(AuxiliaryParentUpdates::new)
                .collect(),
            retained: vec![Vec::new(); self.parents.len()],
            active_parents: Vec::new(),
            contraction: self.overlap_contraction_scratch(),
        }
    }

    /// Apply an exact sparse physical-to-NOCI overlap transformation.
    /// `\delta N_w = \sum_{P,D}\langle\Phi_w|D^P\rangle\chi_D^P = (B^\dagger\chi)_w`.
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `populations`: Rank-local persistent range populations receiving the update.
    /// - `targets`: Global retained-NOCI determinant index for each local population row.
    /// - `updates`: Complete realised auxiliary-space residual after report-level FRI.
    /// - `spaces`: Retained matrix data and physical auxiliary topology.
    /// - `factors`: Persistent overlap storage selected by `SNOCIStorage`.
    /// - `scratch`: Reusable BApply source metadata and overlap contraction storage.
    /// # Returns
    /// - `()`: Applies the complete `B^\dagger\chi` update without target-row sampling.
    pub(crate) fn apply_auxiliary_overlap_sparse<I>(
        &self,
        populations: &mut [f64],
        targets: &[usize],
        updates: I,
        spaces: (&NOCIData<'_, f64>, &AuxiliarySpace),
        factors: &mut OverlapFactors,
        scratch: &mut AuxiliaryOverlapScratch,
    ) where
        I: IntoIterator<Item = (AuxiliaryIndex, f64)>,
    {
        // Resolve physical/auxiliary spaces and reject empty rank-local targets.
        let (data, auxiliary) = spaces;

        if populations.is_empty() {
            return;
        }

        // Clear only source-parent buckets that were active in the previous application.
        for &parent in &scratch.active_parents {
            scratch.updates[parent].clear();
            scratch.remainder[parent].clear();
            scratch.retained[parent].clear();
        }
        scratch.active_parents.clear();

        // Group realised auxiliary residuals by parent and active spin strings. Retained strings
        // are an exact prefix of the auxiliary ones, so sources within the retained single and
        // double replacements are also kept apart for the contraction form.
        for (det, dn) in updates {
            if dn == 0.0 {
                continue;
            }

            let state = auxiliary.spin_string_pair(det);
            let parent = state.parent;
            if scratch.updates[parent].entries.is_empty() {
                scratch.active_parents.push(parent);
            }
            scratch.updates[parent].push(state, dn);

            let strings = &self.parents[parent];
            let (a, b) = (state.aid.0, state.bid.0);
            let retained = a < strings.areps.len()
                && b < strings.breps.len()
                && (strings.areps[a].cache.rank + strings.breps[b].cache.rank) as usize
                    <= CONTRACTRANK;
            if retained {
                scratch.retained[parent].push((a, b, dn));
            } else {
                scratch.remainder[parent].push(state, dn);
            }
        }

        if scratch.active_parents.is_empty() {
            return;
        }

        // Reuse rank-local target topology and apply every active source/target parent pair.
        let target_blocks =
            self.take_overlap_target_blocks(targets, data, &mut scratch.contraction);
        let mut active_parents = std::mem::take(&mut scratch.active_parents);
        // Apply the complete realised auxiliary-space residual:
        // `\delta N_w = \sum_{P,D}<\Phi_w|D^P>\chi_D^P = (B^\dagger\chi)_w`.
        // Hence every realised update obeys
        // `\delta N \in range(B^\dagger) = range(S)`.

        // Retained single and double replacements of contracted parent pairs run concurrently in
        // contraction form, as in the one-body operator.
        let nparent = self.parents.len();
        let contracted = active_parents
            .iter()
            .flat_map(|&p| target_blocks.iter().map(move |target| (p, target)))
            .filter_map(|(p, target)| {
                let pair = factors.contracted(nparent, target.parent, p)?;
                Some((pair, &scratch.retained[p], target))
            })
            .collect::<Vec<_>>();
        let updates = contracted
            .par_iter()
            .map(|&(pair, sources, target)| {
                let targets = target
                    .targets
                    .iter()
                    .map(|t| (t.local, t.a, t.b))
                    .collect::<Vec<_>>();
                pair.apply_pair(self, data, sources, &targets, 1.0)
            })
            .collect::<Vec<_>>();
        for (local, value) in updates.into_iter().flatten() {
            populations[local] += value;
        }

        // The remaining sources use the exact same-parent map or the factor tables.
        for &parent in &active_parents {
            let mut all = std::mem::replace(
                &mut scratch.updates[parent],
                AuxiliaryParentUpdates::new(parent),
            );
            let mut remainder = std::mem::replace(
                &mut scratch.remainder[parent],
                AuxiliaryParentUpdates::new(parent),
            );

            for target in &target_blocks {
                // Contracted pairs, same-parent or not, leave only the sources outside the
                // retained single and double replacements to the exact map or the factor tables.
                let source = match factors.contracted(nparent, target.parent, parent) {
                    Some(_) => &remainder,
                    None => &all,
                };
                if source.entries.is_empty() {
                    continue;
                }

                // Same-parent auxiliary occupations map exactly without Wick factorisation.
                if target.parent == source.parent {
                    Self::apply_auxiliary_source_exact(populations, target, source, auxiliary);
                    continue;
                }

                let wicks = data
                    .wicks
                    .expect("BApply cross-parent overlap requires Wick intermediates");
                let (lp, gp, target_left) = ordered_parent_pair(self, target.parent, source.parent);
                let pair = wicks.pair(lp, gp);

                // Prefer persistent factors, interning unseen physical source spin strings once.
                let persistent = self.intern_auxiliary_source_columns(
                    factors,
                    auxiliary,
                    target.parent,
                    source,
                    (&pair, target_left),
                );
                if let Some(block) = persistent {
                    self.apply_persistent_overlap_parent_pair(
                        populations,
                        target,
                        (source.factorised_source(), (&source.aids, &source.bids)),
                        Some((&block.alpha_columns, &block.beta_columns)),
                        block,
                        &mut scratch.contraction,
                    );
                    continue;
                }

                // Otherwise build transient active factors and choose the cheapest contraction.
                let factorised = source.factorised_source();
                self.build_auxiliary_overlap_factor_tables(
                    target,
                    source,
                    auxiliary,
                    (&pair, target_left),
                    &mut scratch.contraction,
                );
                match self.select_overlap_contraction(target, factorised) {
                    OverlapContraction::FactorisedRows => {
                        Self::apply_overlap_factorised_rows_scratch(
                            populations,
                            target,
                            factorised,
                            &mut scratch.contraction,
                        );
                    }
                    OverlapContraction::AFirst => {
                        self.apply_overlap_a_first_scratch(
                            populations,
                            target,
                            factorised,
                            &mut scratch.contraction,
                        );
                    }
                    OverlapContraction::BFirst => {
                        self.apply_overlap_b_first_scratch(
                            populations,
                            target,
                            factorised,
                            &mut scratch.contraction,
                        );
                    }
                }
            }
            all.clear();
            remainder.clear();
            scratch.updates[parent] = all;
            scratch.remainder[parent] = remainder;
            scratch.retained[parent].clear();
        }

        // Return all moved buffers to scratch while retaining their allocations.
        active_parents.clear();
        scratch.active_parents = active_parents;
        scratch.contraction.target_blocks = target_blocks;
        scratch.contraction.afac.clear();
        scratch.contraction.bfac.clear();
        scratch.contraction.intermediate.clear();
        scratch.contraction.values.clear();
        scratch.contraction.source_alpha_columns.clear();
        scratch.contraction.source_beta_columns.clear();
    }

    /// `Apply \delta N_w = \sum_\Omega S_{w\Omega}\Delta_\Omega.`
    /// Pairs in contraction form, same-parent pairs by occupation matching, run concurrently;
    /// the remaining same-parent blocks are applied directly, while cross-parent blocks use
    /// `S_{w\Omega} = A^{QP}_{\bar a_w a_\Omega}B^{QP}_{\bar b_w b_\Omega}.`
    /// Cross-parent same-spin factors are cached for `ram` and `disk`, and regenerated from
    /// active spin strings for `none`.
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `populations`: `Rank-local persistent populations N_w.`
    /// - `targets`: Global determinant index for each rank-local row in `populations`.
    /// - `updates`: `Sparse pre-overlap changes \Omega, \Delta_\Omega.`
    /// - `data`: Shared NOCI data.
    /// - `factors`: Persistent cross-parent same-spin overlap factors.
    /// - `scratch`: `Reusable allocation storage for one application of S\Delta.`
    /// # Returns
    /// - `()`: `Applies N_w \leftarrow N_w + \delta N_w.`
    pub(crate) fn apply_overlap_sparse<I>(
        &self,
        populations: &mut [f64],
        targets: &[usize],
        updates: I,
        data: &NOCIData<'_, f64>,
        factors: &OverlapFactors,
        scratch: &mut OverlapScratch,
    ) where
        I: IntoIterator<Item = (usize, f64)>,
    {
        // Reject empty rank-local targets before grouping sparse source updates.
        if populations.is_empty() {
            return;
        }

        // Build sparse parent-local source matrices `D^P` for this application.
        self.group_overlap_updates(updates, data, scratch);
        if scratch.active_parents.is_empty() {
            return;
        }

        // Reuse target topology and dispatch every active ordered parent pair.
        let target_blocks =
            self.take_overlap_target_blocks(targets, data, &mut scratch.contraction);
        let mut active_parents = std::mem::take(&mut scratch.active_parents);

        // Contracted parent pairs run concurrently, as in the one-body operator.
        let nparent = self.parents.len();
        let contracted = active_parents
            .iter()
            .flat_map(|&p| target_blocks.iter().map(move |target| (p, target)))
            .filter_map(|(p, target)| {
                let pair = factors.contracted(nparent, target.parent, p)?;
                Some((pair, &scratch.updates[p], target))
            })
            .collect::<Vec<_>>();
        let updates = contracted
            .par_iter()
            .map(|&(pair, source, target)| {
                let sources = source
                    .entries
                    .iter()
                    .map(|e| (source.aids[e.apos], source.bids[e.bpos], e.dn))
                    .collect::<Vec<_>>();
                let targets = target
                    .targets
                    .iter()
                    .map(|t| (t.local, t.a, t.b))
                    .collect::<Vec<_>>();
                pair.apply_pair(self, data, &sources, &targets, 1.0)
            })
            .collect::<Vec<_>>();
        for (local, value) in updates.into_iter().flatten() {
            populations[local] += value;
        }

        // The remaining pairs use the orthogonal, factor-table or direct paths.
        for &source_parent in &active_parents {
            let mut source = std::mem::replace(
                &mut scratch.updates[source_parent],
                ParentUpdates::empty(source_parent),
            );
            if source.entries.is_empty() {
                scratch.updates[source_parent] = source;
                continue;
            }
            for target in &target_blocks {
                if factors
                    .contracted(nparent, target.parent, source_parent)
                    .is_some()
                {
                    continue;
                }
                self.apply_overlap_parent_pair(
                    populations,
                    target,
                    &source,
                    data,
                    factors,
                    &mut scratch.contraction,
                );
            }
            source.clear();
            scratch.updates[source_parent] = source;
        }

        // Return moved source/target buffers and temporary factors to reusable scratch.
        active_parents.clear();
        scratch.active_parents = active_parents;
        scratch.contraction.target_blocks = target_blocks;
        scratch.contraction.afac.clear();
        scratch.contraction.bfac.clear();
        scratch.contraction.intermediate.clear();
        scratch.contraction.values.clear();
        scratch.contraction.source_alpha_columns.clear();
        scratch.contraction.source_beta_columns.clear();
    }

    /// Take reusable target blocks for the current rank-local rows.
    /// The blocks contain only determinant IDs and spin-string topology, not overlap factors,
    /// so reusing them avoids rebuilding fixed QMC target metadata without caching matrix elements.
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `targets`: Global determinant index for each rank-local population row.
    /// - `data`: Shared NOCI data used when a rebuild is required.
    /// - `scratch`: Reusable overlap storage owning the cached blocks.
    /// # Returns
    /// - `Vec<LocalParentBlock>`: Target blocks moved out of scratch for this application.
    fn take_overlap_target_blocks(
        &self,
        targets: &[usize],
        data: &NOCIData<'_, f64>,
        scratch: &mut OverlapContractionScratch,
    ) -> Vec<LocalParentBlock> {
        if scratch.target_blocks.is_empty()
            || scratch.cached_targets_ptr != targets.as_ptr()
            || scratch.cached_targets_len != targets.len()
        {
            scratch.cached_targets_ptr = targets.as_ptr();
            scratch.cached_targets_len = targets.len();
            self.build_overlap_target_blocks(targets, data)
        } else {
            std::mem::take(&mut scratch.target_blocks)
        }
    }

    /// Group sparse updates by source parent and active spin strings.
    /// `This constructs D^P_{ab} in sparse form for the current S\Delta application.`
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `updates`: `Sparse determinant changes \Omega, \Delta_\Omega.`
    /// - `data`: Shared NOCI data used to map determinants to parents.
    /// - `scratch`: Reusable grouped-update storage cleared and refilled for this application.
    /// # Returns
    /// - `()`: Fills `scratch.updates` and `scratch.active_parents`.
    fn group_overlap_updates<I>(
        &self,
        updates: I,
        data: &NOCIData<'_, f64>,
        scratch: &mut OverlapScratch,
    ) where
        I: IntoIterator<Item = (usize, f64)>,
    {
        for &parent in &scratch.active_parents {
            scratch.updates[parent].clear();
        }
        scratch.active_parents.clear();

        for (det, dn) in updates {
            if dn == 0.0 {
                continue;
            }

            let state = data.space.spin_string_pair(NOCIIndex(det));
            let parent = state.parent;
            if scratch.updates[parent].entries.is_empty() {
                scratch.active_parents.push(parent);
            }
            scratch.updates[parent].push(det, state.aid.0, state.bid.0, dn);
        }
    }

    /// `Build target parent blocks for the rank-local rows receiving S\Delta.`
    /// Each block records active target spin strings and same-parent occupation groups.
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `targets`: Global determinant index for each rank-local population row.
    /// - `data`: Shared NOCI data used to read determinant parents and occupations.
    /// # Returns:
    /// - `Vec<LocalParentBlock>`: Non-empty target blocks grouped by parent Q.
    fn build_overlap_target_blocks(
        &self,
        targets: &[usize],
        data: &NOCIData<'_, f64>,
    ) -> Vec<LocalParentBlock> {
        let mut blocks = (0..self.parents.len())
            .map(|parent| LocalParentBlock {
                parent,
                targets: Vec::new(),
                first_local: 0,
                contiguous_locals: true,
                aids: Vec::new(),
                bids: Vec::new(),
                apos: vec![usize::MAX; self.parents[parent].areps.len()],
                bpos: vec![usize::MAX; self.parents[parent].breps.len()],
                orthogonal: Vec::new(),
                opos: HashMap::new(),
            })
            .collect::<Vec<_>>();

        for (local, &det) in targets.iter().enumerate() {
            let state = data.space.spin_string_pair(NOCIIndex(det));
            let parent = state.parent;
            let a = state.aid.0;
            let b = state.bid.0;
            let block = &mut blocks[parent];

            if block.targets.is_empty() {
                block.first_local = local;
            } else if block.contiguous_locals && local != block.first_local + block.targets.len() {
                block.contiguous_locals = false;
            }

            // Add the a spin string to the active set on its first occurrence.
            if block.apos[a] == usize::MAX {
                block.apos[a] = block.aids.len();
                block.aids.push(a);
            }
            // Add the b spin string to the active set on its first occurrence.
            if block.bpos[b] == usize::MAX {
                block.bpos[b] = block.bids.len();
                block.bids.push(b);
            }

            block.targets.push(LocalTarget { local, det, a, b });
        }

        for block in &mut blocks {
            self.build_overlap_orthogonal_groups(block, data);
        }

        blocks.retain(|block| !block.targets.is_empty());
        blocks
    }

    /// Group same-parent orthogonal targets by occupation bitstrings.
    /// `Direct same-parent overlap then matches D^P entries by (o_a,o_b) and determinant phases.`
    /// # Arguments:
    /// - `block`: Target parent block whose orthogonal groups are rebuilt.
    /// - `data`: Shared NOCI data used to read occupation bitstrings and phases.
    /// # Returns:
    /// - `()`: Fills `block.orthogonal` without storing numerical overlap factors.
    fn build_overlap_orthogonal_groups(
        &self,
        block: &mut LocalParentBlock,
        data: &NOCIData<'_, f64>,
    ) {
        block.orthogonal.clear();
        for target in &block.targets {
            let key = (target.a, target.b);
            let phase = data.space.phase(NOCIIndex(target.det));

            if let Some(&position) = block.opos.get(&key) {
                let group = &mut block.orthogonal[position];
                group.targets.push(OrthogonalTarget {
                    local: target.local,
                    phase,
                });
            } else {
                block.opos.insert(key, block.orthogonal.len());
                block.orthogonal.push(OrthogonalTargetGroup {
                    targets: vec![OrthogonalTarget {
                        local: target.local,
                        phase,
                    }],
                });
            }
        }
    }

    /// Apply one source-parent to target-parent contribution.
    /// The method chooses direct orthogonal matching, sparse rows, or a blocked spin factorisation.
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `output`: Rank-local persistent population increment.
    /// - `target`: Rank-local target block for parent Q.
    /// - `source`: `Source parent P grouped D^P updates.`
    /// - `data`: Shared NOCI data and Wick intermediates.
    /// - `factors`: Persistent cross-parent same-spin overlap factors.
    /// - `scratch`: Reusable storage for factors, contractions, and output increments.
    /// # Returns
    /// - `()`: Adds the `QP` contribution to `output`.
    fn apply_overlap_parent_pair(
        &self,
        output: &mut [f64],
        target: &LocalParentBlock,
        source: &ParentUpdates,
        data: &NOCIData<'_, f64>,
        factors: &OverlapFactors,
        scratch: &mut OverlapContractionScratch,
    ) {
        // Prefer exact same-parent kernels before considering cross-parent factorisation.
        if target.parent == source.parent
            && let Some(mocache) = data.mocache
            && mocache[target.parent].orthogonal_slater_condon
        {
            self.apply_overlap_orthogonal(output, target, source, data, scratch);
            return;
        }
        if target.parent == source.parent {
            self.apply_overlap_direct(output, target, source, data, scratch);
            return;
        }

        // Without Wick intermediates, the general direct evaluator is the only valid fallback.
        if !data.input.wicks.enabled {
            self.apply_overlap_direct(output, target, source, data, scratch);
            return;
        }

        let Some(wicks) = data.wicks else {
            self.apply_overlap_direct(output, target, source, data, scratch);
            return;
        };

        // Apply a persistent parent-pair block when RAM or disk factors were materialised.
        let factors = factors.block(self.parents.len(), target.parent, source.parent);
        if let Some(factors) = factors {
            self.apply_persistent_overlap_parent_pair(
                output,
                target,
                (source.factorised_source(), (&source.aids, &source.bids)),
                None,
                factors,
                scratch,
            );
            return;
        }

        // For transient storage, select sparse rows or one of the blocked spin contractions.
        let factorised = source.factorised_source();
        let contraction = self.select_overlap_contraction(target, factorised);
        let (lp, gp, target_left) = ordered_parent_pair(self, target.parent, source.parent);
        let pair = wicks.pair(lp, gp);

        match contraction {
            OverlapContraction::FactorisedRows => {
                self.apply_overlap_factorised_rows_transient(
                    output,
                    (target, source),
                    &pair,
                    target_left,
                    scratch,
                );
            }
            OverlapContraction::AFirst => {
                self.build_overlap_factor_tables(target, source, &pair, target_left, scratch);
                self.apply_overlap_a_first_scratch(output, target, factorised, scratch);
            }
            OverlapContraction::BFirst => {
                self.build_overlap_factor_tables(target, source, &pair, target_left, scratch);
                self.apply_overlap_b_first_scratch(output, target, factorised, scratch);
            }
        }
    }

    /// Apply one cross-parent contribution from persistent same-spin factor tables.
    /// Retained sources use canonical spin-string IDs directly as factor columns, while auxiliary
    /// sources map physical spin-string IDs through the persistent auxiliary factor-column maps.
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `output`: Rank-local persistent population increment.
    /// - `target`: Rank-local retained target block.
    /// - `source`: Sparse source amplitudes and physical active alpha and beta spin-string IDs.
    /// - `source_columns`: Optional physical auxiliary ID to persistent factor-column mappings.
    /// - `factors`: Persistent same-spin factor tables for this ordered parent pair.
    /// - `scratch`: Reusable factor and blocked-contraction workspace.
    /// # Returns
    /// - `()`: Adds the complete cross-parent contribution to `output`.
    fn apply_persistent_overlap_parent_pair(
        &self,
        output: &mut [f64],
        target: &LocalParentBlock,
        source: (FactorisedSource<'_>, (&[usize], &[usize])),
        source_columns: Option<(&[usize], &[usize])>,
        factors: &OverlapFactorBlock,
        scratch: &mut OverlapContractionScratch,
    ) {
        // Resolve sparse amplitudes and active physical source spin-string IDs.
        let (source, source_ids) = source;

        // Dispatch to sparse rows or a blocked spin contraction using persistent factors.
        match self.select_overlap_contraction(target, source) {
            OverlapContraction::FactorisedRows => {
                let (alpha, beta, _, _) = factors.factors.factors();

                if let Some((alpha_columns, beta_columns)) = source_columns {
                    // Translate active physical auxiliary IDs once before the hot target-row loop.
                    scratch.source_alpha_columns.clear();
                    scratch
                        .source_alpha_columns
                        .extend(source_ids.0.iter().map(|&id| alpha_columns[id]));
                    scratch.source_beta_columns.clear();
                    scratch
                        .source_beta_columns
                        .extend(source_ids.1.iter().map(|&id| beta_columns[id]));

                    let factor_tables = FactorisedFactors {
                        alpha,
                        beta,
                        alpha_stride: alpha.len() / factors.nta,
                        beta_stride: beta.len() / factors.ntb,
                        target_alpha_ids: Some(target.aids.as_slice()),
                        target_beta_ids: Some(target.bids.as_slice()),
                        source_alpha_ids: Some(scratch.source_alpha_columns.as_slice()),
                        source_beta_ids: Some(scratch.source_beta_columns.as_slice()),
                    };

                    Self::apply_overlap_factorised_rows_tables(
                        output,
                        target,
                        source,
                        factor_tables,
                        &mut scratch.values,
                    );
                } else {
                    // Retained spin-string IDs already equal their persistent factor columns.
                    let factor_tables = FactorisedFactors {
                        alpha,
                        beta,
                        alpha_stride: alpha.len() / factors.nta,
                        beta_stride: beta.len() / factors.ntb,
                        target_alpha_ids: Some(target.aids.as_slice()),
                        target_beta_ids: Some(target.bids.as_slice()),
                        source_alpha_ids: Some(source_ids.0),
                        source_beta_ids: Some(source_ids.1),
                    };

                    Self::apply_overlap_factorised_rows_tables(
                        output,
                        target,
                        source,
                        factor_tables,
                        &mut scratch.values,
                    );
                }
            }
            OverlapContraction::AFirst => {
                // Gather active factor submatrices before alpha-first blocked contraction.
                Self::gather_overlap_factor_tables(
                    target,
                    source_ids.0,
                    source_ids.1,
                    source_columns,
                    factors,
                    &mut scratch.afac,
                    &mut scratch.bfac,
                );

                self.apply_overlap_a_first_scratch(output, target, source, scratch);
            }
            OverlapContraction::BFirst => {
                // Gather the same active factors for the symmetric beta-first contraction.
                Self::gather_overlap_factor_tables(
                    target,
                    source_ids.0,
                    source_ids.1,
                    source_columns,
                    factors,
                    &mut scratch.afac,
                    &mut scratch.bfac,
                );

                self.apply_overlap_b_first_scratch(output, target, source, scratch);
            }
        }
    }

    /// Apply one cross-parent block through shared source-factor tables and sparse rows.
    /// `\delta N_w^{QP} = \sum_{(a,b)}A^{QP}_{\bar a a}B^{QP}_{\bar b b}D^P_{ab}`.
    /// # Arguments:
    /// - `output`: Rank-local persistent population increment.
    /// - `target`: Rank-local target parent block.
    /// - `source`: Sparse source entries and active spin-string IDs.
    /// - `factors`: Active alpha and beta factor tables.
    /// - `active_target_rows`: Whether factor rows use active target positions.
    /// - `source_position`: Map active source positions to factor-table columns.
    /// - `values`: Reusable target-row output storage.
    /// # Returns:
    /// - `()`: Adds the factorised sparse-row contribution to `output`.
    fn apply_overlap_factorised_rows_tables(
        output: &mut [f64],
        target: &LocalParentBlock,
        source: FactorisedSource<'_>,
        factors: FactorisedFactors<'_>,
        values: &mut Vec<f64>,
    ) {
        // Allocate one independent contraction slot per active target determinant.
        values.clear();
        values.resize(target.targets.len(), 0.0);

        // Contract persistent/active factor rows against sparse source amplitudes in parallel.
        values
            .par_iter_mut()
            .zip(target.targets.par_iter())
            .for_each(|(value, row)| {
                let mut dp = 0.0;

                for entry in source.entries {
                    dp += factors.alpha(target.apos[row.a], entry.apos)
                        * factors.beta(target.bpos[row.b], entry.bpos)
                        * entry.dn;
                }

                *value = dp;
            });

        // Scatter nonzero row contractions into rank-local populations.
        for (value, target) in values.iter().zip(target.targets.iter()) {
            if *value != 0.0 {
                output[target.local] += value;
            }
        }
    }

    /// Apply one transient cross-parent block with target-local sparse-row factor reuse.
    /// Same-spin factors are generated only for source spin strings active in the current
    /// `S\Delta` application and are discarded after the target row is contracted.
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `output`: Rank-local persistent population increment.
    /// - `blocks`: Rank-local target block `Q` and source-parent sparse updates `P`.
    /// - `pair`: Wick intermediates for the ordered parent pair.
    /// - `target_left`: Whether target determinants belong to the left Wick reference.
    /// - `scratch`: Reusable per-target output storage.
    /// # Returns
    /// - `()`: Adds the transient factorised-row contribution to `output`.
    fn apply_overlap_factorised_rows_transient(
        &self,
        output: &mut [f64],
        blocks: (&LocalParentBlock, &ParentUpdates),
        pair: &WicksPairView<'_, f64>,
        target_left: bool,
        scratch: &mut OverlapContractionScratch,
    ) {
        // Resolve active source representatives once; each target row reuses the same columns.
        let (target, source) = blocks;
        let factorised = source.factorised_source();
        let nsa = source.aids.len();
        let nsb = source.bids.len();
        let source_areps = SpinStringSources::new(
            &source
                .aids
                .iter()
                .map(|&a| self.parents[source.parent].areps[a])
                .collect::<Vec<_>>(),
        );
        let source_breps = SpinStringSources::new(
            &source
                .bids
                .iter()
                .map(|&b| self.parents[source.parent].breps[b])
                .collect::<Vec<_>>(),
        );

        // Allocate one independent output slot per retained target determinant.
        scratch.values.clear();
        scratch.values.resize(target.targets.len(), 0.0);

        // Build alpha/beta factor rows per target and contract the sparse source immediately.
        scratch
            .values
            .par_iter_mut()
            .zip(target.targets.par_iter())
            .for_each_init(
                || (WickScratchSpin::new(), vec![0.0; nsa], vec![0.0; nsb]),
                |state, (value, t)| {
                    let (wick, afac, bfac) = state;
                    build_spin_overlap_factor_row(
                        pair,
                        (self.parents[target.parent].areps[t.a], &source_areps),
                        target_left,
                        true,
                        wick,
                        afac.as_mut_slice(),
                    );
                    build_spin_overlap_factor_row(
                        pair,
                        (self.parents[target.parent].breps[t.b], &source_breps),
                        target_left,
                        false,
                        wick,
                        bfac.as_mut_slice(),
                    );

                    let mut dp = 0.0;
                    for entry in factorised.entries {
                        dp += afac[entry.apos] * bfac[entry.bpos] * entry.dn;
                    }
                    *value = dp;
                },
            );

        // Accumulate nonzero target-row contractions into rank-local populations.
        for (value, target) in scratch.values.iter().zip(target.targets.iter()) {
            if *value != 0.0 {
                output[target.local] += value;
            }
        }
    }

    /// Apply factorised rows using temporary active factor tables owned by `scratch`.
    /// `\delta N_w = \sum_{(a,b)}A^{QP}_{\bar a a}B^{QP}_{\bar b b}D^P_{ab}` is evaluated
    /// through the shared row contraction after the tables are moved out of the workspace.
    /// # Arguments:
    /// - `output`: Rank-local persistent population increment.
    /// - `target`: Target parent block defining active target rows.
    /// - `source`: Borrowed sparse source description.
    /// - `scratch`: Reusable active factor and contraction storage.
    /// # Returns
    /// - `()`: Adds the factorised row contribution to `output`.
    fn apply_overlap_factorised_rows_scratch(
        output: &mut [f64],
        target: &LocalParentBlock,
        source: FactorisedSource<'_>,
        scratch: &mut OverlapContractionScratch,
    ) {
        // Move active factor tables out temporarily so values and factors can be borrowed together.
        let afac = std::mem::take(&mut scratch.afac);
        let bfac = std::mem::take(&mut scratch.bfac);
        let factors = FactorisedFactors {
            alpha: &afac,
            beta: &bfac,
            alpha_stride: source.nalpha,
            beta_stride: source.nbeta,
            target_alpha_ids: None,
            target_beta_ids: None,
            source_alpha_ids: None,
            source_beta_ids: None,
        };
        // Reuse the shared sparse-row contraction with compact active row/column numbering.
        Self::apply_overlap_factorised_rows_tables(
            output,
            target,
            source,
            factors,
            &mut scratch.values,
        );
        // Return allocations to scratch for the next parent-pair application.
        scratch.afac = afac;
        scratch.bfac = bfac;
    }

    /// Apply A-first blocked contractions using temporary active factor tables in `scratch`.
    /// `T_{\bar a b} = \sum_a A^{QP}_{\bar a a}D^P_{ab}` is formed before the shared final
    /// beta contraction, with the same mathematics as persistent factor storage.
    /// # Arguments:
    /// - `self`: Shared determinant-space factorisation.
    /// - `output`: Rank-local persistent population increment.
    /// - `target`: Target parent block defining active target rows.
    /// - `source`: Borrowed sparse source description.
    /// - `scratch`: Reusable active factor and contraction storage.
    /// # Returns
    /// - `()`: Adds the A-first contribution to `output`.
    fn apply_overlap_a_first_scratch(
        &self,
        output: &mut [f64],
        target: &LocalParentBlock,
        source: FactorisedSource<'_>,
        scratch: &mut OverlapContractionScratch,
    ) {
        let afac = std::mem::take(&mut scratch.afac);
        let bfac = std::mem::take(&mut scratch.bfac);
        let factors = FactorisedFactors {
            alpha: &afac,
            beta: &bfac,
            alpha_stride: source.nalpha,
            beta_stride: source.nbeta,
            target_alpha_ids: None,
            target_beta_ids: None,
            source_alpha_ids: None,
            source_beta_ids: None,
        };
        self.apply_overlap_a_first(output, target, source, factors, scratch);
        scratch.afac = afac;
        scratch.bfac = bfac;
    }

    /// Apply B-first blocked contractions using temporary active factor tables in `scratch`.
    /// `U_{a\bar b} = \sum_b D^P_{ab}B^{QP}_{\bar b b}` is formed before the shared final
    /// alpha contraction, with the same mathematics as persistent factor storage.
    /// # Arguments:
    /// - `self`: Shared determinant-space factorisation.
    /// - `output`: Rank-local persistent population increment.
    /// - `target`: Target parent block defining active target rows.
    /// - `source`: Borrowed sparse source description.
    /// - `scratch`: Reusable active factor and contraction storage.
    /// # Returns
    /// - `()`: Adds the B-first contribution to `output`.
    fn apply_overlap_b_first_scratch(
        &self,
        output: &mut [f64],
        target: &LocalParentBlock,
        source: FactorisedSource<'_>,
        scratch: &mut OverlapContractionScratch,
    ) {
        let afac = std::mem::take(&mut scratch.afac);
        let bfac = std::mem::take(&mut scratch.bfac);
        let factors = FactorisedFactors {
            alpha: &afac,
            beta: &bfac,
            alpha_stride: source.nalpha,
            beta_stride: source.nbeta,
            target_alpha_ids: None,
            target_beta_ids: None,
            source_alpha_ids: None,
            source_beta_ids: None,
        };
        self.apply_overlap_b_first(output, target, source, factors, scratch);
        scratch.afac = afac;
        scratch.bfac = bfac;
    }

    /// `Select how to apply one cross-parent block of S\Delta.`
    /// The row path factorises each target as
    /// `\delta N_w^{QP} = \sum_{(a,b)} A^{QP}_{\bar a a} B^{QP}_{\bar b b} D^P_{ab}.`
    /// The direct determinant-pair Wick loop is avoided because the weighted model accounts for
    /// same-spin factor reuse instead of charging every sparse product as a full overlap.
    /// `Scores are C = 32\,F + M, where F is the number of same-spin Wick factors and M is the`
    /// number of scalar sparse products; the factor weight reflects that one same-spin Wick
    /// evaluation is substantially more expensive than one multiply-add.
    /// # Arguments:
    /// - `target`: Rank-local target parent block.
    /// - `source`: `Sparse source-parent D^P entries and active spin IDs.`
    /// # Returns:
    /// - `OverlapContraction`: `FactorisedRows`, `AFirst`, or `BFirst` selected by weighted score.
    fn select_overlap_contraction(
        &self,
        target: &LocalParentBlock,
        source: FactorisedSource<'_>,
    ) -> OverlapContraction {
        let nt = target.targets.len();
        let ne = source.entries.len();
        let nta = target.aids.len();
        let ntb = target.bids.len();
        let nsa = source.nalpha;
        let nsb = source.nbeta;

        // Estimate factor evaluations and scalar products separately for
        // direct rows, `\alpha`-first, and `\beta`-first contraction orderings.
        let row_factors = nt.saturating_mul(nsa.saturating_add(nsb));
        let row_products = nt.saturating_mul(ne);
        let a_factors = nta
            .saturating_mul(nsa)
            .saturating_add(ntb.saturating_mul(nsb));
        let a_products = nta
            .saturating_mul(ne)
            .saturating_add(nt.saturating_mul(nsb));
        let b_factors = a_factors;
        let b_products = ntb
            .saturating_mul(ne)
            .saturating_add(nt.saturating_mul(nsa));

        // Charge each Wick factor more than a multiply-add, then choose the
        // lowest weighted score without risking count overflow.
        let wick_factor_cost = 32usize;
        let row_score = row_factors
            .saturating_mul(wick_factor_cost)
            .saturating_add(row_products);
        let a_score = a_factors
            .saturating_mul(wick_factor_cost)
            .saturating_add(a_products);
        let b_score = b_factors
            .saturating_mul(wick_factor_cost)
            .saturating_add(b_products);

        if row_score <= a_score && row_score <= b_score {
            OverlapContraction::FactorisedRows
        } else if a_score <= b_score {
            OverlapContraction::AFirst
        } else {
            OverlapContraction::BFirst
        }
    }

    /// Apply same-parent orthogonal contributions by occupation matching.
    /// This avoids Wick evaluation and reproduces the determinant phase product.
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `output`: Rank-local persistent population increment.
    /// - `target`: Rank-local target block with occupation groups.
    /// - `source`: `Same-parent source updates D^P_{ab}.`
    /// - `data`: Shared NOCI data used to read source occupations and phases.
    /// - `scratch`: Reusable values and increment storage.
    /// # Returns
    /// - `()`: Adds the same-parent orthogonal contribution to `output`.
    fn apply_overlap_orthogonal(
        &self,
        output: &mut [f64],
        target: &LocalParentBlock,
        source: &ParentUpdates,
        data: &NOCIData<'_, f64>,
        scratch: &mut OverlapContractionScratch,
    ) {
        scratch.values.clear();
        // The spin-string pair is the canonical same-parent occupation identity. Accumulate
        // source phases before applying the target phase to every retained duplicate.
        for (&det, entry) in source.dets.iter().zip(source.entries.iter()) {
            let state = data.space.spin_string_pair(NOCIIndex(det));
            let key = (state.aid.0, state.bid.0);

            if let Some(&position) = target.opos.get(&key) {
                let phase = data.space.phase(NOCIIndex(det));
                for t in &target.orthogonal[position].targets {
                    output[t.local] += t.phase * phase * entry.dn;
                }
            }
        }
    }

    /// Apply one parent block by direct sparse rows.
    /// This fallback is selected for sparse updates and non-Wick overlap evaluation.
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `output`: Rank-local persistent population increment.
    /// - `target`: Rank-local target parent block.
    /// - `source`: `Sparse source-parent D^P entries.`
    /// - `data`: Shared NOCI data used by the general overlap evaluator.
    /// - `scratch`: Reusable per-target value and increment storage.
    /// # Returns
    /// - `()`: `Adds sparse-row S\Delta values to output.`
    fn apply_overlap_direct(
        &self,
        output: &mut [f64],
        target: &LocalParentBlock,
        source: &ParentUpdates,
        data: &NOCIData<'_, f64>,
        scratch: &mut OverlapContractionScratch,
    ) {
        scratch.values.clear();
        scratch.values.resize(target.targets.len(), 0.0);

        // Evaluate `\Delta N_I = \sum_J S_{IJ}\Delta_J` independently for each
        // target, sharing one reusable Wick scratch per Rayon worker.
        scratch
            .values
            .par_iter_mut()
            .zip(target.targets.par_iter())
            .for_each_init(
                || (WickScratchSpin::new(), Vec::new(), Vec::new()),
                |(wick_scratch, pairs, values), (value, target)| {
                    // Canonically order every target-source pair and evaluate the row as one batch.
                    pairs.clear();
                    pairs.extend(source.dets.iter().map(|&det| {
                        let (a, b) = if target.det <= det {
                            (target.det, det)
                        } else {
                            (det, target.det)
                        };
                        DetPair::from_space(data.space, NOCIIndex(a), NOCIIndex(b))
                    }));
                    values.clear();
                    values.resize(pairs.len(), 0.0);
                    calculate_pairs(data, &Overlap, pairs, Some(wick_scratch), values);

                    let mut dp = 0.0;
                    for (s, entry) in values.iter().zip(source.entries.iter()) {
                        dp += s * entry.dn;
                    }
                    *value = dp;
                },
            );

        for (value, target) in scratch.values.iter().zip(target.targets.iter()) {
            if *value != 0.0 {
                output[target.local] += value;
            }
        }
    }

    /// Apply exact same-parent overlap between auxiliary sources and retained NOCI targets.
    /// The retained NOCI spin string lists are exact prefixes of the auxiliary spin string lists, so an
    /// equal `(aid,bid)` pair identifies equal spin occupations without an occupation hash lookup.
    /// # Arguments:
    /// - `output`: Rank-local persistent population increment.
    /// - `target`: Retained target block belonging to parent `P`.
    /// - `source`: Sparse auxiliary sources belonging to the same parent.
    /// - `auxiliary`: Canonical auxiliary spin-string topology and numerical spin payloads.
    /// # Returns
    /// - `()`: Adds exact same-parent `B^\dagger\chi` contributions.
    fn apply_auxiliary_source_exact(
        output: &mut [f64],
        target: &LocalParentBlock,
        source: &AuxiliaryParentUpdates,
        auxiliary: &AuxiliarySpace,
    ) {
        let strings = auxiliary.parent_spin_strings(source.parent);

        for entry in &source.entries {
            let aid = source.aids[entry.apos];
            let bid = source.bids[entry.bpos];

            let Some(&position) = target.opos.get(&(aid, bid)) else {
                continue;
            };

            // Equal spin-string IDs identify equal occupations; only determinant phases remain.
            let source_phase = strings.alpha(AuxiliarySpinStringIndex(aid)).data.phase
                * strings.beta(AuxiliarySpinStringIndex(bid)).data.phase;

            for target in &target.orthogonal[position].targets {
                output[target.local] += target.phase * source_phase * entry.dn;
            }
        }
    }

    /// Construct active cross-parent factors for transient auxiliary BApply sources.
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `target`: Retained target block defining active target spin strings.
    /// - `source`: Sparse auxiliary sources defining active physical spin-string IDs.
    /// - `auxiliary`: Canonical auxiliary spin-string topology and numerical spin payloads.
    /// - `context`: Wick intermediates for ordered reference pair `QP` and whether target parent
    ///   `Q` is the left Wick reference.
    /// - `scratch`: Shared factor and blocked-contraction workspace.
    /// # Returns
    /// - `()`: Fills active `A^{QP}` and `B^{QP}` factor tables.
    fn build_auxiliary_overlap_factor_tables(
        &self,
        target: &LocalParentBlock,
        source: &AuxiliaryParentUpdates,
        auxiliary: &AuxiliarySpace,
        context: (&WicksPairView<'_, f64>, bool),
        scratch: &mut OverlapContractionScratch,
    ) {
        // Resolve active retained targets and the ordered parent-pair Wick orientation.
        let (pair, target_left) = context;
        let target_areps = target
            .aids
            .iter()
            .map(|&a| self.parents[target.parent].areps[a])
            .collect::<Vec<_>>();
        let target_breps = target
            .bids
            .iter()
            .map(|&b| self.parents[target.parent].breps[b])
            .collect::<Vec<_>>();
        // Gather the payloads of the active auxiliary source spin strings.
        let strings = auxiliary.parent_spin_strings(source.parent);
        let source_areps = SpinStringSources::new(
            &source
                .aids
                .iter()
                .map(|&a| strings.alpha(AuxiliarySpinStringIndex(a)).data)
                .collect::<Vec<_>>(),
        );
        let source_breps = SpinStringSources::new(
            &source
                .bids
                .iter()
                .map(|&b| strings.beta(AuxiliarySpinStringIndex(b)).data)
                .collect::<Vec<_>>(),
        );
        // Size transient row-major tables to the active target/source Cartesian products.
        let nsa = source_areps.len();
        let nsb = source_breps.len();

        scratch.afac.clear();
        scratch.bfac.clear();
        scratch.afac.resize(target_areps.len() * nsa, 0.0);
        scratch.bfac.resize(target_breps.len() * nsb, 0.0);

        // Build alpha factors in parallel over independent target-spin string rows.
        scratch
            .afac
            .par_chunks_mut(nsa)
            .zip(target_areps.par_iter())
            .for_each_init(WickScratchSpin::new, |wick, (row, &target_rep)| {
                xw_spin_factor_row(
                    &OverlapFactor,
                    &pair.aa,
                    SpinFactorRow {
                        target: target_rep,
                        sources: &source_areps,
                        target_left,
                        out: [row],
                    },
                    &mut wick.aa,
                );
            });
        // Build the symmetric beta factor table with beta Wick data and coefficients.
        scratch
            .bfac
            .par_chunks_mut(nsb)
            .zip(target_breps.par_iter())
            .for_each_init(WickScratchSpin::new, |wick, (row, &target_rep)| {
                xw_spin_factor_row(
                    &OverlapFactor,
                    &pair.bb,
                    SpinFactorRow {
                        target: target_rep,
                        sources: &source_breps,
                        target_left,
                        out: [row],
                    },
                    &mut wick.bb,
                );
            });
    }

    /// Build active `A^{QP}` and `B^{QP}` factor tables for one transient parent-pair application.
    /// Only target and source spin strings active in the current sparse `S\Delta` are
    /// materialised in `scratch`.
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `target`: Target parent block defining active target spin-string IDs.
    /// - `source`: Source parent updates defining active source spin-string IDs.
    /// - `pair`: Wick intermediates for the ordered parent pair.
    /// - `target_left`: Whether target determinants belong to the left Wick reference.
    /// - `scratch`: Reusable active factor-table storage.
    /// # Returns
    /// - `()`: Fills `scratch.afac` and `scratch.bfac` for the active parent-pair block.
    fn build_overlap_factor_tables(
        &self,
        target: &LocalParentBlock,
        source: &ParentUpdates,
        pair: &WicksPairView<'_, f64>,
        target_left: bool,
        scratch: &mut OverlapContractionScratch,
    ) {
        // Gather active retained target and source representatives in factor-table order.
        let target_areps = target
            .aids
            .iter()
            .map(|&a| self.parents[target.parent].areps[a])
            .collect::<Vec<_>>();
        let target_breps = target
            .bids
            .iter()
            .map(|&b| self.parents[target.parent].breps[b])
            .collect::<Vec<_>>();
        let source_areps = SpinStringSources::new(
            &source
                .aids
                .iter()
                .map(|&a| self.parents[source.parent].areps[a])
                .collect::<Vec<_>>(),
        );
        let source_breps = SpinStringSources::new(
            &source
                .bids
                .iter()
                .map(|&b| self.parents[source.parent].breps[b])
                .collect::<Vec<_>>(),
        );

        // Size reusable row-major alpha and beta tables to their active products.
        let nta = target_areps.len();
        let ntb = target_breps.len();
        let nsa = source_areps.len();
        let nsb = source_breps.len();

        scratch.afac.clear();
        scratch.bfac.clear();
        scratch.afac.resize(nta * nsa, 0.0);
        scratch.bfac.resize(ntb * nsb, 0.0);

        // Evaluate alpha and beta factors with identical orientation and spin-specific Wick data.
        build_spin_overlap_factors(
            pair,
            (target_areps.as_slice(), &source_areps),
            0..nta,
            target_left,
            true,
            scratch.afac.as_mut_slice(),
        );
        build_spin_overlap_factors(
            pair,
            (target_breps.as_slice(), &source_breps),
            0..ntb,
            target_left,
            false,
            scratch.bfac.as_mut_slice(),
        );
    }

    /// Gather active same-spin factor submatrices from persistent parent-pair tables.
    /// Retained source IDs address factor columns directly, while auxiliary source IDs are
    /// translated through `source_columns` before selecting persistent columns.
    /// # Arguments:
    /// - `target`: Target block defining active retained spin-string IDs.
    /// - `aids`: Physical active source alpha spin-string IDs.
    /// - `bids`: Physical active source beta spin-string IDs.
    /// - `source_columns`: Optional physical auxiliary ID to persistent factor-column mappings.
    /// - `factors`: Persistent full same-spin factors for this ordered parent pair.
    /// - `afac`: Reusable active alpha-factor table.
    /// - `bfac`: Reusable active beta-factor table.
    /// # Returns
    /// - `()`: Fills the active alpha and beta factor tables without Wick evaluation.
    fn gather_overlap_factor_tables(
        target: &LocalParentBlock,
        aids: &[usize],
        bids: &[usize],
        source_columns: Option<(&[usize], &[usize])>,
        factors: &OverlapFactorBlock,
        afac: &mut Vec<f64>,
        bfac: &mut Vec<f64>,
    ) {
        let nta = target.aids.len();
        let ntb = target.bids.len();
        let nsa = aids.len();
        let nsb = bids.len();

        if afac.len() != nta * nsa {
            afac.resize(nta * nsa, 0.0);
        }
        if bfac.len() != ntb * nsb {
            bfac.resize(ntb * nsb, 0.0);
        }

        let (full_afac, full_bfac, _, _) = factors.factors.factors();
        let alpha_stride = full_afac.len() / factors.nta;
        let beta_stride = full_bfac.len() / factors.ntb;

        // Gather only the active source columns needed by the current sparse parent block.
        afac.par_chunks_mut(nsa)
            .zip(target.aids.par_iter())
            .for_each(|(row, &ta)| {
                let full = &full_afac[ta * alpha_stride..(ta + 1) * alpha_stride];

                for (column, &aid) in aids.iter().enumerate() {
                    let source = source_columns.map_or(aid, |(columns, _)| columns[aid]);
                    row[column] = full[source];
                }
            });

        bfac.par_chunks_mut(nsb)
            .zip(target.bids.par_iter())
            .for_each(|(row, &tb)| {
                let full = &full_bfac[tb * beta_stride..(tb + 1) * beta_stride];

                for (column, &bid) in bids.iter().enumerate() {
                    let source = source_columns.map_or(bid, |(_, columns)| columns[bid]);
                    row[column] = full[source];
                }
            });
    }

    /// `Apply T_{\bar a b} = \sum_a A^{QP}_{\bar a a}D^P_{ab}.`
    /// `The final target rows multiply T by B^{QP}_{\bar b_w b}.`
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `output`: Rank-local persistent population increment.
    /// - `target`: `Target parent block defining \bar a_w and \bar b_w rows.`
    /// - `source`: `Sparse source-parent D^P entries and active positions.`
    /// - `factors`: Active `A^{QP}` and `B^{QP}` factor tables.
    /// - `scratch`: Reusable factor, intermediate, value, and increment storage.
    /// # Returns
    /// - `()`: Adds the A-first blocked contribution to `output`.
    fn apply_overlap_a_first(
        &self,
        output: &mut [f64],
        target: &LocalParentBlock,
        source: FactorisedSource<'_>,
        factors: FactorisedFactors<'_>,
        scratch: &mut OverlapContractionScratch,
    ) {
        let nta = target.aids.len();
        let nsb = source.nbeta;

        scratch.intermediate.clear();
        scratch.intermediate.resize(nta * nsb, 0.0);

        // Form `T_{\bar a b} = \sum_a A^{QP}_{\bar a a}D^P_{ab}`.
        scratch
            .intermediate
            .par_chunks_mut(nsb)
            .enumerate()
            .for_each(|(ta_pos, row)| {
                for entry in source.entries {
                    row[entry.bpos] += factors.alpha(ta_pos, entry.apos) * entry.dn;
                }
            });

        scratch.values.clear();

        if target.contiguous_locals {
            let first = target.first_local;
            let increments = &mut output[first..first + target.targets.len()];

            // Finish `\delta N_w^{QP} = \sum_b T_{\bar a_w b}B^{QP}_{\bar b_w b}`.
            increments
                .par_iter_mut()
                .zip(target.targets.par_iter())
                .for_each(|(increment, t)| {
                    let ta_pos = target.apos[t.a];
                    let tb_pos = target.bpos[t.b];

                    let trow = &scratch.intermediate[ta_pos * nsb..(ta_pos + 1) * nsb];
                    *increment += factors.dot_beta(tb_pos, trow);
                });
        } else {
            scratch.values.resize(target.targets.len(), 0.0);

            scratch
                .values
                .par_iter_mut()
                .zip(target.targets.par_iter())
                .for_each(|(value, t)| {
                    let ta_pos = target.apos[t.a];
                    let tb_pos = target.bpos[t.b];

                    let trow = &scratch.intermediate[ta_pos * nsb..(ta_pos + 1) * nsb];
                    *value = factors.dot_beta(tb_pos, trow);
                });

            for (value, target) in scratch.values.iter().zip(target.targets.iter()) {
                if *value != 0.0 {
                    output[target.local] += value;
                }
            }
        }
    }

    /// `Apply U_{a\bar b} = \sum_b D^P_{ab}B^{QP}_{\bar b b}.`
    /// `The final target rows multiply U by A^{QP}_{\bar a_w a}.`
    /// # Arguments:
    /// - `self`: Shared retained determinant spin factorisation.
    /// - `output`: Rank-local persistent population increment.
    /// - `target`: `Target parent block defining \bar a_w and \bar b_w rows.`
    /// - `source`: `Sparse source-parent D^P entries and active positions.`
    /// - `factors`: Active `A^{QP}` and `B^{QP}` factor tables.
    /// - `scratch`: Reusable factor, intermediate, value, and increment storage.
    /// # Returns
    /// - `()`: Adds the B-first blocked contribution to `output`.
    fn apply_overlap_b_first(
        &self,
        output: &mut [f64],
        target: &LocalParentBlock,
        source: FactorisedSource<'_>,
        factors: FactorisedFactors<'_>,
        scratch: &mut OverlapContractionScratch,
    ) {
        let ntb = target.bids.len();
        let nsa = source.nalpha;

        scratch.intermediate.clear();
        scratch.intermediate.resize(ntb * nsa, 0.0);

        // Form `U_{a\bar b} = \sum_b D^P_{ab}B^{QP}_{\bar b b}`.
        scratch
            .intermediate
            .par_chunks_mut(nsa)
            .enumerate()
            .for_each(|(tb_pos, row)| {
                for entry in source.entries {
                    row[entry.apos] += entry.dn * factors.beta(tb_pos, entry.bpos);
                }
            });

        scratch.values.clear();

        if target.contiguous_locals {
            let first = target.first_local;
            let increments = &mut output[first..first + target.targets.len()];

            // Finish `\delta N_w^{QP} = \sum_a A^{QP}_{\bar a_w a}U_{a\bar b_w}`.
            increments
                .par_iter_mut()
                .zip(target.targets.par_iter())
                .for_each(|(increment, t)| {
                    let ta_pos = target.apos[t.a];
                    let tb_pos = target.bpos[t.b];

                    let urow = &scratch.intermediate[tb_pos * nsa..(tb_pos + 1) * nsa];
                    *increment += factors.dot_alpha(ta_pos, urow);
                });
        } else {
            scratch.values.resize(target.targets.len(), 0.0);

            scratch
                .values
                .par_iter_mut()
                .zip(target.targets.par_iter())
                .for_each(|(value, t)| {
                    let ta_pos = target.apos[t.a];
                    let tb_pos = target.bpos[t.b];

                    let urow = &scratch.intermediate[tb_pos * nsa..(tb_pos + 1) * nsa];

                    *value = factors.dot_alpha(ta_pos, urow);
                });

            for (value, target) in scratch.values.iter().zip(target.targets.iter()) {
                if *value != 0.0 {
                    output[target.local] += value;
                }
            }
        }
    }
}

/// Build same-spin overlap factor rows through the shared same-spin factor-row evaluator.
/// Independent source spin strings are evaluated together so the widest available fixed-rank SIMD
/// kernel is used when applicable, with the scalar overlap evaluator as the fallback.
/// # Arguments:
/// - `pair`: Wick intermediates for the ordered parent pair.
/// - `reps`: Target spin-string payloads and source spin strings in packed evaluation
///   order.
/// - `rows`: Target-row range to fill.
/// - `target_left`: Whether target determinants belong to the left Wick reference.
/// - `alpha`: Whether to build alpha or beta overlap factors.
/// - `out`: Mutable row-major overlap factor table.
/// # Returns:
/// - `()`: Fills `out` overlap factor rows.
pub(super) fn build_spin_overlap_factors<T: NOCIScalar>(
    pair: &WicksPairView<'_, T>,
    reps: (&[SpinStringData], &SpinStringSources),
    rows: Range<usize>,
    target_left: bool,
    alpha: bool,
    out: &mut [T],
) {
    let (target_reps, source_reps) = reps;
    let nsource = source_reps.len();
    let row0 = rows.start;
    let row1 = rows.end;

    out[row0 * nsource..row1 * nsource]
        .par_chunks_mut(nsource)
        .zip(target_reps[row0..row1].par_iter())
        .for_each_init(WickScratchSpin::new, |scratch, (row, &target_rep)| {
            build_spin_overlap_factor_row(
                pair,
                (target_rep, source_reps),
                target_left,
                alpha,
                scratch,
                row,
            );
        });
}

/// Build one same-spin overlap factor row through the shared same-spin factor-row evaluator,
/// which selects AVX-512, AVX2/FMA or scalar evaluation according to the Wick pair, excitation
/// ranks and available CPU features.
/// # Arguments:
/// - `pair`: Wick intermediates for the ordered parent pair.
/// - `reps`: Target spin-string payload and source spin strings in packed evaluation
///   order.
/// - `target_left`: Whether the target determinant belongs to the left Wick reference.
/// - `alpha`: Whether to evaluate alpha-alpha or beta-beta overlap factors.
/// - `scratch`: Reusable spin-resolved Wick evaluator workspace.
/// - `out`: Output same-spin overlap factor row.
/// # Returns:
/// - `()`: Fills `out` for the target spin string.
fn build_spin_overlap_factor_row<T: NOCIScalar>(
    pair: &WicksPairView<'_, T>,
    reps: (SpinStringData, &SpinStringSources),
    target_left: bool,
    alpha: bool,
    scratch: &mut WickScratchSpin<T>,
    out: &mut [T],
) {
    let (target, sources) = reps;
    let (w, scratch) = if alpha {
        (&pair.aa, &mut scratch.aa)
    } else {
        (&pair.bb, &mut scratch.bb)
    };

    xw_spin_factor_row(
        &OverlapFactor,
        w,
        SpinFactorRow {
            target,
            sources,
            target_left,
            out: [out],
        },
        scratch,
    );

    // Restore the target bra when the ordered pair supplied the reverse matrix element.
    if !target_left && T::LANES == 2 {
        for value in out {
            *value = value.conj();
        }
    }
}

impl ParentUpdates {
    /// Construct a temporary empty placeholder while a source block is moved out of scratch.
    /// # Arguments:
    /// - `parent`: Source parent P represented by the placeholder.
    /// # Returns:
    /// - `ParentUpdates`: Empty block without allocated position maps.
    fn empty(parent: usize) -> Self {
        Self {
            parent,
            entries: Vec::new(),
            dets: Vec::new(),
            aids: Vec::new(),
            bids: Vec::new(),
            apos: Vec::new(),
            bpos: Vec::new(),
        }
    }

    /// Construct empty grouped storage for one source parent.
    /// # Arguments:
    /// - `parent`: Source parent P represented by this update block.
    /// - `na`: Maximum number of parent-local a spin strings.
    /// - `nb`: Maximum number of parent-local b spin strings.
    /// # Returns:
    /// - `ParentUpdates`: `Empty D^P storage with inactive position maps.`
    fn new(
        parent: usize,
        na: usize,
        nb: usize,
    ) -> Self {
        Self {
            parent,
            entries: Vec::new(),
            dets: Vec::new(),
            aids: Vec::new(),
            bids: Vec::new(),
            apos: vec![usize::MAX; na],
            bpos: vec![usize::MAX; nb],
        }
    }

    /// Borrow the minimal sparse source required by blocked contractions.
    /// # Arguments:
    /// - `self`: Retained parent-local update storage.
    /// # Returns
    /// - `FactorisedSource`: Sparse amplitudes and active spin dimensions without identity data.
    fn factorised_source(&self) -> FactorisedSource<'_> {
        FactorisedSource {
            entries: &self.entries,
            nalpha: self.aids.len(),
            nbeta: self.bids.len(),
        }
    }

    /// `Add one sparse D^P_{ab} entry and record active spin IDs on first occurrence.`
    /// # Arguments:
    /// - `self`: Retained parent-local update storage.
    /// - `det`: `Source determinant \Omega.`
    /// - `a`: `Source-parent local a spin-string ID a_\Omega.`
    /// - `b`: `Source-parent local b spin-string ID b_\Omega.`
    /// - `dn`: `Sparse pre-overlap update \Delta_\Omega.`
    /// # Returns:
    /// - `()`: Appends one sparse entry and updates active ID maps.
    fn push(
        &mut self,
        det: usize,
        a: usize,
        b: usize,
        dn: f64,
    ) {
        if self.apos[a] == usize::MAX {
            self.apos[a] = self.aids.len();
            self.aids.push(a);
        }

        if self.bpos[b] == usize::MAX {
            self.bpos[b] = self.bids.len();
            self.bids.push(b);
        }

        self.entries.push(SpinUpdate {
            apos: self.apos[a],
            bpos: self.bpos[b],
            dn,
        });
        self.dets.push(det);
    }

    /// `Clear D^P_{ab} while invalidating only IDs active in the last application.`
    /// # Arguments:
    /// - `self`: Grouped source-parent updates to clear.
    /// # Returns:
    /// - `()`: Clears entries and active IDs while retaining allocation capacity.
    fn clear(&mut self) {
        for &a in &self.aids {
            self.apos[a] = usize::MAX;
        }

        for &b in &self.bids {
            self.bpos[b] = usize::MAX;
        }

        self.entries.clear();
        self.dets.clear();
        self.aids.clear();
        self.bids.clear();
    }
}

impl AuxiliaryParentUpdates {
    /// Construct empty BApply source storage for one parent reference.
    /// # Arguments:
    /// - `parent`: Parent reference whose orthonormal MOs define the sources.
    /// # Returns
    /// - `Self`: Empty report-local auxiliary source block.
    fn new(parent: usize) -> Self {
        Self {
            parent,
            entries: Vec::new(),
            aids: Vec::new(),
            bids: Vec::new(),
            apos: Vec::new(),
            bpos: Vec::new(),
        }
    }

    /// Add one coalesced auxiliary-space residual entry.
    /// # Arguments:
    /// - `self`: Parent-local auxiliary source block.
    /// - `det`: Auxiliary determinant receiving `\chi_D^P`.
    /// - `dn`: Coalesced residual amplitude.
    /// # Returns
    /// - `()`: Adds one sparse entry and records newly active spin-string IDs.
    fn push(
        &mut self,
        det: SpinStringPair<AuxiliarySpinStringIndex>,
        dn: f64,
    ) {
        let aid = det.aid.0;
        let bid = det.bid.0;

        if self.apos.len() <= aid {
            self.apos.resize(aid + 1, usize::MAX);
        }
        if self.bpos.len() <= bid {
            self.bpos.resize(bid + 1, usize::MAX);
        }

        // Intern active spin-string IDs once per report source block.
        if self.apos[aid] == usize::MAX {
            self.apos[aid] = self.aids.len();
            self.aids.push(aid);
        }
        if self.bpos[bid] == usize::MAX {
            self.bpos[bid] = self.bids.len();
            self.bids.push(bid);
        }

        self.entries.push(SpinUpdate {
            apos: self.apos[aid],
            bpos: self.bpos[bid],
            dn,
        });
    }

    /// Borrow the sparse source required by the shared blocked overlap contractions.
    /// # Arguments:
    /// - `self`: Parent-local auxiliary source storage.
    /// # Returns
    /// - `FactorisedSource`: Sparse amplitudes and active spin dimensions.
    fn factorised_source(&self) -> FactorisedSource<'_> {
        FactorisedSource {
            entries: &self.entries,
            nalpha: self.aids.len(),
            nbeta: self.bids.len(),
        }
    }

    /// Clear report-local auxiliary source topology while retaining allocations.
    /// # Arguments:
    /// - `self`: Parent-local auxiliary source block.
    /// # Returns
    /// - `()`: Removes sparse entries and invalidates active spin-string positions.
    fn clear(&mut self) {
        for &aid in &self.aids {
            self.apos[aid] = usize::MAX;
        }
        for &bid in &self.bids {
            self.bpos[bid] = usize::MAX;
        }

        self.entries.clear();
        self.aids.clear();
        self.bids.clear();
    }
}
