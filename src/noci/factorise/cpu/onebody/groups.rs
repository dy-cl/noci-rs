// noci/factorise/cpu/onebody/groups.rs
//! Compact spin rectangles for the two dense products in a one-body contraction.

// Standard library imports.
use std::cmp::Reverse;

// Crate-root imports.
use crate::hash::FastMap;

// Parent/sibling imports.
use super::super::{FactorEntry, ParentSpinSpace, SpinFactorisation};
use super::OneBodyContraction;

/// Ordered spin rectangles for one term of `Y^Q = \sum_P (F^{QP} + \lambda S^{QP}) C^P`.
#[derive(Clone, Copy)]
pub(in crate::noci::factorise) struct OneBodyLayout {
    /// Canonical original orbital frames and whether the target is on the left.
    pub(in crate::noci::factorise) wick: (usize, usize, bool),
    /// Target layout in the spin factorisation.
    pub(in crate::noci::factorise) target_parent: usize,
    /// Source layout in the spin factorisation.
    pub(in crate::noci::factorise) source_parent: usize,
    /// First spin to contract.
    pub(in crate::noci::factorise) contraction: OneBodyContraction,
    /// Use the same spin factors for the reciprocal product.
    pub(super) paired: bool,
}

impl OneBodyLayout {
    /// Choose between the `\Theta` and `\Xi` intermediates using the padded dimensions.
    /// # Arguments:
    /// - `spin`: Original and compact spin layouts.
    /// - `target_parent`: Target layout.
    /// - `source_parent`: Source layout.
    /// - `wick`: Canonical original frame pair and bra orientation.
    /// # Returns:
    /// - `Self`: Factor and contraction order for this rectangle.
    pub(in crate::noci::factorise) fn new(
        spin: &SpinFactorisation,
        target_parent: usize,
        source_parent: usize,
        wick: (usize, usize, bool),
    ) -> Self {
        let (alpha, beta) = costs(
            spin.parent_component_counts(target_parent),
            spin.parent_component_counts(source_parent),
        );
        let contraction = if alpha <= beta {
            OneBodyContraction::AFirst
        } else {
            OneBodyContraction::BFirst
        };

        Self {
            wick,
            target_parent,
            source_parent,
            contraction,
            paired: false,
        }
    }

    /// Order the dimensions so that the first product contracts `s_1` and the second contracts `s_2`.
    /// # Arguments:
    /// - `self`: Ordered source and target layouts.
    /// - `spin`: Original and compact spin layouts.
    /// # Returns:
    /// - `[usize; 4]`: Source and target dimensions `[s_1, s_2, t_1, t_2]`.
    pub(in crate::noci::factorise) fn dimensions(
        &self,
        spin: &SpinFactorisation,
    ) -> [usize; 4] {
        let (sa, sb) = spin.parent_component_counts(self.source_parent);
        let (ta, tb) = spin.parent_component_counts(self.target_parent);
        match self.contraction {
            OneBodyContraction::AFirst => [sa, sb, ta, tb],
            OneBodyContraction::BFirst => [sb, sa, tb, ta],
        }
    }

    /// Retain one layout for each pair of reciprocal products.
    /// # Arguments:
    /// - `blocks`: All directed products, including any one-sided remainders.
    /// # Returns:
    /// - `Vec<Self>`: Disjoint products, each with its reverse if present.
    pub(super) fn pair(blocks: Vec<Self>) -> Vec<Self> {
        let mut positions = FastMap::default();
        let mut pairs: Vec<Self> = Vec::new();
        for block in blocks {
            let (t, s) = (block.target_parent, block.source_parent);
            // In a partial covering only one direction may be present. A diagonal
            // group always contributes once, even when its parent has been split.
            if let Some(i) = positions.remove(&(s, t)) {
                pairs[i] = Self {
                    paired: true,
                    ..block
                };
            } else {
                if t != s {
                    positions.insert((t, s), pairs.len());
                }
                pairs.push(block);
            }
        }
        pairs
    }

    /// Distribute complete pairs so that ranks never regenerate each other's factors.
    /// # Arguments:
    /// - `groups`: Spin products after grouping reciprocal layouts.
    /// - `spin`: Compact strings of the original frames.
    /// - `partition`: This worker's index and the number of eligible workers.
    /// # Returns:
    /// - `Vec<Self>`: Only the products assigned to this worker.
    pub(super) fn local(
        mut groups: Vec<Self>,
        spin: &SpinFactorisation,
        partition: (usize, usize),
    ) -> Vec<Self> {
        let (worker, workers) = partition;
        if workers == 1 {
            return groups;
        }

        // The number of Wick factors sets both the generation cost and table size.
        // Place the largest products first and break ties in rank order.
        let size = |group: &Self| {
            let [s1, s2, t1, t2] = group.dimensions(spin);
            s1 * t1 + s2 * t2
        };
        groups.sort_by_key(|group| Reverse(size(group)));
        let mut loads = vec![0u128; workers];
        groups.retain(|group| {
            let mut owner = 0;
            for i in 1..workers {
                if loads[i] < loads[owner] {
                    owner = i;
                }
            }
            loads[owner] += size(group) as u128;
            owner == worker
        });
        groups
    }
}

/// Count the products `t_1 s_2 (s_1 + t_2)` in both spin orders, omitting common factors.
/// # Arguments:
/// - `target`: Target `\alpha` and `\beta` counts.
/// - `source`: Source `\alpha` and `\beta` counts.
/// # Returns:
/// - `(u128, u128)`: Costs for `\alpha` first and `\beta` first.
fn costs(
    target: (usize, usize),
    source: (usize, usize),
) -> (u128, u128) {
    let (ta, tb) = (target.0 as u128, target.1 as u128);
    let (sa, sb) = (source.0 as u128, source.1 as u128);
    (ta * sb * (sa + tb), tb * sa * (sb + ta))
}

/// Group each uncovered rectangle by spin reuse before forming `Y^Q`.
/// # Arguments:
/// - `spin`: Parent layouts to which compact groups are appended in determinant order.
/// - `blocks`: Ordered products still required after orbital biorthogonalisation.
/// - `limit`: Maximum number of entries in any single padded matrix, at least one.
/// # Returns:
/// - `Vec<OneBodyLayout>`: Disjoint products retaining the original Wick orientations.
pub(in crate::noci::factorise) fn group_spin_strings(
    spin: &mut SpinFactorisation,
    blocks: &[OneBodyLayout],
    limit: usize,
) -> Vec<OneBodyLayout> {
    if blocks.is_empty() {
        return Vec::new();
    }

    let n = spin.nparents();
    let mut neighbours = vec![Vec::new(); n];
    for b in blocks {
        neighbours[b.target_parent].push(b.source_parent);
        neighbours[b.source_parent].push(b.target_parent);
    }

    // A determinant with repeated `\alpha` and rare `\beta` strings belongs on the
    // negative side of `1/d_\alpha - 1/d_\beta`. Bin once for all cuts `\pm 2^{-k}`.
    const CUTS: usize = 16;
    const BINS: usize = 2 * CUTS + 1;
    let edges = std::array::from_fn::<_, { BINS - 1 }, _>(|i| {
        if i < CUTS {
            -1.0 / (2 << i) as f64
        } else {
            1.0 / (1 << (BINS - 1 - i)) as f64
        }
    });
    let bin = |p: &ParentSpinSpace, e: FactorEntry| {
        let d = 1.0 / p.entries_by_a[e.a].len() as f64 - 1.0 / p.entries_by_b[e.b].len() as f64;
        edges.partition_point(|&cut| cut < d)
    };

    // Each string contributes once to the extent of every group it touches.
    let mut shapes = Vec::with_capacity(n);
    for (i, parent) in spin.parents.iter().enumerate() {
        let (na, nb) = spin.parent_component_counts(i);
        let mut choices = vec![[(0, 0), (na, nb), (0, 0)]];
        if !neighbours[i].is_empty() && parent.entries.len() < na.saturating_mul(nb) {
            let mut alpha = vec![0u64; na];
            let mut beta = vec![0u64; nb];
            for &entry in &parent.entries {
                let flag = 1u64 << bin(parent, entry);
                alpha[entry.a] |= flag;
                beta[entry.b] |= flag;
            }

            for k in 1..=CUTS {
                let left = (1u64 << k) - 1;
                let right = left << (BINS - k);
                choices.push([left, !(left | right), right].map(|mask| {
                    let count = |flags: &[u64]| flags.iter().filter(|&&x| x & mask != 0).count();
                    (count(&alpha), count(&beta))
                }));
            }
        }
        shapes.push(choices);
    }

    // Choose one cut per layout across all its partners. A second sweep allows the
    // first layouts to account for the later choices without searching all tuples.
    let mut cuts = vec![0; n];
    for _ in 0..2 {
        for (i, choices) in shapes.iter().enumerate() {
            if choices.len() == 1 {
                continue;
            }
            let cost = |&k: &usize| {
                let mut total = 0;
                for &j in &neighbours[i] {
                    let l = if i == j { k } else { cuts[j] };
                    for t in choices[k] {
                        for s in shapes[j][l] {
                            let (a, b) = costs(t, s);
                            total += a.min(b);
                        }
                    }
                }
                total
            };
            cuts[i] = (0..choices.len())
                .filter(|&k| k == 0 || choices[k] != choices[k - 1])
                .min_by_key(cost)
                .unwrap_or_default();
        }
    }

    drop(shapes);
    drop(neighbours);

    // Compact each partition once, sharing it between all source and target uses.
    let mut groups = vec![Vec::new(); n];
    for (i, &k) in cuts.iter().enumerate() {
        if spin.parents[i].entries.is_empty() {
            continue;
        }
        if k == 0 {
            groups[i].push(i);
            continue;
        }
        for range in [0..k, k..BINS - k, BINS - k..BINS] {
            let parent = &spin.parents[i];
            let entries = parent
                .entries
                .iter()
                .copied()
                .filter(|&e| range.contains(&bin(parent, e)));
            let group = parent.factor_subset(entries);
            if !group.entries.is_empty() {
                groups[i].push(spin.nparents());
                spin.parents.push(group);
            }
        }
    }

    // Check the input, output, first intermediate and the two same-spin tables.
    // Halve only the longest dimension of each oversized pair, then reassess its order.
    let limit = limit.max(1);
    loop {
        let mut split = vec![false; spin.nparents()];
        let mut layouts = Vec::new();
        for b in blocks {
            for &t in &groups[b.target_parent] {
                for &s in &groups[b.source_parent] {
                    let layout = OneBodyLayout::new(spin, t, s, b.wick);
                    let [s1, s2, t1, t2] = layout.dimensions(spin);
                    if [(s1, s2), (t1, t2), (t1, s2), (t1, s1), (t2, s2)]
                        .iter()
                        .any(|&(a, b)| a.checked_mul(b).is_none_or(|cells| cells > limit))
                    {
                        split[if s1.max(s2) > t1.max(t2) { s } else { t }] = true;
                    } else {
                        layouts.push(layout);
                    }
                }
            }
        }
        if !split.contains(&true) {
            return layouts;
        }

        // Reuse the slot of a compact group, leaving all original layouts intact.
        for ids in &mut groups {
            for k in 0..ids.len() {
                let id = ids[k];
                if !split[id] {
                    continue;
                }
                let p = &spin.parents[id];
                let (a, b) = spin.parent_component_counts(id);
                let [lo, hi] = [false, true].map(|upper| {
                    p.factor_subset(p.entries.iter().copied().filter(|e| {
                        let second = if a >= b { e.a >= a / 2 } else { e.b >= b / 2 };
                        second == upper
                    }))
                });

                if id < n {
                    ids[k] = spin.nparents();
                    spin.parents.push(lo);
                } else {
                    spin.parents[id] = lo;
                }
                ids.push(spin.nparents());
                spin.parents.push(hi);
            }
        }
    }
}
