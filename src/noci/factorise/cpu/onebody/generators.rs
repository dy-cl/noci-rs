// noci/factorise/cpu/onebody/generators.rs
//! Cross-frame NOCI-PT2 products over the singles and doubles of selected determinants.

#[cfg(feature = "gpu")]
#[path = "../../gpu/onebody/generators.rs"]
mod device;

// Restricted type re-exports.
#[cfg(feature = "gpu")]
pub(super) use device::DeviceGeneratorContractions;

// Standard library imports.
use std::collections::BTreeMap;
use std::ops::Range;

// External crate imports.
use mpi::collective::{CommunicatorCollectives, SystemOperation};
use mpi::topology::Communicator;
use rayon::prelude::*;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{NOCIIndex, NOCISpace};
use crate::elements::{FockData, NOCIData};
use crate::hash::FastMap;
use crate::mpiutils::unanimous;

// Parent/sibling imports.
use super::super::contracted::{
    CONTRACTRANK, ContractedPair, ContractionCache, EPSNODES, contractible,
};
use super::super::{SpinFactorisation, ordered_parent_pair};
use super::memory::OneBodyMemory;
use super::{OneBodyLayout, OrbitalPairs};

/// Candidate ranges and the order shared by memory accounting, setup and MPI.
pub(super) struct GeneratorPairs {
    /// Candidate indices in the original vector, grouped by selected determinant.
    ranges: Vec<Range<usize>>,
    /// Selected determinants belonging to each orbital frame.
    frames: Vec<Vec<usize>>,
    /// Identity of each spin occupation in its original frame.
    pub(super) ids: Vec<[usize; 2]>,
    /// Source frames requiring local references for each target frame.
    pairs: Vec<Vec<usize>>,
    /// Rank and number of ranks sharing the ordered products.
    partition: (usize, usize),
}

/// Local references for cross-frame blocks that exceed the original contraction rank.
/// Only the occupations used to describe the replacements change.
pub(super) struct GeneratorContractions<T: NOCIScalar> {
    /// Selected occupations in the original orbital frames, without the candidates.
    pub(super) references: NOCISpace<T>,
    /// String slots, phases and candidate indices relative to each generator.
    pub(super) spin: SpinFactorisation,
    /// Common source order across the rows, restricted to the actual pairs on upload.
    #[cfg(feature = "gpu")]
    pub(super) order: Vec<usize>,
    /// Ordered pairs owned by this rank, grouped by target generator.
    pub(super) rows: Vec<Vec<ContractedPair<T>>>,
}

impl GeneratorPairs {
    /// Visit the target groups in frame order.
    /// # Arguments:
    /// - `self`: Assignment of selected determinants to frames.
    /// # Returns:
    /// - Frame and target generator indices.
    pub(super) fn targets(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.frames
            .iter()
            .enumerate()
            .flat_map(|(q, ts)| ts.iter().map(move |&t| (q, t)))
    }

    /// Visit this rank's sources in the order used for the memory limit.
    /// # Arguments:
    /// - `self`: Assignment of ordered pairs to ranks.
    /// - `q`: Target orbital frame.
    /// - `t`: Target generator.
    /// # Returns:
    /// - Local source generator indices.
    pub(super) fn sources(
        &self,
        q: usize,
        t: usize,
    ) -> impl Iterator<Item = usize> + '_ {
        let (worker, nworker) = self.partition;
        self.pairs[q]
            .iter()
            .flat_map(|&p| &self.frames[p])
            .copied()
            .filter(move |&s| (t * self.ranges.len() + s) % nworker == worker)
    }

    /// Reuse the original frame when all its groups are needed. Otherwise share
    /// one compact layout between every Wick product using this subset.
    /// # Arguments:
    /// - `self`: Original candidate ranges.
    /// - `original`: Original frames followed by any compact layouts.
    /// - `layouts`: Previously constructed subsets.
    /// - `parent`: Original orbital frame.
    /// - `subset`: Selected determinants whose candidates participate.
    /// # Returns:
    /// - Index of the layout in `original`.
    fn layout(
        &self,
        original: &mut SpinFactorisation,
        layouts: &mut BTreeMap<Vec<usize>, usize>,
        parent: usize,
        subset: Vec<usize>,
    ) -> usize {
        if subset.len() == self.frames[parent].len() {
            return parent;
        }
        // Generator indices are unique across frames and every subset is nonempty.
        *layouts.entry(subset).or_insert_with_key(|groups| {
            let frame = &original.parents[parent];
            let compact = frame.factor_subset(groups.iter().flat_map(|&g| {
                let range = &self.ranges[g];
                let start = frame.entries.partition_point(|e| e.det < range.start);
                frame.entries[start..start + range.len()].iter().copied()
            }));
            let next = original.nparents();
            original.parents.push(compact);
            next
        })
    }

    /// Construct the complement of the successful contractions in the original frames.
    /// # Arguments:
    /// - `self`: Required ordered pairs and their candidate ranges.
    /// - `original`: Original strings and any new compact layouts.
    /// - `rows`: Biorthogonal contractions owned by this rank.
    /// - `world`: Ranks sharing the operator.
    /// # Returns:
    /// - Wick products to apply on the CPU or GPU.
    fn complement<T: NOCIScalar>(
        &self,
        original: &mut SpinFactorisation,
        rows: &[Vec<ContractedPair<T>>],
        world: &impl Communicator,
    ) -> Vec<OneBodyLayout> {
        let mut fallback = Vec::new();
        let mut layouts = BTreeMap::new();
        let mut positions = vec![(0, 0); self.ranges.len()];
        for (p, sources) in self.frames.iter().enumerate() {
            for (i, &s) in sources.iter().enumerate() {
                positions[s] = (p, i);
            }
        }
        for (q, targets) in self.frames.iter().enumerate() {
            for &p in &self.pairs[q] {
                let wick = ordered_parent_pair(original, q, p);
                let source = (p, self.frames[p].as_slice());
                for (ss, ts) in Self::uncovered(rows, targets, source, &positions, world) {
                    let target = self.layout(original, &mut layouts, q, ts);
                    let source = self.layout(original, &mut layouts, p, ss);
                    fallback.push(OneBodyLayout::new(original, target, source, wick));
                }
            }
        }
        fallback
    }

    /// Group targets with identical uncovered sources. Each rectangle can then use
    /// ordinary spin factorisation without adding any of the biorthogonal terms twice.
    /// # Arguments:
    /// - `rows`: Successfully constructed pairs on this rank, grouped by target.
    /// - `targets`: Target generators in one original frame.
    /// - `source`: Source frame and its generators.
    /// - `positions`: Frame and within-frame position of each source generator.
    /// - `world`: Ranks sharing the product.
    /// # Returns:
    /// - Disjoint target groups keyed by the source generators still required.
    fn uncovered<T: NOCIScalar>(
        rows: &[Vec<ContractedPair<T>>],
        targets: &[usize],
        source: (usize, &[usize]),
        positions: &[(usize, usize)],
        world: &impl Communicator,
    ) -> BTreeMap<Vec<usize>, Vec<usize>> {
        let (p, sources) = source;
        let width = sources.len();
        let mut groups = BTreeMap::<Vec<usize>, Vec<usize>>::new();
        // Bound the temporary MPI mask even when the number of pairs is large.
        for chunk in targets.chunks((65536 / width).max(1)) {
            let mut local = vec![0u8; chunk.len() * width];
            for (&t, row) in chunk.iter().zip(local.chunks_mut(width)) {
                for pair in &rows[t] {
                    let (frame, i) = positions[pair.source_parent];
                    if frame == p {
                        row[i] = 1;
                    }
                }
            }
            let mut covered = vec![0u8; local.len()];
            world.all_reduce_into(&local[..], &mut covered[..], SystemOperation::max());
            for (&t, row) in chunk.iter().zip(covered.chunks(width)) {
                let missing = sources
                    .iter()
                    .zip(row)
                    .filter_map(|(&s, &done)| (done == 0).then_some(s))
                    .collect::<Vec<_>>();
                if !missing.is_empty() {
                    groups.entry(missing).or_default().push(t);
                }
            }
        }
        groups
    }
}

impl<T: NOCIScalar> GeneratorContractions<T> {
    /// Compare the main matrix products per application before constructing local references.
    /// # Arguments:
    /// - `spin`: Original frames and compact spin layouts.
    /// - `blocks`: Ordered products outside the fixed part of the operator.
    /// - `groups`: Grouped products after choosing the contraction order and splitting for memory.
    /// - `selected`: Determinants that can supply local singles and doubles.
    /// # Returns:
    /// - `bool`: Whether local references have a lower estimated cost on the CPU or GPU.
    pub(super) fn cheaper(
        spin: &SpinFactorisation,
        blocks: &[OneBodyLayout],
        groups: &[OneBodyLayout],
        selected: (&NOCISpace<T>, &[NOCIIndex]),
    ) -> bool {
        let (space, indices) = selected;
        let mut counts = vec![0u128; space.parents().len()];
        for &i in indices {
            counts[space.parent(i)] += 1;
        }

        // Count every selected determinant, even if all its candidates were already generated.
        let sd = (0..counts.len())
            .map(|p| contractible(spin, (p, p)))
            .collect::<Vec<_>>();
        let eligible = |t: usize, s: usize| t != s && !(sd[t] && sd[s]);
        let pairs = blocks
            .iter()
            .filter(|b| eligible(b.target_parent, b.source_parent))
            .map(|b| counts[b.target_parent] * counts[b.source_parent])
            .sum::<u128>();
        if pairs == 0 {
            return false;
        }

        // For q = max(o v), the mixed singles require three products of order q^3.
        // Per spin and interpolation point, allow (2q + 5) q n for singles and
        // 5 q^2 n / 2 for doubles, including the successive occupied transformations.
        let parent = &space.parents()[0];
        let n = parent.ca.ncols() as u128;
        let [a, b] = [parent.oa, parent.ob].map(|occ| {
            let o = occ.count_ones() as u128;
            o * (n - o)
        });
        let q = a.max(b);
        let contracted = 3 * q.pow(3) + EPSNODES.len() as u128 * (9 * q + 10) * q * n;

        // Count both S and F products in the chosen spin order. Reciprocal blocks
        // share Wick factors but apply the matrices in both directions.
        let grouped = groups
            .iter()
            .filter(|g| eligible(g.wick.0, g.wick.1))
            .map(|g| {
                let [s1, s2, t1, t2] = g.dimensions(spin).map(|d| d as u128);
                2 * (1 + u128::from(g.paired)) * t1 * s2 * (s1 + t2)
            })
            .sum::<u128>();
        pairs * contracted < grouped
    }

    /// Partition the candidate vector into consecutive groups in first-generation order.
    /// # Arguments:
    /// - `data`: Original candidate basis and requested excitation orders.
    /// - `selected`: Full determinant space and selected indices in promotion order.
    /// # Returns:
    /// - The generator and range of each nonempty group, or `None` if the candidates
    ///   cannot be represented by the selected singles and doubles in this order.
    fn groups(
        data: &NOCIData<'_, T>,
        selected: (&NOCISpace<T>, &[NOCIIndex]),
    ) -> Option<Vec<(NOCIIndex, Range<usize>)>> {
        let (space, generators) = selected;
        let excit = &data.input.excit;
        if excit.all || excit.orders.iter().any(|&rank| rank > CONTRACTRANK) {
            return None;
        }

        // The pool appends the first occurrence of each determinant in generator order.
        // Promotion only removes entries, so the surviving groups remain consecutive.
        let mut groups = Vec::new();
        let mut end = 0;
        for &generator in generators {
            let frame = space.parent(generator);
            let (oa, ob) = space.occupations(generator);
            let start = end;
            while end < data.space.len() && data.space.parent(NOCIIndex(end)) == frame {
                let (a, b) = data.space.occupations(NOCIIndex(end));
                let rank = (oa & !a).count_ones() + (ob & !b).count_ones();
                if !excit.orders.contains(&(rank as usize)) {
                    break;
                }
                end += 1;
            }

            if start != end {
                groups.push((generator, start..end));
            }
        }
        (end == data.space.len()).then_some(groups)
    }

    /// Build the local contractions for a fixed generalised Fock matrix.
    /// # Arguments:
    /// - `data`: Candidate basis in the original frames.
    /// - `fock`: Generalised Fock matrix of the corrected state.
    /// - `original`: Original spin strings and products to restrict to the uncovered pairs.
    /// - `selected`: Full determinant space and selected indices in promotion order.
    /// - `world`: Ranks sharing the generator pairs.
    /// - `memory`: Remaining host and device memory for the one-body operator.
    /// - `orbitals`: Global count of cross-frame orbital pairs for the solve.
    /// # Returns:
    /// - Local biorthogonal pairs (if any) and the common remaining groups, or
    ///   `None` when no rank can use the biorthogonal representation.
    pub(super) fn new<R: NOCIScalar>(
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
        original: (&mut SpinFactorisation, &[OneBodyLayout]),
        selected: (&NOCISpace<T>, &[NOCIIndex]),
        world: &impl Communicator,
        memory: &mut OneBodyMemory,
        orbitals: &mut OrbitalPairs,
    ) -> Option<(Option<Self>, Vec<OneBodyLayout>)> {
        // Original SD blocks and same-frame Slater–Condon products have their own plans.
        let (original, blocks) = original;
        let nframe = original.nparents();
        if original
            .parents
            .iter()
            .filter(|p| !p.entries.is_empty())
            .count()
            < 2
            || (0..nframe).all(|p| contractible(original, (p, p)))
        {
            return None;
        }

        // Re-intern each physical occupation relative to its selected generator. The normal
        // spin-string constructor supplies the phases of the new hole and particle order.
        let groups = Self::groups(data, selected)?;
        let (space, _) = selected;
        let mut frames = vec![Vec::new(); nframe];
        let mut parents = Vec::with_capacity(groups.len());
        for (g, &(index, _)) in groups.iter().enumerate() {
            let frame = space.parent(index);
            let mut parent = space.parents()[frame].clone();
            (parent.oa, parent.ob) = space.occupations(index);
            parents.push(parent);
            frames[frame].push(g);
        }

        let eligible = |q, p| q != p && !contractible(original, (q, p));
        let mut pairs = vec![Vec::new(); nframe];
        let mut total = 0;
        for (q, targets) in frames.iter().enumerate() {
            for (p, sources) in frames.iter().enumerate() {
                if !targets.is_empty() && !sources.is_empty() && eligible(q, p) {
                    pairs[q].push(p);
                    // Replace the original ordered pair by its local reference pairs.
                    total += targets.len() * sources.len();
                    orbitals.total += targets.len() * sources.len() - 1;
                }
            }
        }

        // Equal occupations share orbitals only within the same frame and spin.
        let mut ids = vec![[0; 2]; parents.len()];
        for groups in &frames {
            let mut seen = FastMap::default();
            for &g in groups {
                for (k, occ) in [parents[g].oa, parents[g].ob].into_iter().enumerate() {
                    ids[g][k] = *seen.entry((k, occ)).or_insert(g);
                }
            }
        }
        let plan = GeneratorPairs {
            ids,
            ranges: groups.into_iter().map(|(_, range)| range).collect(),
            frames,
            pairs,
            partition: (world.rank() as usize, world.size() as usize),
        };

        // A rank that cannot hold the local layout still participates in the reduction.
        // Its original candidate ranges suffice to identify the outstanding Wick rows.
        let temporary = size_of_val(&data.space.pairs[..]) as u128
            + size_of_val(&data.space.labels[..]) as u128;
        let minimum = (temporary, 48 * data.space.len() as u128);
        let mut local = NOCISpace::from_parents(parents);
        if memory.fits(minimum.0, minimum.1) {
            for (g, range) in plan.ranges.iter().enumerate() {
                for det in range.clone() {
                    let (a, b) = data.space.occupations(NOCIIndex(det));
                    local.push(g, a, b, String::new());
                }
            }
        }
        let spin =
            SpinFactorisation::new(&NOCIData::new(data.ao, &local, data.input, data.tol, None));
        let references = local.subset(&[]);
        drop(local);

        let local_data = NOCIData::new(data.ao, &references, data.input, data.tol, None);
        let budget = memory.reserve_generators(&local_data, &spin, &plan, minimum, world);
        orbitals.limit = budget.limit.clone();
        let (mut count, mut remaining) = budget.take((0, 0));
        let mut chosen = vec![Vec::new(); spin.nparents()];
        for (q, t) in plan.targets() {
            if count == 0 {
                break;
            }
            chosen[t].extend(plan.sources(q, t).take(count));
            count -= chosen[t].len();
        }
        let cache = ContractionCache::new(&plan.ids, &chosen);
        let mut rows = chosen
            .into_par_iter()
            .enumerate()
            .map(|(t, sources)| {
                sources
                    .into_iter()
                    .filter_map(|s| {
                        ContractedPair::build((t, s), &spin, &local_data, Some(fock), Some(&cache))
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        drop(cache);
        let requested = data.input.snoci.as_ref().unwrap().factor_tables;
        let replace = |b: &OneBodyLayout| plan.pairs[b.target_parent].contains(&b.source_parent);

        // First try all affordable pairs. If the remaining Wick product has no worker,
        // release pairs from the end of the same rows to make room for its buffers.
        loop {
            let local = rows.iter().map(Vec::len).sum::<usize>();
            let mut fit = 0usize;
            world.all_reduce_into(&local, &mut fit, SystemOperation::sum());
            if fit == 0 {
                return None;
            }
            if local == 0 {
                remaining = *memory;
            }
            let mut fallback = if fit == total {
                Vec::new()
            } else if unanimous(world, data.input.wicks.enabled && data.wicks.is_some()) {
                plan.complement(original, &rows, world)
            } else {
                return None;
            };

            // Group only the uncovered rectangles. The memory check and final
            // operator must use the same spin order, padding and group pairs.
            fallback.extend(blocks.iter().filter(|b| !replace(b)).copied());
            let groups = remaining.group_factors::<T, R>(original, &fallback, world);
            let cost = remaining.factor_memory::<T, R>(original, nframe, groups.iter(), requested);
            if remaining
                .factor_storage::<T, R>(&cost, original, nframe, &groups, requested, world)
                .is_some()
            {
                orbitals.fit += fit;
                *memory = remaining;
                let generators = (local != 0).then_some(Self {
                    references,
                    #[cfg(feature = "gpu")]
                    order: plan.frames.into_iter().flatten().collect(),
                    spin,
                    rows,
                });
                return Some((generators, groups));
            }

            original.parents.truncate(nframe);
            let (mut keep, available) = budget.take(cost.work);
            remaining = available;
            // A failed transformation occupies a position in the budget but has no
            // stored pair. Trim by source index so failures cannot shift the cutoff.
            for (q, t) in plan.targets() {
                let mut n = 0;
                for s in plan.sources(q, t).take(keep) {
                    keep -= 1;
                    if rows[t].get(n).is_some_and(|pair| pair.source_parent == s) {
                        n += 1;
                    }
                }
                rows[t].truncate(n);
            }
            let changed = rows.iter().map(Vec::len).sum::<usize>() < local;
            if unanimous(world, !changed) {
                return None;
            }
        }
    }

    /// Accumulate the rank's cross-frame products at the original candidate indices.
    /// # Arguments:
    /// - `self`: Contractions grouped by target generator.
    /// - `data`: Matrix-element data of the original candidate basis.
    /// - `x`: Replicated input amplitudes.
    /// - `y`: This rank's contributions to the output.
    /// - `lambda`: Overlap coefficient of `F + \lambda S`.
    /// # Returns:
    /// - `()`: Adds this rank’s contributions to `y` in candidate order.
    pub(super) fn apply<R: NOCIScalar + From<T>>(
        &self,
        data: &NOCIData<'_, T>,
        x: &[R],
        y: &mut [R],
        lambda: R,
    ) {
        let local = NOCIData::new(data.ao, &self.references, data.input, data.tol, None);
        let sources = self
            .spin
            .parents
            .par_iter()
            .map(|p| {
                p.entries
                    .iter()
                    .map(|e| (e.a, e.b, x[e.det]))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        // Each target owns a consecutive slice. Reduce sources in order and release the
        // result of each pair before starting the next one.
        let mut rest = y;
        let mut slices = Vec::with_capacity(self.rows.len());
        for parent in &self.spin.parents {
            let (out, tail) = rest.split_at_mut(parent.entries.len());
            slices.push(out);
            rest = tail;
        }

        slices.into_par_iter().enumerate().for_each(|(t, out)| {
            if self.rows[t].is_empty() {
                return;
            }
            let targets = self.spin.parents[t]
                .entries
                .iter()
                .map(|e| (e.det, e.a, e.b))
                .collect::<Vec<_>>();
            for pair in &self.rows[t] {
                let values = pair.apply_pair(
                    &self.spin,
                    &local,
                    &sources[pair.source_parent],
                    &targets,
                    lambda,
                );
                for (sum, (_, value)) in out.iter_mut().zip(values) {
                    *sum += value;
                }
            }
        });
    }
}
