// noci/factorise/onebody/generators.rs
//! Cross-frame NOCI-PT2 products over the singles and doubles of selected determinants.

#[cfg(feature = "gpu")]
mod device;

// Restricted type re-exports.
#[cfg(feature = "gpu")]
pub(super) use device::DeviceGeneratorContractions;

// Standard library imports.
use std::ops::Range;

// External crate imports.
use mpi::topology::Communicator;
use rayon::prelude::*;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{NOCIIndex, NOCISpace};
use crate::elements::{FockData, NOCIData};

// Parent/sibling imports.
use super::super::SpinFactorisation;
use super::super::contracted::{CONTRACTRANK, ContractedPair, contractible};
use super::OrbitalPairs;
use super::memory::{OneBodyMemory, unanimous};

/// Local references for cross-frame blocks that exceed the original contraction rank.
/// Only the occupations used to describe the replacements change.
pub(super) struct GeneratorContractions<T: NOCIScalar> {
    /// Selected occupations in the original orbital frames, without the candidates.
    pub(super) references: NOCISpace<T>,
    /// String slots, phases and candidate indices relative to each generator.
    pub(super) spin: SpinFactorisation,
    /// Ordered pairs owned by this rank, grouped by target generator.
    pub(super) rows: Vec<Vec<ContractedPair<T>>>,
    /// Original frame pairs replaced in full, on every rank.
    pub(super) covered: Vec<Vec<bool>>,
}

impl<T: NOCIScalar> GeneratorContractions<T> {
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
    /// - `original`: Spin strings in the original frames.
    /// - `selected`: Full determinant space and selected indices in promotion order.
    /// - `world`: Ranks sharing the generator pairs.
    /// - `memory`: Remaining host and device memory for the one-body operator.
    /// - `orbitals`: Global count of cross-frame orbital pairs for the solve.
    /// # Returns:
    /// - The local contraction plan, or `None` when no original frame pair can use it.
    pub(super) fn new(
        data: &NOCIData<'_, T>,
        fock: &FockData<'_, T>,
        original: &SpinFactorisation,
        selected: (&NOCISpace<T>, &[NOCIIndex]),
        world: &impl Communicator,
        memory: &mut OneBodyMemory,
        orbitals: &mut OrbitalPairs,
    ) -> Option<Self> {
        // Original SD blocks and same-frame Slater–Condon products have their own plans.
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
        for (q, targets) in frames.iter().enumerate() {
            for (p, sources) in frames.iter().enumerate() {
                if !targets.is_empty() && !sources.is_empty() && eligible(q, p) {
                    pairs[q].push(p);
                    // Replace the original ordered pair by its local reference pairs.
                    orbitals.total += targets.len() * sources.len() - 1;
                }
            }
        }

        // The shared candidate layout must fit before even one local pair can be stored.
        let entries = data.space.len() as u128;
        let temporary = size_of_val(&data.space.pairs[..]) as u128
            + size_of_val(&data.space.labels[..]) as u128;
        if let Err(reason) = memory.check(world, temporary, 48 * entries) {
            orbitals.limit = Some(reason);
            return None;
        }

        let mut local = NOCISpace::from_parents(parents);
        for (g, (_, range)) in groups.into_iter().enumerate() {
            for det in range {
                let (a, b) = data.space.occupations(NOCIIndex(det));
                local.push(g, a, b, String::new());
            }
        }
        let spin =
            SpinFactorisation::new(&NOCIData::new(data.ao, &local, data.input, data.tol, None));
        let references = local.subset(&[]);
        drop(local);

        // Size exactly the same ordered pairs as this rank will build and apply.
        let local_data = NOCIData::new(data.ao, &references, data.input, data.tol, None);
        let (worker, nworker) = (world.rank() as usize, world.size() as usize);
        let owned = |t: usize, s: usize| (t * spin.nparents() + s) % nworker == worker;
        let mut remaining = *memory;
        if let Err((fit, reason)) =
            remaining.reserve_generators(&local_data, &spin, &frames, &pairs, owned, world)
        {
            orbitals.fit += fit;
            orbitals.limit = Some(reason);
            return None;
        }

        // Every rank must agree on coverage, including ranks that own no pairs in a block.
        // A singular pairing beyond the deformation order invalidates the whole frame block.
        let mut covered = vec![vec![false; nframe]; nframe];
        let mut rows = (0..spin.nparents()).map(|_| Vec::new()).collect::<Vec<_>>();
        for (q, targets) in frames.iter().enumerate() {
            for &p in &pairs[q] {
                let sources = &frames[p];
                let block = targets
                    .par_iter()
                    .map(|&t| {
                        let mut row = Vec::new();
                        for &s in sources {
                            if owned(t, s) {
                                row.push(ContractedPair::new(
                                    (t, s),
                                    &spin,
                                    &local_data,
                                    Some(fock),
                                )?);
                            }
                        }
                        Some((t, row))
                    })
                    .collect::<Option<Vec<_>>>();

                if unanimous(world, block.is_some())
                    && let Some(block) = block
                {
                    covered[q][p] = true;
                    orbitals.fit += targets.len() * sources.len();
                    for (t, row) in block {
                        rows[t].extend(row);
                    }
                }
            }
        }

        if !covered.iter().flatten().any(|&v| v) {
            return None;
        }
        *memory = remaining;
        Some(Self {
            references,
            spin,
            rows,
            covered,
        })
    }

    /// Accumulate the rank's cross-frame products at the original candidate indices.
    /// # Arguments:
    /// - `self`: Contractions grouped by target generator.
    /// - `data`: Matrix-element data of the original candidate basis.
    /// - `x`: Replicated input amplitudes.
    /// - `y`: This rank's contributions to the output.
    /// - `lambda`: Overlap coefficient of `F + \lambda S`.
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
