// noci/selected/candidate.rs

// Standard library imports.
use std::collections::HashSet;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::space::for_each_excitation;
use crate::determinant::{Bits, NOCIIndex, NOCISpace};
use crate::input::Input;
use crate::time_call;

pub(in crate::noci::selected) struct CandidatePool {
    /// Current pool candidates.
    pub(in crate::noci::selected) candidates: Vec<NOCIIndex>,
    /// Identities `(parent, occ_\alpha, occ_\beta)` of every selected or candidate determinant.
    /// All excitation paths to the same occupations in one parent share an identity.
    known: HashSet<(usize, Bits, Bits)>,
}

impl CandidatePool {
    /// Construct the initial candidate pool of determinants from the current selected space.
    /// Each distinct determinant `(parent, occ_\alpha, occ_\beta)` enters the pool once, and none
    /// that is already selected.
    /// # Arguments
    /// - `space`: Mutable determinant space used to generate candidates.
    /// - `selected_space`: Current selected nonorthogonal determinant space.
    /// - `input`: User-defined input options.
    /// # Returns
    /// - `CandidatePool`: Initial candidate pool containing all distinct generated candidates.
    pub(in crate::noci::selected) fn new<T: NOCIScalar>(
        space: &mut NOCISpace<T>,
        selected_space: &[NOCIIndex],
        input: &Input,
    ) -> Self {
        time_call!(crate::timers::selected::add_candidate_pool_new, {
            let mut pool = Self {
                candidates: Vec::new(),
                known: HashSet::new(),
            };

            // The selected determinants are known before any candidate is generated.
            for &index in selected_space {
                let (oa, ob) = space.occupations(index);
                pool.known.insert((space.parent(index), oa, ob));
            }

            pool.extend(space, selected_space, input);

            pool
        })
    }

    /// Update the candidate pool once the selected space has grown.
    /// # Arguments
    /// - `space`: Mutable determinant space used to generate new candidates.
    /// - `newly_selected`: Determinants added on the most recent SNOCI iteration.
    /// - `input`: User-defined input options.
    /// # Returns
    /// - `()`: Updates the pool in place by removing newly selected states and appending
    ///   determinants not yet selected or in the pool.
    pub(in crate::noci::selected) fn update<T: NOCIScalar>(
        &mut self,
        space: &mut NOCISpace<T>,
        newly_selected: &[NOCIIndex],
        input: &Input,
    ) {
        time_call!(crate::timers::selected::add_candidate_pool_update, {
            if newly_selected.is_empty() {
                return;
            }

            // Selected candidates leave the pool but stay known, so they are never regenerated.
            let selected: HashSet<NOCIIndex> = newly_selected.iter().copied().collect();
            self.candidates.retain(|index| !selected.contains(index));

            self.extend(space, newly_selected, input);
        })
    }

    /// Append the distinct single and double excitations of `generators` that are neither
    /// selected nor already in the pool.
    /// # Arguments
    /// - `space`: Mutable determinant space receiving the new candidates.
    /// - `generators`: Determinants whose excitations are generated.
    /// - `input`: User-defined input options.
    /// # Returns
    /// - `()`: Updates the pool and its known identities in place.
    fn extend<T: NOCIScalar>(
        &mut self,
        space: &mut NOCISpace<T>,
        generators: &[NOCIIndex],
        input: &Input,
    ) {
        for &source in generators {
            // Appending a child can reallocate either spin-string list. Keep just this source.
            let parent = space.parent(source);
            let alpha = space.alpha(source).clone();
            let beta = space.beta(source).clone();

            for_each_excitation(&alpha, &beta, input, |oa, ob| {
                if self.known.insert((parent, oa, ob)) {
                    // SNOCI uses the parent label and occupations. Excitation path labels
                    // are only needed for the labelled NOCI basis.
                    self.candidates
                        .push(space.push(parent, oa, ob, String::new()));
                }
            });
        }
    }
}
