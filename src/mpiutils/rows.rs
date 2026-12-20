// mpiutils/rows.rs
//! Consecutive row blocks shared across MPI ranks, in determinant order.

// Standard library imports.
use std::ops::Range;

// External crate imports.
use mpi::collective::CommunicatorCollectives;
use mpi::datatype::PartitionMut;
use mpi::topology::{Communicator, SimpleCommunicator};
use ndarray::Array1;
use num_complex::Complex64;

// Crate-root imports.
use crate::NOCIScalar;

// Parent/sibling imports.
use super::unanimous;

/// MPI layout shared by all products in one solve.
pub(crate) struct DistributedRows {
    /// Ranks taking part in the distributed basis operations.
    pub(crate) world: SimpleCommunicator,
    /// Rows held by this rank, in determinant order.
    pub(crate) local: Range<usize>,
    /// Number of doubles in the full vector.
    len: usize,
    /// Number of doubles owned by each rank.
    counts: Vec<i32>,
    /// Offset of each rank's block in the full vector, in doubles.
    offsets: Vec<i32>,
}

impl DistributedRows {
    /// Split `n` rows evenly when all ranks can participate.
    /// # Arguments:
    /// - `world`: Ranks applying the operator.
    /// - `enabled`: Whether this rank can participate.
    /// - `n`: Full length of one basis column.
    /// - `lanes`: Number of doubles per entry, one for real or two for complex.
    /// # Returns:
    /// - `Option<Range<usize>>`: Local rows, or `None` for replicated storage.
    pub(crate) fn local_rows(
        world: &impl Communicator,
        enabled: bool,
        n: usize,
        lanes: usize,
    ) -> Option<Range<usize>> {
        let size = world.size() as usize;
        // Keep the original path for one rank, empty blocks or an MPI count overflow.
        if size == 1 || n < size || n > i32::MAX as usize / lanes {
            return None;
        }

        // A rank may have fallen back to the CPU when building its operator.
        // All ranks must agree before any of them enters the extra collectives.
        if !unanimous(world, enabled) {
            return None;
        }

        Some(interval(n, world.rank() as usize, size))
    }

    /// Prepare the collective operations for a distributed matrix or basis.
    /// # Arguments:
    /// - `world`: Ranks applying the operator.
    /// - `enabled`: Whether this rank can participate.
    /// - `n`: Full length of one basis column.
    /// - `lanes`: Number of doubles per entry, one for real or two for complex.
    /// # Returns:
    /// - `Option<Self>`: Row layout, or `None` for replicated storage.
    pub(crate) fn new(
        world: &impl Communicator,
        enabled: bool,
        n: usize,
        lanes: usize,
    ) -> Option<Self> {
        let local = Self::local_rows(world, enabled, n, lanes)?;
        let size = world.size() as usize;
        let (counts, offsets) = (0..size)
            .map(|rank| {
                let rows = interval(n, rank, size);
                ((lanes * rows.len()) as i32, (lanes * rows.start) as i32)
            })
            .unzip();

        Some(Self {
            world: world.duplicate(),
            local,
            len: n * lanes,
            counts,
            offsets,
        })
    }

    /// Gather disjoint segments of a real or complex host vector.
    /// # Arguments:
    /// - `self`: Row layout.
    /// - `part`: Entries owned by this rank.
    /// # Returns:
    /// - `Array1<T>`: All entries in determinant order.
    pub(crate) fn gather_array1<T: NOCIScalar + Into<Complex64>>(
        &self,
        part: &Array1<T>,
    ) -> Array1<T> {
        let mut lanes = Vec::with_capacity(part.len() * T::LANES);
        for &x in part {
            let z: Complex64 = x.into();
            lanes.extend_from_slice(&[z.re, z.im][..T::LANES]);
        }
        let full = self.gather(&lanes);
        Array1::from_iter(
            full.chunks_exact(T::LANES)
                .map(|z| T::from_real(z[0]) + T::from_imag(z.get(1).copied().unwrap_or(0.0))),
        )
    }

    /// Gather one vector in determinant order.
    /// # Arguments:
    /// - `self`: Row layout.
    /// - `part`: This rank's entries, with adjacent real and imaginary parts.
    /// # Returns:
    /// - `Vec<f64>`: The full vector on each rank.
    pub(crate) fn gather(
        &self,
        part: &[f64],
    ) -> Vec<f64> {
        let mut full = vec![0.0; self.len];
        let mut parts = PartitionMut::new(&mut full[..], &self.counts[..], &self.offsets[..]);
        self.world.all_gather_varcount_into(part, &mut parts);
        full
    }
}

/// Distribute the remainder over the first ranks, one extra row each.
/// # Arguments:
/// - `n`: Number of rows.
/// - `rank`: Zero-based rank.
/// - `size`: Number of ranks.
/// # Returns:
/// - `Range<usize>`: Consecutive rows owned by `rank`.
pub(crate) fn interval(
    n: usize,
    rank: usize,
    size: usize,
) -> Range<usize> {
    let start = rank * (n / size) + rank.min(n % size);
    start..start + n / size + usize::from(rank < n % size)
}
