// maths/gpu/gmres/distributed.rs
//! Consecutive row blocks of a column-major Arnoldi basis on multiple GPUs.
//! The operator and the preconditioner still act on full vectors.

// Standard library imports.
use std::ops::Range;

// External crate imports.
use mpi::collective::{CommunicatorCollectives, SystemOperation};
use mpi::datatype::PartitionMut;
use mpi::topology::{Communicator, SimpleCommunicator};

// Parent/sibling imports.
use super::interval;

/// MPI layout shared by every column and every restart of one linear system.
pub(crate) struct ArnoldiRows {
    /// Ranks taking part in the distributed basis operations.
    pub(super) world: SimpleCommunicator,
    /// Rows held by this GPU, in determinant order.
    pub(super) local: Range<usize>,
    /// Number of doubles in the full vector.
    len: usize,
    /// Number of doubles owned by each rank.
    counts: Vec<i32>,
    /// Offset of each rank's block in the full vector, in doubles.
    offsets: Vec<i32>,
}

impl ArnoldiRows {
    /// Split `n` rows evenly when every rank can run GMRES on a GPU.
    /// # Arguments:
    /// - `world`: Ranks applying the operator.
    /// - `device`: Whether this rank can use the GPU operator.
    /// - `n`: Full length of one basis column.
    /// - `lanes`: Number of doubles per entry, one for real or two for complex.
    /// # Returns:
    /// - `Option<Range<usize>>`: Local rows, or `None` for a replicated basis on every rank.
    pub(crate) fn local_rows(
        world: &impl Communicator,
        device: bool,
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
        let mut all = 0;
        world.all_reduce_into(&i32::from(device), &mut all, SystemOperation::min());
        if all == 0 {
            return None;
        }

        Some(interval(n, world.rank() as usize, size))
    }

    /// Prepare the collective operations for a distributed Arnoldi basis.
    /// # Arguments:
    /// - `world`: Ranks applying the operator.
    /// - `device`: Whether this rank can use the GPU operator.
    /// - `n`: Full length of one basis column.
    /// - `lanes`: Number of doubles per entry, one for real or two for complex.
    /// # Returns:
    /// - `Option<Self>`: Row layout, or `None` for a replicated basis on every rank.
    pub(crate) fn new(
        world: &impl Communicator,
        device: bool,
        n: usize,
        lanes: usize,
    ) -> Option<Self> {
        let local = Self::local_rows(world, device, n, lanes)?;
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

    /// Gather one direction or combined correction in determinant order.
    /// # Arguments:
    /// - `self`: Row layout.
    /// - `part`: This rank's entries, with adjacent real and imaginary parts.
    /// # Returns:
    /// - `Vec<f64>`: The full vector on each rank.
    pub(super) fn gather(
        &self,
        part: &[f64],
    ) -> Vec<f64> {
        let mut full = vec![0.0; self.len];
        let mut parts = PartitionMut::new(&mut full[..], &self.counts[..], &self.offsets[..]);
        self.world.all_gather_varcount_into(part, &mut parts);
        full
    }
}
