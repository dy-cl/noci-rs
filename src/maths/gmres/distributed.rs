// maths/gmres/distributed.rs
//! MPI row ownership and communication shared by the host and device Arnoldi bases.
//! Only the active direction and the correction need all rows at once.

// Standard library imports.
use std::cell::RefCell;
use std::ops::Range;

// External crate imports.
use mpi::collective::{CommunicatorCollectives, SystemOperation};
use mpi::datatype::PartitionMut;
use mpi::topology::{Communicator, SimpleCommunicator};

// Parent/sibling imports.
use super::interval;

/// Consecutive rows of every basis column, with MPI counts in real doubles.
pub(crate) struct ArnoldiRows {
    /// Communicator for this solve.
    world: SimpleCommunicator,
    /// Candidate indices owned by this rank.
    pub(super) local: Range<usize>,
    /// Number of doubles in one complete column.
    len: usize,
    /// Number of doubles owned by each rank.
    counts: Vec<i32>,
    /// Offset of each rank's block in the full vector, in doubles.
    offsets: Vec<i32>,
    /// Send and receive buffers reused by each blocking collective on the calling thread.
    scratch: RefCell<(Vec<f64>, Vec<f64>)>,
}

impl ArnoldiRows {
    /// Identify the rows held here before allocating basis storage.
    /// # Arguments:
    /// - `world`: Ranks participating in the solve.
    /// - `n`: Global number of rows.
    /// - `lanes`: Doubles per entry, one for real or two for complex.
    /// # Returns:
    /// - `Option<Range<usize>>`: Local rows, or `None` for a replicated vector.
    pub(crate) fn local_rows(
        world: &impl Communicator,
        n: usize,
        lanes: usize,
    ) -> Option<Range<usize>> {
        let size = world.size() as usize;
        if size == 1 || n < size || n > i32::MAX as usize / lanes {
            return None;
        }

        Some(interval(n, world.rank() as usize, size))
    }

    /// Prepare the collective operations for all columns sharing a row distribution.
    /// # Arguments:
    /// - `world`: Ranks participating in the solve.
    /// - `n`: Global number of rows.
    /// - `lanes`: Doubles per entry, one for real or two for complex.
    /// # Returns:
    /// - `Option<Self>`: Row layout, or `None` for a replicated vector.
    pub(crate) fn new(
        world: &impl Communicator,
        n: usize,
        lanes: usize,
    ) -> Option<Self> {
        let local = Self::local_rows(world, n, lanes)?;
        let size = world.size() as usize;

        // MPI addresses real doubles, while the basis and checkpoints index whole scalars.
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
            scratch: RefCell::new((Vec::new(), vec![0.0; n * lanes])),
        })
    }

    /// Reconstruct a full direction or correction in candidate order.
    /// # Arguments:
    /// - `self`: Layout shared by all columns of the basis.
    /// - `read`: Copy the local entries to the send buffer.
    /// - `write`: Read the gathered entries into the target vector.
    /// # Returns:
    /// - `V`: Replicated vector on the host or device.
    pub(super) fn gather<V>(
        &self,
        read: impl FnOnce(&mut [f64]),
        write: impl FnOnce(&[f64]) -> V,
    ) -> V {
        // Preserve the allocation when alternating between local and full vectors.
        let (send, full) = &mut *self.scratch.borrow_mut();
        let len = self.counts[self.world.rank() as usize] as usize;
        if send.len() < len {
            send.resize(len, 0.0);
        }
        read(&mut send[..len]);

        // Each rank contributes its own, possibly unequal, block of rows.
        let full = &mut full[..self.len];
        let mut parts = PartitionMut::new(&mut *full, &self.counts[..], &self.offsets[..]);
        self.world
            .all_gather_varcount_into(&send[..len], &mut parts);

        write(full)
    }

    /// Sum partial products `y = \sum_p y_p` before applying a projection or basis update.
    /// # Arguments:
    /// - `self`: Layout of the distributed basis.
    /// - `v`: Local product, overwritten by the global sum.
    /// - `len`: Product length in doubles.
    /// - `read`: Copy the local product into the send buffer.
    /// - `write`: Copy the global sum back and optionally accumulate its coefficients.
    /// # Returns:
    /// - `()`: Overwrites the product with its sum across ranks.
    pub(super) fn sum_product<V: ?Sized>(
        &self,
        v: &mut V,
        len: usize,
        read: impl FnOnce(&V, &mut [f64]),
        write: impl FnOnce(&mut V, &[f64]),
    ) {
        // The operator uses a full vector, Gram-Schmidt only the leading coefficients.
        let (send, recv) = &mut *self.scratch.borrow_mut();
        if send.len() < len {
            send.resize(len, 0.0);
        }
        if recv.len() < len {
            recv.resize(len, 0.0);
        }
        read(v, &mut send[..len]);

        // Both backends use the same real or interleaved complex representation.
        self.world
            .all_reduce_into(&send[..len], &mut recv[..len], SystemOperation::sum());

        write(v, &recv[..len]);
    }

    /// Combine disjoint row norms as `\lVert w\rVert = (\sum_p \lVert w_p\rVert^2)^{1/2}`.
    /// # Arguments:
    /// - `self`: Distributed basis layout.
    /// - `local`: Norm of the local part of the orthogonalised direction.
    /// # Returns:
    /// - `f64`: Global norm for the next basis column.
    pub(super) fn norm(
        &self,
        local: f64,
    ) -> f64 {
        let mut total = 0.0f64;
        self.world
            .all_reduce_into(&(local * local), &mut total, SystemOperation::sum());

        total.sqrt()
    }

    /// Agree on the largest replicated residual norm so all ranks stop together.
    /// # Arguments:
    /// - `self`: Distributed basis layout.
    /// - `norm`: Norm of the full residual on this rank.
    /// # Returns:
    /// - `f64`: Common norm for convergence testing and the initial basis column.
    pub(super) fn residual_norm(
        &self,
        norm: f64,
    ) -> f64 {
        let mut largest = 0.0;
        self.world
            .all_reduce_into(&norm, &mut largest, SystemOperation::max());

        largest
    }
}
