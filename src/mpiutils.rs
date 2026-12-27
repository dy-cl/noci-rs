// mpiutils.rs

mod rows;

// Restricted type re-exports.
pub(crate) use rows::DistributedRows;

// Restricted function re-exports.
pub(crate) use rows::{from_lanes, interval, read_lanes};

// Standard library imports.
use std::{ffi::c_void, ptr};

// External crate imports.
use mpi::collective::SystemOperation;
use mpi::topology::Communicator;
use mpi::traits::*;
use ndarray::Array1;
use num_complex::Complex64;
use serde::{Serialize, de::DeserializeOwned};

// Crate-root imports.
use crate::NOCIScalar;

pub struct Sharedffi {
    // Communicator for ranks on the same node.
    pub shared_comm: mpi::ffi::MPI_Comm,
    // MPI window is remotely accessible region of memory.
    pub win: mpi::ffi::MPI_Win,
    // Pointer to start of shared memory (across node).
    pub base: *mut u8,
    // Total size of the shared segment.
    pub nbytes: usize,
    // Rank of current process within the same node.
    pub shared_rank: i32,
    // Number of ranks on this node.
    pub shared_size: i32,
}

impl Sharedffi {
    /// Allocate remote memory access region.
    /// # Arguments:
    /// - `world`: MPI Communicator object.
    /// - `nbytes`: Size of allocation.
    /// # Returns
    /// - `Sharedffi`: Shared-memory allocation metadata and pointer to the shared segment.
    pub fn allocate(
        world: &impl Communicator,
        nbytes: usize,
    ) -> Self {
        // Calling MPI API in C so needs to be unsafe.
        unsafe {
            // Create new MPI communicator and make it null.
            let mut shared_comm: mpi::ffi::MPI_Comm = mpi::ffi::RSMPI_COMM_NULL;
            // Request rank grouping by shared memory domains, that is, nodes. More comments about
            // arguments of call would prbably help.
            mpi::ffi::MPI_Comm_split_type(
                world.as_raw(),
                mpi::ffi::MPI_COMM_TYPE_SHARED as i32,
                0,
                mpi::ffi::RSMPI_INFO_NULL,
                &mut shared_comm,
            );

            // Fill in number of shared memory ranks and individual indices.
            let mut shared_rank: i32 = 0;
            let mut shared_size: i32 = 0;
            mpi::ffi::MPI_Comm_rank(shared_comm, &mut shared_rank);
            mpi::ffi::MPI_Comm_size(shared_comm, &mut shared_size);

            // Only rank 0 should allocate the required memory. All others request 0 bytes.
            let bytes: mpi::ffi::MPI_Aint = if shared_rank == 0 { nbytes as _ } else { 0 };
            // Unit is 1 (bytes).
            let unit: i32 = 1;

            // Initialise null pointer which will later be filled with pointer to start of shared
            // memory.
            let mut base: *mut c_void = ptr::null_mut();
            // Allocate the shared memory.
            let mut win: mpi::ffi::MPI_Win = mpi::ffi::RSMPI_WIN_NULL;
            mpi::ffi::MPI_Win_allocate_shared(
                bytes,
                unit,
                mpi::ffi::RSMPI_INFO_NULL,
                shared_comm,
                (&mut base as *mut *mut c_void).cast::<c_void>(),
                &mut win,
            );

            let mut qsize: mpi::ffi::MPI_Aint = 0;
            let mut qdisp: i32 = 0;
            let mut qbase: *mut c_void = ptr::null_mut();
            // All ranks get a pointer to the segment of rank 0 where the data is stored in memory.
            // qbase is the pointer, qsize is the segment size, and qdisp is displacement unit (1
            // in this case).
            mpi::ffi::MPI_Win_shared_query(
                win,
                0,
                &mut qsize,
                &mut qdisp,
                (&mut qbase as *mut *mut c_void).cast::<c_void>(),
            );

            Self {
                shared_comm,
                win,
                base: qbase as *mut u8,
                nbytes: qsize as usize,
                shared_rank,
                shared_size,
            }
        }
    }

    /// Synchronise ranks on the same node.
    /// # Arguments:
    /// - `self`: Shared remote memory access data.
    /// # Returns
    /// - `()`: Blocks until all ranks in the shared-memory communicator reach the barrier.
    pub fn barrier(&self) {
        unsafe {
            mpi::ffi::MPI_Barrier(self.shared_comm);
        }
    }
}

impl Drop for Sharedffi {
    /// Free the shared memory segment when Sharedffi goes out of scope.
    /// # Arguments:
    /// - `self`: Shared remote memory access data.
    /// # Returns
    /// - `()`: Frees the MPI window and shared-memory communicator.
    fn drop(&mut self) {
        unsafe {
            let mut w = self.win;
            let _ = mpi::ffi::MPI_Win_free(&mut w);

            let mut c = self.shared_comm;
            let _ = mpi::ffi::MPI_Comm_free(&mut c);
        }
    }
}

/// Broadcast a serialisable value of arbitrary (provided it is serialisable) type T from rank 0 to
/// all MPI ranks.
/// # Arguments:
/// - `world`: `MPI communicator object (MPI_COMM_WORLD).`
/// - `value`: If rank 0 this is the value to broadcast. Any other rank recieves value from 0.
/// # Returns
/// - `()`: Updates `value` in place on non-root ranks.
/// # Type Parameters:
/// - `T`: Type of value being broadcast.
pub fn broadcast<T>(
    world: &impl Communicator,
    value: &mut T,
) where
    // Function can broadcast any type provided that it can be converted to bytes and consequently
    // reconstructed from bytes.
    T: Serialize + DeserializeOwned,
{
    let irank = world.rank();
    let root = world.process_at_rank(0);

    // On rank 0 convert the given value into binary, on all other ranks create an empty buffer
    // to recieve the value.
    let mut bytes: Vec<u8> = if irank == 0 {
        bincode::serialize(value).unwrap()
    } else {
        Vec::new()
    };

    // Broadcast the number of bytes that will be sent from rank 0.
    let mut len: u64 = bytes.len() as u64;
    root.broadcast_into(&mut len);

    // All ranks except 0 allocate the recieve buffer to bt ethe correct size.
    if irank != 0 {
        bytes.resize(len as usize, 0u8);
    }

    // Send value from rank 0 to all other ranks in chunks to avoid overflow.
    const CHUNK: usize = 256 * 1024 * 1024;
    let mut off = 0usize;
    while off < bytes.len() {
        let end = (off + CHUNK).min(bytes.len());
        root.broadcast_into(&mut bytes[off..end]);
        off = end;
    }

    // On all ranks except 0 deserialise the value and put it back into T.
    if irank != 0 {
        *value = bincode::deserialize(&bytes).unwrap();
    }
}

/// Replace a vector on every MPI rank with rank 0's copy.
/// # Arguments:
/// - `world`: MPI communicator.
/// - `values`: Vector to send from rank 0 and overwrite on every other rank.
/// # Returns:
/// - `()`: Updates `values` in place on non-root ranks.
pub fn broadcast_array1<T>(
    world: &impl Communicator,
    values: &mut Array1<T>,
) where
    T: NOCIScalar + Into<Complex64>,
{
    if world.size() == 1 {
        return;
    }

    // Transfer both real and imaginary lanes because `T` may be complex.
    let mut lanes = values
        .iter()
        .flat_map(|&x| {
            let z: Complex64 = x.into();
            [z.re, z.im]
        })
        .collect::<Vec<f64>>();

    // Every rank receives rank 0's lanes.
    world.process_at_rank(0).broadcast_into(&mut lanes[..]);

    // Rebuild `x = \Re x + i \Im x` from each pair of lanes.
    for (x, lane) in values.iter_mut().zip(lanes.chunks_exact(2)) {
        *x = T::from_real(lane[0]) + T::from_imag(lane[1]);
    }
}

/// Sum a full vector over all MPI ranks.
/// # Arguments:
/// - `world`: MPI communicator.
/// - `local`: Rank-local contribution to a full vector.
/// # Returns:
/// - `Array1<T>`: Globally summed vector replicated on every rank.
pub fn all_reduce_array1<T>(
    world: &impl Communicator,
    local: Array1<T>,
) -> Array1<T>
where
    T: NOCIScalar + Into<Complex64>,
{
    if world.size() == 1 {
        return local;
    }

    // Transfer both real and imaginary lanes because `T` may be complex;
    // every rank receives the same summed vector after reconstruction.
    let n = local.len();
    let mut send = Vec::with_capacity(2 * n);

    for &x in local.iter() {
        let z: Complex64 = x.into();
        send.push(z.re);
        send.push(z.im);
    }

    let mut recv = vec![0.0; 2 * n];
    world.all_reduce_into(&send[..], &mut recv[..], SystemOperation::sum());

    let out = (0..n)
        .map(|i| T::from_real(recv[2 * i]) + T::from_imag(recv[2 * i + 1]))
        .collect::<Vec<T>>();

    Array1::from_vec(out)
}

/// Require the same decision on all ranks, including ranks with no local pairs.
/// # Arguments:
/// - `world`: Ranks sharing the product.
/// - `local`: Whether this rank can use the proposed representation.
/// # Returns:
/// - `bool`: Whether every rank can use it.
pub(crate) fn unanimous(
    world: &impl Communicator,
    local: bool,
) -> bool {
    let mut all = 0;
    world.all_reduce_into(&i32::from(local), &mut all, SystemOperation::min());
    all != 0
}
