// gpu/slab.rs
//! Bounded transfers into a single device allocation.

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use cudarc::driver::sys::CUresult;
use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, DriverError};

/// Maximum host staging space for one transfer of a large device array.
pub(crate) const STAGING: usize = 8 * 1024 * 1024;

/// Host staging buffer for a bounded sequence of transfers.
pub(crate) struct DeviceSlab<'a, S: DeviceRepr> {
    /// Stream shared with the consuming kernels.
    stream: &'a Arc<CudaStream>,
    /// Contiguous device storage, including a sentinel for an empty slab.
    buffer: CudaSlice<S>,
    /// Expected number of entries, excluding any sentinel.
    len: usize,
    /// Number of entries already copied to the device.
    next: usize,
    /// Host entries awaiting the next transfer.
    staging: Vec<S>,
}

impl<'a, S: DeviceRepr> DeviceSlab<'a, S> {
    /// Allocate once, staging at most `STAGING` bytes of host storage.
    /// # Arguments:
    /// - `stream`: Stream for all transfers into this slab.
    /// - `n`: Total number of entries.
    /// # Returns:
    /// - `Self`: An empty staging buffer and its device allocation.
    /// # Errors:
    /// Returns the driver error if the allocation fails.
    pub(crate) fn new(
        stream: &'a Arc<CudaStream>,
        n: usize,
    ) -> Result<Self, DriverError> {
        // SAFETY: Only entries copied by `flush` are read. Empty slabs have no readers.
        let buffer = unsafe { stream.alloc(n.max(1)) }?;
        Ok(Self {
            stream,
            buffer,
            len: n,
            next: 0,
            staging: Vec::with_capacity(n.clamp(1, STAGING / size_of::<S>())),
        })
    }

    /// Copy the current contiguous band to its final device offset.
    /// # Arguments:
    /// - `self`: Slab holding the pending entries.
    /// # Returns:
    /// - `()`: The staging buffer is ready for reuse.
    /// # Errors:
    /// Returns a driver error if the band exceeds the allocation or the copy fails.
    fn flush(&mut self) -> Result<(), DriverError> {
        if !self.staging.is_empty() {
            let end = self.next + self.staging.len();
            if end > self.len {
                return Err(DriverError(CUresult::CUDA_ERROR_INVALID_VALUE));
            }

            self.stream
                .memcpy_htod(&self.staging, &mut self.buffer.slice_mut(self.next..end))?;
            self.next = end;
            self.staging.clear();
        }
        Ok(())
    }

    /// Append host records, returning their first index in the device slab.
    /// # Arguments:
    /// - `self`: Destination slab.
    /// - `items`: Entries in device order.
    /// # Returns:
    /// - `u64`: Offset of the first appended entry.
    /// # Errors:
    /// Propagates any error when flushing a full staging buffer.
    pub(crate) fn push(
        &mut self,
        items: impl IntoIterator<Item = S>,
    ) -> Result<u64, DriverError> {
        let start = (self.next + self.staging.len()) as u64;
        for value in items {
            if self.staging.len() == self.staging.capacity() {
                self.flush()?;
            }
            self.staging.push(value);
        }
        Ok(start)
    }

    /// Complete the last transfer before making the buffer available.
    /// # Arguments:
    /// - `self`: Slab containing all entries.
    /// # Returns:
    /// - `CudaSlice<S>`: Completed device allocation.
    /// # Errors:
    /// Returns a driver error if the last transfer fails or the slab is incomplete.
    pub(crate) fn finish(mut self) -> Result<CudaSlice<S>, DriverError> {
        self.flush()?;
        if self.next != self.len {
            return Err(DriverError(CUresult::CUDA_ERROR_INVALID_VALUE));
        }
        Ok(self.buffer)
    }
}
