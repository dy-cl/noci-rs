// elements/nonorthogonalwicks/storage.rs

// Standard library imports.
use std::fs::OpenOptions;
use std::ptr::NonNull;
#[cfg(feature = "gpu")]
use std::sync::Arc;

// External crate imports.
#[cfg(feature = "gpu")]
use cudarc::driver::CudaSlice;
use memmap2::{MmapMut, MmapOptions};
use serde::{Deserialize, Serialize};

// Crate-root imports.
use crate::NOCIScalar;
use crate::mpiutils::Sharedffi;

// Parent/sibling imports.
use super::cpu::view::WicksView;
#[cfg(feature = "gpu")]
use super::gpu::view::DeviceWicks;
use super::shared::FockCache;
use super::types::{PairBranches, PairMeta, PairOffset};

/// Current Wick disk-cache metadata and slab-layout version.
pub(crate) const WICKSDISKCACHEVERSION: u32 = 4;

/// Backing allocation used by the contiguous slab of precomputed nonorthogonal Wick intermediates.
#[allow(dead_code)]
pub(crate) enum WicksBacking<T: NOCIScalar> {
    /// Node-shared RMA allocation.
    Shared(WicksRma<T>),
    /// Writable file-backed memory map.
    MmapCow(MmapMut),
}

/// Owner of the backing allocation and its read-only address, offset and metadata view.
/// Keeping both objects together guarantees that the raw slab pointer in `WicksView` remains
/// valid for the lifetime of this storage object.
pub struct WicksShared<T: NOCIScalar> {
    /// Backing allocation for the contiguous Wick tensor slab.
    backing: WicksBacking<T>,
    /// View over the tensor slab and per-reference-pair metadata.
    pub(super) view: WicksView<T>,
    /// Root-independent factors retained for subsequent generalised Fock updates.
    pub(super) factors: FockCache<T>,
}

impl<T: NOCIScalar> WicksShared<T> {
    /// Borrow the read-only view over the stored Wick intermediates.
    /// # Arguments:
    /// - `self`: Wick storage and associated view.
    /// # Returns
    /// - `&WicksView<T>`: Shared view over the tensor slab.
    pub fn view(&self) -> &WicksView<T> {
        &self.view
    }

    /// Borrow the copy of the intermediates on the GPU, if one has been made.
    /// # Arguments:
    /// - `self`: Wick storage and associated view.
    /// # Returns
    /// - `Option<&DeviceWicks<T>>`: The device copy.
    #[cfg(feature = "gpu")]
    pub(crate) fn device(&self) -> Option<&DeviceWicks<T>> {
        self.view.device.as_deref()
    }

    /// Attach a newly built device slab or upload a fully populated host slab.
    /// # Arguments:
    /// - `self`: Wick storage and associated view.
    /// - `resident`: Two-column tensors built at their final device offsets, if available.
    /// - `mirrored`: Whether the two-column tensors are also available on the host.
    /// # Returns
    /// - `()`: Attaches the GPU evaluator or restores the complete host representation.
    #[cfg(feature = "gpu")]
    pub(super) fn attach_device(
        &mut self,
        mut resident: Option<CudaSlice<T::Device>>,
        mirrored: bool,
    ) {
        match DeviceWicks::new(&self.view, &mut resident, mirrored) {
            Ok(device) => self.view.device = Some(Arc::new(device)),
            Err(e) => {
                // A failed attachment must leave every tensor available to CPU evaluators.
                if !mirrored && let Some(slab) = resident {
                    let nmo = self.view.meta[0].aa.nmo;
                    let ptr = self.base_mut_ptr();
                    // SAFETY: the single local rank owns the entire writable allocation.
                    let host = unsafe { std::slice::from_raw_parts_mut(ptr, self.view.slab_len) };
                    DeviceWicks::<T>::copy_tensors_device(&slab, &self.view.off, nmo, host);
                }
                println!("  GPU unavailable for the Wick intermediates ({e}). Using the host.");
            }
        }
    }

    /// Refresh only the Fock-dependent columns. If an old view is still alive it
    /// must keep its original records, so give the current view a separate copy.
    /// # Arguments:
    /// - `self`: Wick storage after the host update.
    /// # Returns
    /// - `()`: Updates the device or leaves a complete host fallback.
    #[cfg(feature = "gpu")]
    pub(super) fn update_device(&mut self) {
        if let Some(mut device) = self.view.device.take() {
            // Updating in place is safe only when no earlier view shares the records.
            if let Some(unique) = Arc::get_mut(&mut device) {
                match unique.update_wicks_fock(&self.view, true) {
                    Ok(()) => self.view.device = Some(device),
                    Err(e) => {
                        if device.has_unmirrored_tensors() {
                            device.restore_host(self.view.meta[0].aa.nmo, self.backing_mut());
                        }
                        println!("  GPU unavailable for the Wick update ({e}). Using the host.");
                    }
                }
                return;
            }

            // The replacement device copy must inherit the full set of tensors.
            if device.has_unmirrored_tensors() {
                device.restore_host(self.view.meta[0].aa.nmo, self.backing_mut());
            }
        }

        self.attach_device(None, true);
    }

    /// Mutably borrow the view metadata without changing the ownership of the backing allocation.
    /// # Arguments:
    /// - `self`: Wick storage and associated view.
    /// # Returns
    /// - `&mut WicksView<T>`: Mutable borrow of the slab view and metadata.
    pub fn view_mut(&mut self) -> &mut WicksView<T> {
        &mut self.view
    }

    /// Return the full tensor slab for initialisation before the view is published.
    /// # Arguments:
    /// - `self`: Writable Wick storage and associated view.
    /// # Returns
    /// - `&mut [T]`: Mutable slice over the full tensor slab.
    pub fn slab_mut(&mut self) -> &mut [T] {
        #[cfg(feature = "gpu")]
        if let Some(device) = self.view.device.take()
            && device.has_unmirrored_tensors()
        {
            device.restore_host(self.view.meta[0].aa.nmo, self.backing_mut());
        }
        self.backing_mut()
    }

    /// Borrow the backing slab during initialisation or single-rank tensor recovery.
    /// # Arguments:
    /// - `self`: Writable Wick storage.
    /// # Returns
    /// - `&mut [T]`: Slab addressed by the existing column offsets.
    fn backing_mut(&mut self) -> &mut [T] {
        let ptr = self.base_mut_ptr();
        let len = self.view.slab_len;
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }

    /// Return a mutable pointer to the first entry of the contiguous tensor slab.
    /// # Arguments:
    /// - `self`: Writable Wick storage and associated view.
    /// # Returns
    /// - `*mut T`: Mutable pointer to the first slab entry.
    fn base_mut_ptr(&mut self) -> *mut T {
        match &mut self.backing {
            WicksBacking::Shared(rma) => rma.base_ptr as *mut T,
            WicksBacking::MmapCow(map) => map.as_mut_ptr() as *mut T,
        }
    }

    /// Flush a writable file-backed tensor slab to disk. Shared-memory slabs require no explicit
    /// flush through this interface.
    /// # Arguments:
    /// - `self`: Wick storage and associated view.
    /// # Returns
    /// - `std::io::Result<()>`: Success when no flush is required or the writable map is flushed.
    /// # Errors
    /// - Returns an I/O error if flushing a writable map fails.
    pub(crate) fn flush_mmap(&mut self) -> std::io::Result<()> {
        match &mut self.backing {
            WicksBacking::MmapCow(map) => map.flush(),
            _ => Ok(()),
        }
    }

    /// Construct storage backed by a node-shared RMA allocation.
    /// # Arguments:
    /// - `rma`: Shared-memory backing allocation.
    /// - `view`: View over the contiguous Wick tensor slab.
    /// # Returns
    /// - `WicksShared<T>`: Shared-memory-backed Wick storage.
    pub(crate) fn from_shared(
        rma: WicksRma<T>,
        view: WicksView<T>,
    ) -> Self {
        Self {
            backing: WicksBacking::Shared(rma),
            view,
            factors: FockCache::default(),
        }
    }

    /// Construct storage backed by a writable file mapping.
    /// # Arguments:
    /// - `mmap`: Writable memory map containing the Wick tensor slab.
    /// - `view`: View over the mapped tensor slab.
    /// # Returns
    /// - `WicksShared<T>`: Writable file-backed Wick storage.
    pub(crate) fn from_mmap_cow(
        mmap: MmapMut,
        view: WicksView<T>,
    ) -> Self {
        Self {
            backing: WicksBacking::MmapCow(mmap),
            view,
            factors: FockCache::default(),
        }
    }
}

/// Shared-memory backing for the contiguous Wick tensor slab.
pub(crate) struct WicksRma<T: NOCIScalar> {
    /// Allocation handle retained to keep the node-shared memory region alive.
    pub(crate) _shared: Sharedffi,
    /// Raw byte pointer to the first entry of the shared tensor slab.
    pub(crate) base_ptr: *mut u8,
    /// Total size of the shared allocation in bytes.
    pub(crate) _nbytes: usize,
    /// Marker for the scalar type represented by the raw allocation.
    pub(crate) _marker: std::marker::PhantomData<T>,
}

/// Serialised metadata required to reconstruct a file-backed `WicksView` over a raw tensor slab.
#[derive(Serialize, Deserialize)]
#[serde(bound = "T: NOCIScalar")]
pub(crate) struct WicksDiskMeta<T: NOCIScalar> {
    /// On-disk metadata format version.
    pub(crate) version: u32,
    /// Number of reference determinants.
    pub(crate) nref: usize,
    /// Total slab length in units of `T`.
    pub(crate) slab_len: usize,
    /// Per-reference-pair offset tables into the contiguous tensor slab.
    pub(crate) off: Vec<PairOffset>,
    /// Per-reference-pair scalar metadata stored outside the tensor slab.
    pub(crate) meta: Vec<PairMeta<T>>,
    /// Location of the near-zero branch combinations of every ordered reference pair.
    pub(crate) branches: Vec<PairBranches>,
}

/// Create a writable file-backed memory map for the contiguous Wick tensor slab. The associated
/// scalar metadata is initialised in memory and can be serialised separately once construction is complete.
/// # Arguments:
/// - `slab_path`: Path to the raw file storing the contiguous tensor slab.
/// - `nref`: Number of reference determinants.
/// - `off`: Offset tables of every ordinary pair followed by those of the branch combinations.
/// - `branches`: Location of the near-zero branch combinations of every ordinary pair.
/// - `slab_len`: Total slab length in units of `T`.
/// # Returns
/// - `std::io::Result<WicksShared<T>>`: Writable file-backed Wick storage and slab view.
/// # Errors
/// - Returns an I/O error if the slab file cannot be created, resized, or mapped.
pub(crate) fn create_wicks_mmap<T: NOCIScalar>(
    slab_path: &std::path::Path,
    nref: usize,
    off: Vec<PairOffset>,
    branches: Vec<PairBranches>,
    slab_len: usize,
) -> std::io::Result<WicksShared<T>> {
    let nbytes = slab_len * std::mem::size_of::<T>();
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(slab_path)?;
    file.set_len(nbytes as u64)?;

    let mut mmap = unsafe { MmapOptions::new().len(nbytes).map_mut(&file)? };
    let ptr = mmap.as_mut_ptr() as *mut T;

    let meta = vec![PairMeta::<T>::default(); off.len()];
    let view = WicksView {
        fock: Default::default(),
        #[cfg(feature = "gpu")]
        device: None,
        slab: NonNull::new(ptr).unwrap(),
        slab_len,
        nref,
        off,
        meta,
        branches,
    };

    Ok(WicksShared::from_mmap_cow(mmap, view))
}

/// Load a writable file-backed tensor slab together with its serialised offsets and scalar metadata.
/// # Arguments:
/// - `slab_path`: Path to the raw file storing the contiguous tensor slab.
/// - `meta_path`: Path to the serialised `WicksDiskMeta` object.
/// # Returns
/// - `std::io::Result<WicksShared<T>>`: Writable file-backed Wick storage and slab view.
/// # Errors
/// - Returns an I/O error if metadata or slab data cannot be read or mapped, or if the cache version is incompatible.
/// # Panics
/// - Panics if the metadata file cannot be deserialised.
pub(crate) fn load_wicks_mmap<T: NOCIScalar>(
    slab_path: &std::path::Path,
    meta_path: &std::path::Path,
) -> std::io::Result<WicksShared<T>> {
    let disk_meta: WicksDiskMeta<T> = bincode::deserialize(&std::fs::read(meta_path)?).unwrap();
    if disk_meta.version != WICKSDISKCACHEVERSION {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "Wick disk-cache version {} is incompatible with expected version {}",
                disk_meta.version, WICKSDISKCACHEVERSION
            ),
        ));
    }

    // The slab is mapped writable, since each SNOCI step updates its Fock-dependent intermediates
    // in place.
    let file = OpenOptions::new().read(true).write(true).open(slab_path)?;
    let mut mmap = unsafe { MmapOptions::new().map_mut(&file)? };
    let ptr = mmap.as_mut_ptr() as *mut T;

    let view = WicksView {
        fock: Default::default(),
        #[cfg(feature = "gpu")]
        device: None,
        slab: NonNull::new(ptr).unwrap(),
        slab_len: disk_meta.slab_len,
        nref: disk_meta.nref,
        off: disk_meta.off,
        meta: disk_meta.meta,
        branches: disk_meta.branches,
    };

    Ok(WicksShared::from_mmap_cow(mmap, view))
}
