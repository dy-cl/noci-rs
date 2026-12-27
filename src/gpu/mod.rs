// gpu/mod.rs
//! NVIDIA GPU support for the `gpu` feature: the device context shared by every GPU counterpart of
//! a host routine, and the scalars they share. Each family keeps its CUDA modules in `gpu/`, with
//! kernels in `.cu` files that `build/build.rs` compiles to fatbins at the same path under
//! `OUT_DIR`, for example `noci/factorise/gpu/onebody.{rs,cu}` beside
//! `noci/factorise/cpu/onebody.rs`.
//!
//! Device code is generic over the host's two scalars, the chemistry scalar `T` of the integrals,
//! intermediates and couplings and the Krylov scalar `R` of the vectors the operators act on, each
//! `f64` or `Complex64`, each laid out on a GPU as `NOCIScalar::Device`. A kernel source is written
//! once against the aliases `T` and `R` of `scalar.cuh` and compiled once per pairing the host
//! uses, `dd`, `dz` and `zz` in the letters of BLAS precisions; `Fatbins` holds the three and
//! `Fatbins::select` picks the one of a pairing.

mod blas;
mod launch;
mod slab;

// Restricted type re-exports.
pub(crate) use blas::Blas;
pub(crate) use launch::{THREADS, WARP};
pub(crate) use slab::{DeviceSlab, STAGING};

/// The `Fatbins` of the `.cu` file at a path below `src`, given without its extension.
macro_rules! fatbins {
    ($path:literal) => {
        $crate::gpu::Fatbins {
            dd: include_bytes!(concat!(env!("OUT_DIR"), "/", $path, ".dd.fatbin")),
            dz: include_bytes!(concat!(env!("OUT_DIR"), "/", $path, ".dz.fatbin")),
            zz: include_bytes!(concat!(env!("OUT_DIR"), "/", $path, ".zz.fatbin")),
        }
    };
}
pub(crate) use fatbins;

// Standard library imports.
use std::any::TypeId;
use std::sync::{Arc, OnceLock};

// External crate imports.
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaModule, CudaSlice, CudaStream, CudaView, DeviceRepr, DeviceSlice, DriverError,
    LaunchConfig, ValidAsZeroBits,
};
use cudarc::nvrtc::Ptx;
use mpi::collective::CommunicatorCollectives;
use mpi::topology::Communicator;
use ndarray::Array2;

// Crate-root imports.
use crate::NOCIScalar;

/// Maximum blocks launched per streaming multiprocessor in a persistent grid. The hardware
/// schedules as many at once as register and shared-memory requirements permit.
pub(crate) const BLOCKS: usize = 4;

/// Maximum bytes of temporary host storage per chunk of a large scalar transfer.
pub(crate) const TRANSFERBYTES: usize = 16 * 1024 * 1024;

/// Index of the GPU every `Device` of this process opens, set once by `select`.
static ORDINAL: OnceLock<usize> = OnceLock::new();

/// A complex number laid out as `cuda::std::complex<double>`, the `complex` of `scalar.cuh`: real
/// then imaginary part, aligned to sixteen bytes. It is the GPU layout `NOCIScalar::Device` of
/// `Complex64`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub struct DeviceComplex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

/// The fatbins `build/build.rs` compiles from one `.cu` file, one per pairing of chemistry scalar
/// `T` and Krylov scalar `R`.
pub(crate) struct Fatbins {
    /// Real chemistry and real Krylov vectors.
    pub(crate) dd: &'static [u8],
    /// Real chemistry and complex Krylov vectors, as imaginary shifts need.
    pub(crate) dz: &'static [u8],
    /// Complex chemistry and complex Krylov vectors.
    pub(crate) zz: &'static [u8],
}

/// One GPU with the stream on which its work is issued.
pub(crate) struct Device {
    /// Context of the GPU.
    context: Arc<CudaContext>,
    /// Stream on which every transfer and kernel of this device is issued, in order.
    pub(crate) stream: Arc<CudaStream>,
    /// Number of streaming multiprocessors.
    pub(crate) sms: usize,
}

// Plain data with a C layout, so the driver may copy it byte for byte, and zero bits are zero.
unsafe impl DeviceRepr for DeviceComplex {}
unsafe impl ValidAsZeroBits for DeviceComplex {}

impl Fatbins {
    /// The fatbin of one pairing of scalars. A complex chemistry scalar always comes with a complex
    /// Krylov scalar, as on the host.
    /// # Arguments:
    /// - `self`: Fatbins of one `.cu` file.
    /// # Returns:
    /// - `&'static [u8]`: The fatbin compiled for `T` and `R`.
    pub(crate) fn select<T: NOCIScalar, R: NOCIScalar>(&self) -> &'static [u8] {
        match (T::LANES, R::LANES) {
            (1, 1) => self.dd,
            (1, _) => self.dz,
            _ => self.zz,
        }
    }
}

impl Device {
    /// Open the GPU chosen for this rank by `select`, or the first without one, and take its
    /// default stream, on which all work is ordered without event tracking.
    /// # Arguments:
    /// - None.
    /// # Returns:
    /// - `Result<Device, DriverError>`: The device, or the driver error that prevented opening it.
    /// # Errors
    /// - If the driver cannot open the GPU or read its multiprocessor count.
    pub(crate) fn new() -> Result<Self, DriverError> {
        // The GPU `select` chose for this rank, or the first.
        let context = CudaContext::new(ORDINAL.get().copied().unwrap_or(0))?;

        // SAFETY: every transfer and launch runs in order on the default stream, so no buffer is
        // shared between streams and the events cudarc records on each buffer to order such
        // sharing are never needed; without them each allocation costs no event creation.
        unsafe { context.disable_event_tracking() };

        // Default stream and streaming multiprocessor count, which sizes persistent grids.
        let stream = context.default_stream();
        let sms =
            context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;

        Ok(Self {
            context,
            stream,
            sms: sms as usize,
        })
    }

    /// Load the kernels of one fatbin, from its native code for this GPU or, on a newer GPU, from
    /// its PTX.
    /// # Arguments:
    /// - `self`: Device.
    /// - `fatbin`: Fatbin compiled by `build/build.rs`.
    /// # Returns:
    /// - `Result<Arc<CudaModule>, DriverError>`: Module holding the fatbin's kernels.
    /// # Errors
    /// - If the driver cannot load the fatbin.
    pub(crate) fn load(
        &self,
        fatbin: &[u8],
    ) -> Result<Arc<CudaModule>, DriverError> {
        self.context.load_module(Ptx::from_binary(fatbin.to_vec()))
    }
}

/// Assign this MPI rank one GPU of its node, the `r mod n_{\text{GPU}}`-th for node-local rank `r`,
/// so ranks sharing a node spread over its GPUs. A process that finds no GPU keeps the first.
/// # Arguments:
/// - `world`: MPI communicator.
/// # Returns:
/// - `()`: Records the GPU later opened by `Device::new`.
pub(crate) fn select(world: &impl Communicator) {
    // `r` is the rank within the communicator of the ranks sharing this node's memory.
    let node = world.split_shared(world.rank());

    // `r mod n_{\text{GPU}}`, or the first GPU when none is visible.
    let ordinal = match CudaContext::device_count() {
        Ok(count) if count > 0 => node.rank() as usize % count as usize,
        _ => 0,
    };

    ORDINAL.get_or_init(|| ordinal);
}

/// Launch configuration with one thread per work item in blocks of `THREADS`.
/// # Arguments:
/// - `items`: Number of threads needed.
/// # Returns:
/// - `LaunchConfig`: Grid covering `items`, at least one thread.
pub(crate) fn threads(items: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (items.max(1).div_ceil(THREADS as usize) as u32, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Share free device memory only among ranks using this GPU. Ordinals can be remapped
/// independently by the scheduler, so compare UUIDs within the shared-memory domain.
/// # Arguments:
/// - `node`: Ranks on this node, including those without a CUDA context.
/// # Returns:
/// - Free bytes per rank and the multiprocessor count of the selected GPU.
pub(crate) fn available_memory_device(node: &impl Communicator) -> Option<(u128, usize)> {
    let info = Device::new().ok().and_then(|device| {
        let context = device.stream.context();
        let uuid = context.uuid().ok()?.bytes.map(|b| b as u8);
        Some((uuid, context.mem_get_info().ok()?.0, device.sms))
    });
    let (id, _, _) = info.unwrap_or_default();
    let mut ids = vec![0u8; id.len() * node.size() as usize];
    node.all_gather_into(&id[..], &mut ids[..]);
    let sharers = ids.chunks_exact(id.len()).filter(|&gpu| gpu == id).count();
    let (_, bytes, sms) = info?;
    Some(((bytes / sharers) as u128, sms))
}

/// Copy host scalars to a GPU in its layout.
/// # Arguments:
/// - `stream`: Stream of the GPU.
/// - `values`: Host scalars.
/// # Returns:
/// - `Result<CudaSlice<S::Device>, DriverError>`: The scalars on the GPU.
/// # Errors
/// - If the copy fails.
pub(crate) fn upload<S: NOCIScalar>(
    stream: &Arc<CudaStream>,
    values: &[S],
) -> Result<CudaSlice<S::Device>, DriverError> {
    let values = values.iter().map(|&v| v.to_device()).collect::<Vec<_>>();

    stream.clone_htod(&values)
}

/// Copy a matrix to the GPU in the row-major order used by `Blas::product` and `Blas::gemm`.
/// # Arguments:
/// - `stream`: Stream of the GPU.
/// - `a`: Host matrix in any storage order.
/// # Returns
/// - `Result<CudaSlice<S::Device>, DriverError>`: The matrix on the GPU.
/// # Errors
/// - If the copy fails.
pub(crate) fn upload_matrix<S: NOCIScalar>(
    stream: &Arc<CudaStream>,
    a: &Array2<S>,
) -> Result<CudaSlice<S::Device>, DriverError> {
    let a = a.as_standard_layout();
    upload(stream, a.as_slice().expect("standard matrix layout"))
}

/// Copy scalars back from a GPU.
/// # Arguments:
/// - `stream`: Stream of the GPU.
/// - `values`: Scalars on the GPU.
/// # Returns:
/// - `Result<Vec<S>, DriverError>`: The scalars on the host.
/// # Errors
/// - If the copy fails.
pub(crate) fn download<S: NOCIScalar>(
    stream: &Arc<CudaStream>,
    values: &CudaSlice<S::Device>,
) -> Result<Vec<S>, DriverError> {
    let values = stream.clone_dtoh(values)?;

    Ok(values.into_iter().map(S::from_device).collect())
}

/// Copy part of a device allocation into an existing host slice in bounded chunks.
/// # Arguments:
/// - `slab`: Source allocation on the GPU.
/// - `offset`: First source scalar, measured from the start of the allocation.
/// - `target`: Host destination in the same scalar order.
/// # Returns
/// - `Result<(), DriverError>`: Fills `target` on the allocation's stream.
/// # Panics
/// - If the requested range extends beyond the allocation.
/// # Errors
/// - If a device-to-host copy fails.
pub(crate) fn download_into<S: NOCIScalar>(
    slab: &CudaSlice<S::Device>,
    mut offset: usize,
    target: &mut [S],
) -> Result<(), DriverError> {
    // Convert each chunk before the next transfer to bound the staging space.
    for chunk in target.chunks_mut(TRANSFERBYTES / size_of::<S::Device>()) {
        let src = slab.slice(offset..offset + chunk.len());
        let values = slab.stream().clone_dtoh(&src)?;

        for (out, value) in chunk.iter_mut().zip(values) {
            *out = S::from_device(value);
        }

        offset += chunk.len();
    }

    Ok(())
}

/// Read a GPU vector into a host buffer of real values or interleaved real and imaginary parts.
/// # Arguments:
/// - `v`: Device vector or column of a matrix.
/// - `values`: Host buffer with `S::LANES` doubles per entry of `v`.
/// # Returns:
/// - `()`: Overwrites `values` in device order.
/// # Panics
/// - If the lengths or layouts disagree or the transfer fails.
pub(crate) fn read_lanes<S: NOCIScalar>(
    v: CudaView<'_, S::Device>,
    values: &mut [f64],
) {
    // SAFETY: the checked layout holds one or two aligned doubles per scalar without padding.
    let view = device_lanes::<S>(v.len())
        .filter(|&len| len == values.len())
        .and_then(|len| unsafe { v.transmute::<f64>(len) })
        .expect("invalid GPU layout");

    view.stream()
        .memcpy_dtoh(&view, values)
        .expect("failed to download GPU vector");
}

/// Write a host buffer of real values or interleaved real and imaginary parts to a GPU vector.
/// # Arguments:
/// - `v`: Device vector to overwrite.
/// - `values`: Host buffer with `S::LANES` doubles per entry of `v`.
/// # Returns:
/// - `()`: Overwrites `v` in device order.
/// # Panics
/// - If the lengths or layouts disagree or the transfer fails.
pub(crate) fn write_lanes<S: NOCIScalar>(
    v: &mut CudaSlice<S::Device>,
    values: &[f64],
) {
    // SAFETY: each scalar of the checked layout is overwritten in full, including both
    // components of every complex value.
    let stream = v.stream().clone();
    let mut view = device_lanes::<S>(v.len())
        .filter(|&len| len == values.len())
        .and_then(|len| unsafe { v.transmute_mut::<f64>(len) })
        .expect("invalid GPU layout");

    stream
        .memcpy_htod(values, &mut view)
        .expect("failed to upload GPU vector");
}

/// Count the real lanes in a device vector before viewing its memory as doubles.
/// # Arguments:
/// - `n`: Number of device scalars.
/// # Returns:
/// - `Option<usize>`: Length in doubles, or `None` for an unsupported layout or overflow.
fn device_lanes<S: NOCIScalar>(n: usize) -> Option<usize> {
    let layout = TypeId::of::<S::Device>();
    match S::LANES {
        1 if layout == TypeId::of::<f64>() => Some(n),
        2 if layout == TypeId::of::<DeviceComplex>() => n.checked_mul(2),
        _ => None,
    }
}
