// gpu/mod.rs
//! NVIDIA GPU support for the `gpu` feature: the device context shared by every GPU counterpart of
//! a host routine. Each counterpart sits beside its host module, its kernels in a `.cu` file that
//! `build/build.rs` compiles to a fatbin at the same path under `OUT_DIR`, for example
//! `noci/factorise/onebody/device.{rs,cu}` beside `noci/factorise/onebody.rs`.

// Standard library imports.
use std::sync::{Arc, OnceLock};

// External crate imports.
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{CudaContext, CudaModule, CudaStream, DriverError};
use cudarc::nvrtc::Ptx;
use mpi::topology::Communicator;

/// Index of the GPU every `Device` of this process opens, set once by `select`.
static ORDINAL: OnceLock<usize> = OnceLock::new();

/// Assign this MPI rank one GPU of its node, the `r mod n_{\text{GPU}}`-th for node-local rank `r`,
/// so ranks sharing a node spread over its GPUs. A process that finds no GPU keeps the first.
/// # Arguments:
/// - `world`: MPI communicator.
/// # Returns:
/// - `()`: Records the GPU later opened by `Device::new`.
pub(crate) fn select(world: &impl Communicator) {
    let node = world.split_shared(world.rank());
    let ordinal = match CudaContext::device_count() {
        Ok(count) if count > 0 => node.rank() as usize % count as usize,
        _ => 0,
    };
    ORDINAL.get_or_init(|| ordinal);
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

impl Device {
    /// Open the GPU chosen for this rank by `select`, or the first without one, and take its
    /// default stream.
    /// # Arguments:
    /// - None.
    /// # Returns:
    /// - `Result<Device, DriverError>`: The device, or the driver error that prevented opening it.
    pub(crate) fn new() -> Result<Self, DriverError> {
        let context = CudaContext::new(ORDINAL.get().copied().unwrap_or(0))?;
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
    pub(crate) fn load(
        &self,
        fatbin: &[u8],
    ) -> Result<Arc<CudaModule>, DriverError> {
        self.context.load_module(Ptx::from_binary(fatbin.to_vec()))
    }
}
