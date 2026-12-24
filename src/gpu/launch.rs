// gpu/launch.rs
/// Threads in an NVIDIA warp. The reduction kernels exchange values within a full warp.
pub(crate) const WARP: u32 = 32;

/// Four warps per block. Even at 255 registers per thread the block fits within the
/// 65,536 registers available per block on the target GPUs.
pub(crate) const THREADS: u32 = 4 * WARP;
