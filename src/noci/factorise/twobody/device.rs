// noci/factorise/twobody/device.rs
//! Project the three same-parent actions with the same spin groups as the CPU.
//! The one-body kernels supply the overlap tables in forward orientation.

// External crate imports.
use cudarc::driver::{DriverError, PushKernelArg};

// Crate-root imports.
use crate::NOCIScalar;
use crate::elements::NOCIData;
use crate::gpu::{Blas, Device, Fatbins, download, fatbins, threads, upload};

// Parent/sibling imports.
use super::super::SpinFactorisation;
use super::super::onebody::OneBodyLayout;
use super::super::onebody::device::{
    DeviceOneBodyLayout, DeviceTransientOneBodyBlock, DeviceTransientRows, overlap_factor_kernels,
};

/// Packing and gathering kernels of `device.cu`.
const KERNELS: Fatbins = fatbins!("noci/factorise/twobody/device");

/// Project `[H_{PP} C_P, C_P, F_{PP} C_P]` as `A_{QP} W_P B_{QP}^T` on the GPU.
/// # Arguments:
/// - `data`: Wick intermediates for the original orbital frames.
/// - `spin`: Compact source and target spin layouts.
/// - `blocks`: Directed products for this rank's requested rows.
/// - `vectors`: Same-parent actions in global determinant order.
/// # Returns:
/// - `()`: Adds the cross-parent contributions to all three vectors.
/// # Errors:
/// - A device allocation, transfer or launch fails. The host vectors remain unchanged.
/// # Panics:
/// - Wick intermediates are absent on the GPU or cuBLAS fails.
pub(super) fn apply_two_body_factorised_device<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    spin: &SpinFactorisation,
    blocks: &[OneBodyLayout],
    vectors: &mut [Vec<T>; 3],
) -> Result<(), DriverError> {
    if blocks.is_empty() {
        return Ok(());
    }
    let wicks = data.device.expect("Wick intermediates");
    let device = Device::new()?;
    let stream = &device.stream;
    let module = device.load(KERNELS.select::<T, T>())?;
    let pack = module.load_function("pack_couplings_device")?;
    let unpack = module.load_function("unpack_couplings_device")?;
    let kernels = overlap_factor_kernels::<T>(&device)?;
    let blas = Blas::new(stream);

    // Each group uploads its strings and determinant indices once. The largest
    // group pair sets the workspace for three products sharing both spin tables.
    let mut entries = vec![None; spin.nparents()];
    let mut strings = vec![[None, None]; spin.nparents()];
    let mut pairs = Vec::with_capacity(blocks.len());
    let (mut nrect, mut ntemp, mut nfactors, mut lmax) = (0, 0, 0, 0);
    for host in blocks {
        let layout = DeviceOneBodyLayout::new(&device, host, spin, &mut entries)?;
        let block = DeviceTransientOneBodyBlock::new(
            &device,
            data,
            spin,
            host,
            layout.first,
            &mut strings,
            &mut lmax,
        )?;
        let [s1, s2, t1, t2] = layout.dimensions;
        nrect = nrect.max(s1 * s2).max(t1 * t2);
        ntemp = ntemp.max(t1 * s2);
        nfactors = nfactors.max(t1 * s1 + t2 * s2);
        pairs.push((layout, block));
    }
    let mut rows = DeviceTransientRows::<T>::new(&device, nfactors, lmax)?;
    let mut rect = stream.alloc_zeros(3 * nrect)?;
    let mut temp = stream.alloc_zeros(3 * ntemp)?;

    // Every source reads the original action even after its rows have received
    // contributions as targets of an earlier product.
    let h = upload(stream, &vectors[0])?;
    let c = upload(stream, &vectors[1])?;
    let f = upload(stream, &vectors[2])?;
    let mut yh = stream.clone_dtod(&h)?;
    let mut yc = stream.clone_dtod(&c)?;
    let mut yf = stream.clone_dtod(&f)?;
    for (layout, block) in &pairs {
        let [s1, s2, t1, t2] = layout.dimensions;
        let first = layout.first as u64;
        block.build_factors_device::<T, true>(&device, &kernels, layout.first, wicks, &mut rows)?;
        let (a, b) = rows.factors.split_at(t1 * s1);
        let (source, target) = (&layout.sources, &layout.targets);
        stream.memset_zeros(&mut rect.slice_mut(..3 * s1 * s2))?;
        unsafe {
            stream
                .launch_builder(&pack)
                .arg(source.as_ref())
                .arg(&(source.len() as u64))
                .arg(&first)
                .arg(&(s1 as u64))
                .arg(&(s2 as u64))
                .arg(&h)
                .arg(&c)
                .arg(&f)
                .arg(&mut rect)
                .launch(threads(source.len()))?;
        }

        // `U = A W` then `Y = U B^T`. Zero batch strides broadcast the two
        // overlap tables, already oriented with the target as the bra.
        let scalars = (T::from_real(1.), T::from_real(0.));
        blas.gemm(
            (false, false),
            (t1, s2, s1),
            (s1, s2, s2),
            (&a, &rect),
            scalars,
            (3, [0, s1 * s2, t1 * s2]),
            &mut temp,
        );
        blas.gemm(
            (false, true),
            (t1, t2, s2),
            (s2, s2, t2),
            (&temp, &b),
            scalars,
            (3, [t1 * s2, 0, t1 * t2]),
            &mut rect,
        );
        unsafe {
            stream
                .launch_builder(&unpack)
                .arg(target.as_ref())
                .arg(&(target.len() as u64))
                .arg(&first)
                .arg(&(t1 as u64))
                .arg(&(t2 as u64))
                .arg(&rect)
                .arg(&mut yh)
                .arg(&mut yc)
                .arg(&mut yf)
                .launch(threads(target.len()))?;
        }
    }
    *vectors = [
        download(stream, &yh)?,
        download(stream, &yc)?,
        download(stream, &yf)?,
    ];
    Ok(())
}
