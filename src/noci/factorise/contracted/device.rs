// noci/factorise/contracted/device.rs
//! `DeviceContractedPair`, the GPU counterpart of `ContractedPair` in `contracted.rs`, with its
//! kernels in `device.cu`. Each type and method mirrors the host one of the same name:
//! `DeviceContractionPoint` for `ContractionPoint`, `DeviceStringAmplitudes` for
//! `StringAmplitudes`, and `apply` and `apply_pair` for the host methods. The host builds every
//! contraction point, as `ContractedPair::new` does, and the device copies its matrices once,
//! together with the rows that lower the doubles to singles.
//! The matrix products run in cuBLAS and the elementwise stages in the kernels. Two layouts differ
//! from the host's: the doubles of a vector are stored by hole pair, `c2[p, a, b]`, so each pair's
//! virtual tile is contiguous for batched products, and the columns of class 3 form one batch
//! rather than chunks for threads.
//!
//! The points and every intermediate keep the chemistry scalar `T` of the host pair. The pipeline
//! is linear in the source vector and combines `F c` and `S c` with `\lambda` only at the target
//! determinants, so `apply_pair` takes a vector of any Krylov scalar `R` the host pairs with `T`
//! plane by plane: a complex vector over real chemistry passes through as its real and imaginary
//! parts, each added back with its phase, one or `i`.

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DeviceRepr, DriverError, PushKernelArg};
use ndarray::{Array2, Array3, s};

// Crate-root imports.
use crate::NOCIScalar;
use crate::gpu::{Blas, Device, Fatbins, fatbins, threads, upload};

// Parent/sibling imports.
use super::super::{SpinFactorisation, StringSlot};
use super::{ContractedPair, ContractionPoint, OCCBLOCK};

/// Kernels of `device.cu`, compiled by `build/build.rs`.
const KERNELS: Fatbins = fatbins!("noci/factorise/contracted/device");

/// A string slot, laid out as the CUDA struct of the same name in `device.cu`; every field is eight
/// bytes wide.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceStringSlot {
    /// Excitation rank.
    rank: u64,
    /// Positions of the replaced orbitals among the occupied orbitals.
    holes: [u64; 2],
    /// Positions of the replacing orbitals among the virtual orbitals.
    particles: [u64; 2],
    /// Fermionic phase relative to the reference string.
    phase: f64,
}

// Plain data with a C layout, so the driver may copy it byte for byte.
unsafe impl DeviceRepr for DeviceStringSlot {}

/// The kernels of `device.cu` for one pairing of scalars, with the cuBLAS handle of their stream.
pub(crate) struct DeviceContractedKernels {
    /// cuBLAS handle bound to the stream of the one-body operator.
    blas: Blas,
    /// Kernel `gather_string_amplitudes`.
    gather: CudaFunction,
    /// Kernel `expand_occupied_doubles`.
    expand: CudaFunction,
    /// Kernel `pack_occupied_doubles`.
    pack: CudaFunction,
    /// Kernel `contraction_traced`.
    traced: CudaFunction,
    /// Kernel `contraction_fold`.
    fold: CudaFunction,
    /// Kernel `contraction_sigma`.
    sigma: CudaFunction,
    /// Kernel `contraction_raise`.
    raise: CudaFunction,
    /// Kernel `contraction_doubles`.
    doubles: CudaFunction,
    /// Kernel `contraction_lowered`.
    lowered: CudaFunction,
    /// Kernel `weighted_string_amplitudes`.
    weighted: CudaFunction,
    /// Kernel `scatter_reference_row`.
    reference: CudaFunction,
    /// Kernel `read_string_amplitudes`.
    read: CudaFunction,
    /// Kernel `read_single_rows`.
    singles: CudaFunction,
    /// Kernel `apply_contracted_targets`.
    targets: CudaFunction,
}

/// Device counterpart of `ContractionPoint` for one spin and interpolation point.
struct DeviceContractionPoint<T: NOCIScalar> {
    /// Lagrange weight of the point times `{}^{xw}S`.
    scale: T::Device,
    /// `G = ({}^{xw}S_{oo})^{-1}`, `o x o`.
    g: CudaSlice<T::Device>,
    /// `\alpha`, `o x v`.
    alpha: CudaSlice<T::Device>,
    /// `\beta`, `v x o`.
    beta: CudaSlice<T::Device>,
    /// `Q`, `v x v`.
    q: CudaSlice<T::Device>,
    /// `\bar f_{oo}`, `o x o`.
    f_oo: CudaSlice<T::Device>,
    /// `\bar f_{ov}`, `o x v`.
    f_ov: CudaSlice<T::Device>,
    /// `\bar f_{vo}`, `v x o`.
    f_vo: CudaSlice<T::Device>,
    /// `\bar f_{vv}`, `v x v`.
    f_vv: CudaSlice<T::Device>,
    /// `\bar e_0 = \mathrm{tr} \bar f_{oo}`.
    e0: T::Device,
    /// Rows `E_p x_b` with `x = \alpha` then `x = \bar f_{ov} Q`, `npair x v x 2o`.
    e: CudaSlice<T::Device>,
}

/// The device data of one spin of a contracted pair: its points, orbital counts and the target
/// doubles grouped by hole pair.
struct DeviceContractionSpin<T: NOCIScalar> {
    /// Extrapolation points.
    points: Vec<DeviceContractionPoint<T>>,
    /// Number of occupied orbitals.
    o: usize,
    /// Number of virtual orbitals.
    v: usize,
    /// Number of occupied pairs `o (o - 1) / 2`.
    npair: usize,
    /// Target doubles as `(string, a, b)` triples.
    doubles: CudaSlice<u64>,
    /// Hole pair of each target double.
    pairs: CudaSlice<u64>,
    /// Number of target doubles.
    ndouble: usize,
    /// Hole positions `(i, j)` of each pair.
    holes: CudaSlice<u64>,
    /// Number of target strings, the length of applied doubles.
    nstring: usize,
}

/// Device counterpart of `StringAmplitudes`: a batch of `nb` vectors over the strings of one parent
/// and spin.
pub(crate) struct DeviceStringAmplitudes<T: NOCIScalar> {
    /// Reference amplitudes, `nb`.
    c0: CudaSlice<T::Device>,
    /// Single amplitudes, `o x nb x v`.
    c1: CudaSlice<T::Device>,
    /// Double amplitudes of a single vector, `npair x v x v`.
    c2: Option<CudaSlice<T::Device>>,
    /// Applied doubles of a single vector at every target string.
    d2: Option<CudaSlice<T::Device>>,
    /// Number of vectors.
    nb: usize,
}

/// Source entries of one class: the vector position, batch vector and string of each.
struct DeviceSourceClass {
    /// Vector position of each entry.
    det: CudaSlice<u64>,
    /// Vector of each entry within its batch.
    batch: CudaSlice<u64>,
    /// String of each entry.
    id: CudaSlice<u64>,
    /// Number of entries.
    n: usize,
}

/// Device counterpart of `ContractedPair`: one parent pair applied in contraction form.
pub(crate) struct DeviceContractedPair<T: NOCIScalar> {
    /// Target parent `Q`, the bra.
    pub(crate) target_parent: usize,
    /// Source parent `P`, the ket.
    pub(crate) source_parent: usize,
    /// Alpha points and doubles.
    alpha: DeviceContractionSpin<T>,
    /// Beta points and doubles.
    beta: DeviceContractionSpin<T>,
    /// Alpha records seeded with `F^\alpha c_0` and `S^\alpha c_0` of the ket alpha reference in
    /// fields two and three of every target alpha string, the rest zero.
    alpha_records: CudaSlice<T::Device>,
    /// Beta records seeded with `F^\beta c_0` and `S^\beta c_0` of the ket beta reference in
    /// fields zero and one of every target beta string, the rest zero.
    beta_records: CudaSlice<T::Device>,
    /// Source alpha string slots.
    source_aslots: CudaSlice<DeviceStringSlot>,
    /// Source beta string slots.
    source_bslots: CudaSlice<DeviceStringSlot>,
    /// Target alpha string slots.
    target_aslots: CudaSlice<DeviceStringSlot>,
    /// Target beta string slots.
    target_bslots: CudaSlice<DeviceStringSlot>,
    /// Class 1, the beta-reference column, as alpha strings.
    column: DeviceSourceClass,
    /// Class 2, the alpha-reference row over excited beta strings, as beta strings.
    row: DeviceSourceClass,
    /// Class 3, the single-single block, as alpha strings with one batch vector per beta single.
    grouped: DeviceSourceClass,
    /// Beta single of each class-3 column.
    columns: CudaSlice<u64>,
    /// Number of class-3 columns.
    ncol: usize,
    /// Target determinants as `(det, a, b)` triples.
    targets: CudaSlice<u64>,
    /// Number of target determinants.
    ntarget: usize,
    /// Target alpha singles, the rows of the single-single products.
    aids: CudaSlice<u64>,
    /// Single row of each target alpha string, `u64::MAX` for strings that are not singles.
    arows: CudaSlice<u64>,
    /// Target beta singles, the columns of the single-single products.
    bids: CudaSlice<u64>,
    /// Single column of each target beta string, `u64::MAX` for strings that are not singles.
    brows: CudaSlice<u64>,
    /// Number of target alpha singles.
    nsa: usize,
    /// Number of target beta singles.
    nsb: usize,
}

impl DeviceContractedKernels {
    /// Load the kernels of chemistry scalar `T` and Krylov scalar `R`, and bind cuBLAS to the
    /// device's stream.
    /// # Arguments:
    /// - `device`: GPU of the one-body operator.
    /// # Returns:
    /// - `Result<DeviceContractedKernels, DriverError>`: The kernels.
    /// # Errors:
    /// - A required CUDA module or kernel cannot be loaded.
    pub(crate) fn new<T: NOCIScalar, R: NOCIScalar>(device: &Device) -> Result<Self, DriverError> {
        let module = device.load(KERNELS.select::<T, R>())?;

        Ok(Self {
            blas: Blas::new(&device.stream),
            gather: module.load_function("gather_string_amplitudes")?,
            expand: module.load_function("expand_occupied_doubles")?,
            pack: module.load_function("pack_occupied_doubles")?,
            traced: module.load_function("contraction_traced")?,
            fold: module.load_function("contraction_fold")?,
            sigma: module.load_function("contraction_sigma")?,
            raise: module.load_function("contraction_raise")?,
            doubles: module.load_function("contraction_doubles")?,
            lowered: module.load_function("contraction_lowered")?,
            weighted: module.load_function("weighted_string_amplitudes")?,
            reference: module.load_function("scatter_reference_row")?,
            read: module.load_function("read_string_amplitudes")?,
            singles: module.load_function("read_single_rows")?,
            targets: module.load_function("apply_contracted_targets")?,
        })
    }
}

impl<T: NOCIScalar> DeviceContractionPoint<T> {
    /// Copy one host contraction point and form its rows for lowering the excitation rank.
    /// # Arguments:
    /// - `stream`: Stream of the GPU.
    /// - `point`: Host point, with its one-body operator.
    /// # Returns:
    /// - `Result<DeviceContractionPoint<T>, DriverError>`: The point on the GPU.
    /// # Errors:
    /// - Allocation or transfer of the device data fails.
    fn new(
        stream: &Arc<CudaStream>,
        point: &ContractionPoint<T>,
    ) -> Result<Self, DriverError> {
        let zero = T::from_real(0.0);
        let (g, alpha, beta, q) = (&point.g, &point.alpha, &point.beta, &point.q);
        let f = point
            .bar_f
            .as_ref()
            .expect("one-body points carry their operator");

        // Occupied-virtual blocks `\bar f_{oo}`, `\bar f_{ov}`, `\bar f_{vo}` and `\bar f_{vv}` of the operator.
        let (o, v) = alpha.dim();
        let f_oo = f.slice(s![..o, ..o]).to_owned();
        let f_ov = f.slice(s![..o, o..]).to_owned();
        let f_vo = f.slice(s![o.., ..o]).to_owned();
        let f_vv = f.slice(s![o.., o..]).to_owned();

        // Reference energy `\bar e_0 = \mathrm{tr} \bar f_{oo}`.
        let e0 = f_oo.diag().sum();

        // Occupied pairs `k < l` in packed order `p = l(l-1)/2 + k`.
        let pairs = (0..o)
            .flat_map(|l| (0..l).map(move |k| (k, l)))
            .collect::<Vec<_>>();
        let npair = pairs.len();

        // For `p = (k,l)` the row `E_p x_b` holds `x_{lb}` at `k` and `-x_{kb}` at `l`.
        // Use `x = \alpha` in the first `o` columns and `x = \bar f_{ov} Q` in the next `o`.
        let bar_f_ov_q = f_ov.dot(q);
        let mut e = Array3::from_elem((npair, v, 2 * o), zero);

        for (p, &(k, l)) in pairs.iter().enumerate() {
            for b in 0..v {
                e[(p, b, k)] = alpha[(l, b)];
                e[(p, b, l)] = -alpha[(k, b)];
                e[(p, b, o + k)] = bar_f_ov_q[(l, b)];
                e[(p, b, o + l)] = -bar_f_ov_q[(k, b)];
            }
        }

        // Copy the matrices, operator blocks and lowering rows in row-major order.
        let copy = |a: &Array2<T>| {
            let a = a.as_standard_layout();
            upload(stream, a.as_slice().expect("standard layout"))
        };

        Ok(Self {
            scale: point.scale.to_device(),
            g: copy(g)?,
            alpha: copy(alpha)?,
            beta: copy(beta)?,
            q: copy(q)?,
            f_oo: copy(&f_oo)?,
            f_ov: copy(&f_ov)?,
            f_vo: copy(&f_vo)?,
            f_vv: copy(&f_vv)?,
            e0: e0.to_device(),
            e: upload(stream, e.as_slice().expect("standard layout"))?,
        })
    }

    /// Device counterpart of `StringAmplitudes::occupied_doubles`. Transform the two
    /// occupied indices of `C_{ij}^{ab}` successively for blocks of pairs `a < b`.
    /// # Arguments:
    /// - `self`: Point supplying `G`, `\bar f_{oo}` and `\bar e_0`.
    /// - `kernels`, `stream`: Device operations and execution stream.
    /// - `dims`: Occupied and virtual orbital counts.
    /// - `c2`: Ket doubles in packed occupied order `[p, a, b]`.
    /// - `c2_prime`: Transformed doubles `(C')_{ij}^{ab}` in the same order.
    /// - `m2`: Occupied contribution to `\bar\sigma_{ij}^{ab}`, absent for overlap products.
    /// # Returns:
    /// - `()`: Writes the transformed doubles and requested one-body contribution.
    /// # Errors
    /// - Returns the driver error if workspace allocation or a kernel launch fails.
    fn occupied_doubles_device(
        &self,
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        dims: (usize, usize),
        c2: &CudaSlice<T::Device>,
        c2_prime: &mut CudaSlice<T::Device>,
        mut m2: Option<&mut CudaSlice<T::Device>>,
    ) -> Result<(), DriverError> {
        let (o, v) = dims;
        let pairs = o * (o - 1) / 2;
        let virtuals = v * (v - 1) / 2;
        let block = (OCCBLOCK / (o * o)).max(1).min(virtuals);
        let scalars = (T::from_real(1.), T::from_real(0.));
        let single = (1, [0, 0, 0]);

        // Both arrays are overwritten in full over the active block before each read.
        let mut c = unsafe { stream.alloc::<T::Device>(o * block * o)? };
        let mut work = unsafe { stream.alloc::<T::Device>(o * block * o)? };
        for first in (0..virtuals).step_by(block) {
            let n = block.min(virtuals - first);
            let cols = n * o;
            let (ou, vu, start, size) = (o as u64, v as u64, first as u64, n as u64);
            let mut launch = stream.launch_builder(&kernels.expand);
            launch
                .arg(c2)
                .arg(&ou)
                .arg(&vu)
                .arg(&start)
                .arg(&size)
                .arg(&mut c);
            unsafe { launch.launch(threads(o * cols)) }?;

            // `(C')^{ab} = G^T C^{ab} G`. The layout `[i,u,j]` lets each product
            // flatten the other axes. All transposes are ordinary, including for complex `G`.
            kernels.blas.gemm(
                (true, false),
                (o, cols, o),
                (o, cols, cols),
                (&self.g, &c),
                scalars,
                single,
                &mut work,
            );
            kernels.blas.gemm(
                (false, false),
                (cols, o, o),
                (o, o, o),
                (&work, &self.g),
                scalars,
                single,
                &mut c,
            );

            // `W^{ab} = \bar f_{oo}^T (C')^{ab}` gives both occupied terms
            // `-W_{ij}^{ab} + W_{ji}^{ab}` by antisymmetry.
            if m2.is_some() {
                kernels.blas.gemm(
                    (true, false),
                    (o, cols, o),
                    (o, cols, cols),
                    (&self.f_oo, &c),
                    scalars,
                    single,
                    &mut work,
                );
            }

            let mut launch = stream.launch_builder(&kernels.pack);
            launch.arg(&c).arg(&work).arg(&self.e0).arg(&ou).arg(&vu);
            launch.arg(&start).arg(&size).arg(&mut *c2_prime);
            match m2.as_deref_mut() {
                Some(m) => launch.arg(m),
                None => launch.arg(&0u64),
            };
            unsafe { launch.launch(threads(pairs * n)) }?;
        }

        Ok(())
    }

    /// Apply the points of one spin to a batch of string amplitudes, the counterpart of
    /// `ContractionPoint::apply`: `F c` when `fock` holds and `S c` always, with the applied
    /// doubles at the target strings when `doubles` holds.
    /// # Arguments:
    /// - `spin`: The spin's points with their orbital counts and target doubles.
    /// - `kernels`: Kernels and cuBLAS handle.
    /// - `stream`: Stream of the GPU.
    /// - `c`: Source amplitudes.
    /// - `flags`: Whether to form `F c`, and whether to apply the doubles.
    /// # Returns:
    /// - `Result<(DeviceStringAmplitudes, DeviceStringAmplitudes), DriverError>`: `F c` and `S c`.
    /// # Errors:
    /// - A device operation fails during the contraction.
    fn apply(
        spin: &DeviceContractionSpin<T>,
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        c: &DeviceStringAmplitudes<T>,
        flags: (bool, bool),
    ) -> Result<(DeviceStringAmplitudes<T>, DeviceStringAmplitudes<T>), DriverError> {
        let (fock, doubles) = flags;
        let (o, v, npair, nb) = (spin.o, spin.v, spin.npair, c.nb);
        let blas = &kernels.blas;

        // Doubles are applied only when the spin has target doubles.
        let doubles = doubles && spin.ndouble > 0;

        // Zeroed outputs `F c` and `S c`, with applied doubles at every target string when the
        // doubles are applied.
        let output = || -> Result<DeviceStringAmplitudes<T>, DriverError> {
            Ok(DeviceStringAmplitudes {
                c0: stream.alloc_zeros(nb)?,
                c1: stream.alloc_zeros(o * nb * v)?,
                c2: None,
                d2: if doubles {
                    Some(stream.alloc_zeros(spin.nstring.max(1))?)
                } else {
                    None
                },
                nb,
            })
        };
        let mut sf = output()?;
        let mut ss = output()?;

        // Unbatched cuBLAS products, the scalars `0` and `1`, and `1` on the device.
        let single = (1, [0, 0, 0]);
        let (zero, one) = (T::from_real(0.0), T::from_real(1.0));
        let unit = one.to_device();

        // Every intermediate below is written in full before it is read, by a product with
        // `\beta = 0` or a kernel covering every element, so it is left uninitialised.
        let scratch = |n: usize| unsafe { stream.alloc::<T::Device>(n) };

        for point in &spin.points {
            // Ket singles, `t_{knb} = \sum_j G_{jk} c_{jnb}`.
            let mut t1 = scratch(o * nb * v)?;
            blas.gemm(
                (true, false),
                (o, nb * v, o),
                (o, nb * v, nb * v),
                (&point.g, &c.c1),
                (one, zero),
                single,
                &mut t1,
            );

            // Pass A. Transform the occupied indices before lowering the excitation rank.
            let doubles_in = c.c2.as_ref().filter(|_| npair > 0 && v > 1);
            let mut c2_prime = None;
            let mut m2 = None;
            let mut zy = None;

            if let Some(c2) = doubles_in {
                let mut prime = scratch(npair * v * v)?;
                if fock {
                    m2 = Some(scratch(npair * v * v)?);
                }
                point.occupied_doubles_device(
                    kernels,
                    stream,
                    (o, v),
                    c2,
                    &mut prime,
                    m2.as_mut(),
                )?;

                // Lower `(C')_{ij}^{ab}` with `\alpha` and `\bar f_{ov} Q`.
                let mut z = scratch(v * 2 * o)?;
                let (np, vv, width) = (npair as u64, v as u64, 2 * o as u64);
                let mut launch = stream.launch_builder(&kernels.lowered);
                launch
                    .arg(&prime)
                    .arg(&point.e)
                    .arg(&np)
                    .arg(&vv)
                    .arg(&width)
                    .arg(&mut z);
                unsafe { launch.launch(threads(v * 2 * o)) }?;

                c2_prime = Some(prime);
                zy = Some(z);
            }

            // Lower the rank through `\alpha`, fold in the doubles of vector zero, and carry the
            // virtual index through `Q`.
            let (ou, nbu, vu) = (o as u64, nb as u64, v as u64);

            // `r_0 = c_0 + \sum_{kb} t_{knb} \alpha_{kb}`.
            let mut r0 = scratch(nb)?;
            let mut launch = stream.launch_builder(&kernels.traced);
            launch.arg(&t1).arg(&point.alpha).arg(&c.c0).arg(&unit);
            launch.arg(&ou).arg(&nbu).arg(&vu).arg(&mut r0);
            unsafe { launch.launch(threads(nb)) }?;

            // Doubles of vector zero, `r_0 += \frac12 \sum_{kb} z_{kb} \alpha_{kb}` and
            // `t_{k0b} += z_{kb}` with `z = zy[:, :o]^T`.
            if let Some(z) = &zy {
                let width = 2 * ou;
                let mut launch = stream.launch_builder(&kernels.fold);
                launch.arg(z).arg(&width).arg(&point.alpha);
                launch.arg(&ou).arg(&nbu).arg(&vu).arg(&mut r0).arg(&mut t1);
                unsafe { launch.launch(threads(1)) }?;
            }

            // `r_{knc} = \sum_b t_{knb} Q_{cb}`.
            let mut r1 = scratch(o * nb * v)?;
            blas.gemm(
                (false, true),
                (o * nb, v, v),
                (v, v, v),
                (&t1, &point.q),
                (one, zero),
                single,
                &mut r1,
            );

            // One-body sigma by the orthogonal rules, `s_0 = \bar e_0 r_0 + \sum_{kc} \bar f_{kc} r_{knc}`
            // and `s_{ina} = \bar f_{ai} r_0 + \bar e_0 r_{ina} + (r \bar f_{vv}^T)_{ina} - (\bar f_{oo}^T r)_{ina}`,
            // with the doubles of vector zero through `\bar f_{ov} Q`.
            let sigma = if fock {
                // `s_0 = \bar e_0 r_0 + \sum_{kc} \bar f_{kc} r_{knc}`.
                let mut s0 = scratch(nb)?;
                let mut launch = stream.launch_builder(&kernels.traced);
                launch.arg(&r1).arg(&point.f_ov).arg(&r0).arg(&point.e0);
                launch.arg(&ou).arg(&nbu).arg(&vu).arg(&mut s0);
                unsafe { launch.launch(threads(nb)) }?;

                // `(r \bar f_{vv}^T)_{ina}`.
                let mut vv = scratch(o * nb * v)?;
                blas.gemm(
                    (false, true),
                    (o * nb, v, v),
                    (v, v, v),
                    (&r1, &point.f_vv),
                    (one, zero),
                    single,
                    &mut vv,
                );

                // `(\bar f_{oo}^T r)_{ina}`.
                let mut oo = scratch(o * nb * v)?;
                blas.gemm(
                    (true, false),
                    (o, nb * v, o),
                    (o, nb * v, nb * v),
                    (&point.f_oo, &r1),
                    (one, zero),
                    single,
                    &mut oo,
                );

                // Doubles of vector zero through `\bar f_{ov} Q`, `y_{ia} = \sum_b z_{b,o+i} Q_{ab}`
                // from the `\bar f_{ov} Q` columns of `zy`.
                let y = match &zy {
                    Some(z) => {
                        let mut y = scratch(o * v)?;
                        let fy = z.slice(o..);
                        blas.gemm(
                            (true, true),
                            (o, v, v),
                            (2 * o, v, v),
                            (&fy, &point.q),
                            (one, zero),
                            single,
                            &mut y,
                        );

                        Some(y)
                    }
                    None => None,
                };

                // `s_{ina}` elementwise from the products above.
                let mut s1 = scratch(o * nb * v)?;
                let mut launch = stream.launch_builder(&kernels.sigma);
                launch
                    .arg(&r0)
                    .arg(&r1)
                    .arg(&point.f_vo)
                    .arg(&point.e0)
                    .arg(&vv)
                    .arg(&oo);
                // Without doubles there is no `y`, passed as a null pointer.
                match &y {
                    Some(y) => launch.arg(y),
                    None => launch.arg(&0u64),
                };
                launch.arg(&ou).arg(&nbu).arg(&vu).arg(&mut s1);
                unsafe { launch.launch(threads(o * nb * v)) }?;

                Some((s0, s1))
            } else {
                None
            };

            // Raise through `\beta`, weighted by the point's scale `s`, `w_0 += s x_0` and
            // `w_{ina} += s (x_{ina} + \beta_{ai} x_0)`.
            let raise = |x0: &CudaSlice<T::Device>,
                         x1: &CudaSlice<T::Device>,
                         out: &mut DeviceStringAmplitudes<T>| {
                let mut launch = stream.launch_builder(&kernels.raise);
                launch.arg(x0).arg(x1).arg(&point.beta).arg(&point.scale);
                launch
                    .arg(&ou)
                    .arg(&nbu)
                    .arg(&vu)
                    .arg(&mut out.c0)
                    .arg(&mut out.c1);
                unsafe { launch.launch(threads(o * nb * v)) }
            };

            if let Some((s0, s1)) = &sigma {
                raise(s0, s1, &mut sf)?;
            }
            raise(&r0, &r1, &mut ss)?;

            if !doubles {
                continue;
            }

            // Pass B, the tiles `r_p = Q (C')_p Q^T`, `qm_p = Q m_p Q^T` and `vv_p = r_p \bar f_{vv}^T` of
            // every hole pair as batched products, then the raised doubles at the target strings.
            // Batches over the hole pairs keep the left factor fixed, or the right one.
            let fixed = (npair, [0, v * v, v * v]);
            let after = (npair, [v * v, 0, v * v]);

            // `Q x_p Q^T` of every tile, through the half product `h_p = Q x_p`.
            let sandwich = |x: &CudaSlice<T::Device>| -> Result<CudaSlice<T::Device>, DriverError> {
                let mut half = scratch(npair * v * v)?;
                blas.gemm(
                    (false, false),
                    (v, v, v),
                    (v, v, v),
                    (&point.q, x),
                    (one, zero),
                    fixed,
                    &mut half,
                );

                let mut out = scratch(npair * v * v)?;
                blas.gemm(
                    (false, true),
                    (v, v, v),
                    (v, v, v),
                    (&half, &point.q),
                    (one, zero),
                    after,
                    &mut out,
                );

                Ok(out)
            };

            // `r_p = Q (C')_p Q^T`, and for `F c` `qm_p = Q m_p Q^T` and `vv_p = r_p \bar f_{vv}^T`.
            let r = c2_prime.as_ref().map(sandwich).transpose()?;
            let (qm, vvt) = match (&m2, &r) {
                (Some(m2), Some(r)) => {
                    let qm = sandwich(m2)?;

                    let mut vvt = scratch(npair * v * v)?;
                    blas.gemm(
                        (false, true),
                        (v, v, v),
                        (v, v, v),
                        (r, &point.f_vv),
                        (one, zero),
                        after,
                        &mut vvt,
                    );

                    (Some(qm), Some(vvt))
                }
                _ => (None, None),
            };

            // Raised doubles `w^S` and, for `F c`, `w^F` added into the applied doubles at the
            // target strings. An absent tile or operator block is passed as a null pointer.
            let none = 0u64;
            let ndouble = spin.ndouble as u64;
            let mut launch = stream.launch_builder(&kernels.doubles);
            launch
                .arg(&spin.doubles)
                .arg(&spin.pairs)
                .arg(&ndouble)
                .arg(&spin.holes);
            match &r {
                Some(x) => launch.arg(x),
                None => launch.arg(&none),
            };
            match &qm {
                Some(x) => launch.arg(x),
                None => launch.arg(&none),
            };
            match &vvt {
                Some(x) => launch.arg(x),
                None => launch.arg(&none),
            };
            launch.arg(&r0).arg(&r1);
            match &sigma {
                Some((s0, s1)) => launch.arg(s0).arg(s1),
                None => launch.arg(&none).arg(&none),
            };
            launch.arg(&point.beta);
            if fock {
                launch.arg(&point.f_vo);
            } else {
                launch.arg(&none);
            }
            launch.arg(&ou).arg(&vu).arg(&nbu).arg(&point.scale);
            launch.arg(ss.d2.as_mut().expect("doubles are applied"));
            if fock {
                launch.arg(sf.d2.as_mut().expect("doubles are applied"));
            } else {
                launch.arg(&none);
            }
            unsafe { launch.launch(threads(spin.ndouble)) }?;
        }

        Ok((sf, ss))
    }
}

impl<T: NOCIScalar> DeviceContractionSpin<T> {
    /// Copy the points of one spin of a contracted pair and its target doubles.
    /// # Arguments:
    /// - `stream`: Stream of the GPU.
    /// - `points`: Host points of the spin.
    /// - `doubles`: Target doubles grouped by packed hole pair, `(string, a, b)` each.
    /// - `dims`: Occupied and virtual orbital counts, and the number of target strings.
    /// # Returns:
    /// - `Result<DeviceContractionSpin<T>, DriverError>`: The spin on the GPU.
    /// # Errors:
    /// - Allocation or transfer of the device data fails.
    fn new(
        stream: &Arc<CudaStream>,
        points: &[ContractionPoint<T>],
        doubles: &[Vec<(usize, usize, usize)>],
        dims: (usize, usize, usize),
    ) -> Result<Self, DriverError> {
        let (o, v, nstring) = dims;
        let npair = o * o.saturating_sub(1) / 2;

        // Every target double with its hole pair, and the holes `(k, l)` of each packed pair.
        let (mut triples, mut pairs) = (Vec::new(), Vec::new());

        for (p, group) in doubles.iter().enumerate() {
            for &(k, a, b) in group {
                triples.extend([k as u64, a as u64, b as u64]);
                pairs.push(p as u64);
            }
        }

        let holes = (0..o)
            .flat_map(|l| (0..l).flat_map(move |k| [k as u64, l as u64]))
            .collect::<Vec<u64>>();

        // Copy the points, and the index lists with a zero sentinel so no buffer is empty.
        Ok(Self {
            points: points
                .iter()
                .map(|point| DeviceContractionPoint::new(stream, point))
                .collect::<Result<Vec<_>, _>>()?,
            o,
            v,
            npair,
            ndouble: pairs.len(),
            doubles: stream.clone_htod(&triples.iter().copied().chain([0]).collect::<Vec<_>>())?,
            pairs: stream.clone_htod(&pairs.iter().copied().chain([0]).collect::<Vec<_>>())?,
            holes: stream.clone_htod(&holes.iter().copied().chain([0]).collect::<Vec<_>>())?,
            nstring,
        })
    }
}

impl<T: NOCIScalar> DeviceStringAmplitudes<T> {
    /// Zero amplitudes, the counterpart of `StringAmplitudes::zeros`.
    /// # Arguments:
    /// - `stream`: Stream of the GPU.
    /// - `dims`: Occupied and virtual orbital counts, the number of vectors, and whether doubles
    ///   are kept.
    /// # Returns:
    /// - `Result<DeviceStringAmplitudes<T>, DriverError>`: The amplitudes.
    /// # Errors:
    /// - A zeroed amplitude buffer cannot be allocated.
    fn zeros(
        stream: &Arc<CudaStream>,
        dims: (usize, usize, usize, bool),
    ) -> Result<Self, DriverError> {
        let (o, v, nb, doubles) = dims;
        let npair = o * o.saturating_sub(1) / 2;

        Ok(Self {
            c0: stream.alloc_zeros(nb.max(1))?,
            c1: stream.alloc_zeros((o * nb * v).max(1))?,
            c2: if doubles {
                Some(stream.alloc_zeros((npair * v * v).max(1))?)
            } else {
                None
            },
            d2: None,
            nb,
        })
    }

    /// Gather the amplitudes of one class from one plane of a determinant vector, the counterpart
    /// of `StringAmplitudes::gather`.
    /// # Arguments:
    /// - `kernels`: Kernels and cuBLAS handle.
    /// - `stream`: Stream of the GPU.
    /// - `x`: Determinant vector, of the Krylov scalar `R` the kernels were loaded for.
    /// - `plane`: Plane of `x` to read.
    /// - `class`: Entries of the class.
    /// - `slots`: Slot of each string.
    /// - `dims`: Occupied and virtual orbital counts, the number of vectors, and whether doubles
    ///   are kept.
    /// # Returns:
    /// - `Result<DeviceStringAmplitudes<T>, DriverError>`: The amplitudes.
    /// # Errors:
    /// - The device cannot gather the requested amplitude plane.
    #[allow(clippy::too_many_arguments)]
    fn gather<R: NOCIScalar>(
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<R::Device>,
        plane: i32,
        class: &DeviceSourceClass,
        slots: &CudaSlice<DeviceStringSlot>,
        dims: (usize, usize, usize, bool),
    ) -> Result<Self, DriverError> {
        let (_, v, nb, _) = dims;
        let mut out = Self::zeros(stream, dims)?;

        // Add plane `p` of `x_{det_e}` times its slot's phase into vector `batch_e` at string
        // `id_e` of every entry `e`, antisymmetrically for doubles.
        let (n, nbu, vu) = (class.n as u64, nb as u64, v as u64);
        let none = 0u64;
        let mut launch = stream.launch_builder(&kernels.gather);
        launch
            .arg(x)
            .arg(&plane)
            .arg(&class.det)
            .arg(&class.batch)
            .arg(&class.id)
            .arg(&n);
        launch
            .arg(slots)
            .arg(&nbu)
            .arg(&vu)
            .arg(&mut out.c0)
            .arg(&mut out.c1);
        match out.c2.as_mut() {
            Some(c2) => launch.arg(c2),
            None => launch.arg(&none),
        };
        unsafe { launch.launch(threads(class.n)) }?;

        Ok(out)
    }
}

impl DeviceSourceClass {
    /// Upload the entries of one source class.
    /// # Arguments:
    /// - `stream`: Stream of the GPU.
    /// - `entries`: `(det, batch, string)` of each entry.
    /// # Returns:
    /// - `Result<DeviceSourceClass, DriverError>`: The class on the GPU.
    /// # Errors:
    /// - Allocation or transfer of the device data fails.
    fn new(
        stream: &Arc<CudaStream>,
        entries: &[(usize, usize, usize)],
    ) -> Result<Self, DriverError> {
        // One field of every entry, with a zero sentinel so no buffer is empty.
        let column = |f: fn(&(usize, usize, usize)) -> usize| {
            entries
                .iter()
                .map(|e| f(e) as u64)
                .chain([0])
                .collect::<Vec<u64>>()
        };

        Ok(Self {
            det: stream.clone_htod(&column(|e| e.0))?,
            batch: stream.clone_htod(&column(|e| e.1))?,
            id: stream.clone_htod(&column(|e| e.2))?,
            n: entries.len(),
        })
    }
}

impl<T: NOCIScalar> DeviceContractedPair<T> {
    /// Copy a host contracted pair, its points and its source and target layouts.
    /// # Arguments:
    /// - `stream`: Stream of the GPU.
    /// - `pair`: Host contracted pair, with its one-body operator.
    /// - `spin`: Shared determinant-space factorisation.
    /// - `dims`: Number of orbitals and the occupied counts of the ket's alpha and beta strings.
    /// # Returns:
    /// - `Result<DeviceContractedPair<T>, DriverError>`: The pair on the GPU.
    /// # Errors:
    /// - Allocation or transfer of the device data fails.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        pair: &ContractedPair<T>,
        spin: &SpinFactorisation,
        dims: (usize, usize, usize),
    ) -> Result<Self, DriverError> {
        let (n, na, nb) = dims;
        let (source, target) = (
            &spin.parents[pair.source_parent],
            &spin.parents[pair.target_parent],
        );

        // String slots in the layout of `DeviceStringSlot`, with a default sentinel so no buffer
        // is empty.
        let slots = |slots: &[StringSlot]| -> Result<CudaSlice<DeviceStringSlot>, DriverError> {
            let records = slots
                .iter()
                .map(|slot| DeviceStringSlot {
                    rank: slot.rank as u64,
                    holes: slot.holes.map(|h| h as u64),
                    particles: slot.particles.map(|p| p as u64),
                    phase: slot.phase,
                })
                .chain([DeviceStringSlot::default()])
                .collect::<Vec<_>>();
            stream.clone_htod(&records)
        };

        // Index lists with a zero sentinel.
        let index = |values: Vec<u64>| {
            stream.clone_htod(&values.into_iter().chain([0]).collect::<Vec<_>>())
        };

        // Sources by class: the beta-reference column, the alpha-reference row over excited beta
        // strings, and the single-single block with one column per beta single in string order.
        let mut columns = source
            .entries
            .iter()
            .filter(|e| source.aslots[e.a].rank == 1 && source.bslots[e.b].rank == 1)
            .map(|e| e.b)
            .collect::<Vec<_>>();
        columns.sort_unstable();
        columns.dedup();

        // Each source entry as `(det, batch, string)` in its class, class 3 batched by column.
        let (mut column, mut row, mut grouped) = (Vec::new(), Vec::new(), Vec::new());

        for e in &source.entries {
            match (source.aslots[e.a].rank, source.bslots[e.b].rank) {
                (_, 0) => column.push((e.det, 0, e.a)),
                (0, _) => row.push((e.det, 0, e.b)),
                (1, 1) => {
                    let c = columns
                        .binary_search(&e.b)
                        .expect("every single-single column");
                    grouped.push((e.det, c, e.a));
                }
                _ => {}
            }
        }

        // Target singles of each spin, with the row of each target string among them.
        let singles = |slots: &[StringSlot]| {
            let ids = (0..slots.len())
                .filter(|&k| slots[k].rank == 1)
                .map(|k| k as u64)
                .collect::<Vec<_>>();
            let mut rows = vec![u64::MAX; slots.len()];

            for (r, &k) in ids.iter().enumerate() {
                rows[k as usize] = r as u64;
            }

            (ids, rows)
        };
        let (aids, arows) = singles(&target.aslots);
        let (bids, brows) = singles(&target.bslots);

        // Target determinants as `(det, a, b)` triples.
        let targets = target
            .entries
            .iter()
            .flat_map(|e| [e.det as u64, e.a as u64, e.b as u64])
            .collect::<Vec<_>>();

        // Records of seven entries per target string, seeded with the reference fields, which do
        // not depend on the amplitudes.
        let seed = |reference: &(Vec<T>, Vec<T>), at: (usize, usize)| {
            let mut records = vec![T::from_real(0.0); (7 * reference.0.len()).max(1)];

            for (k, (&f, &s)) in reference.0.iter().zip(&reference.1).enumerate() {
                records[7 * k + at.0] = f;
                records[7 * k + at.1] = s;
            }

            upload(stream, &records)
        };

        // Copy both spins, the seeded records, the slots, the source classes and the targets.
        Ok(Self {
            target_parent: pair.target_parent,
            source_parent: pair.source_parent,
            alpha: DeviceContractionSpin::new(
                stream,
                &pair.alpha,
                &pair.doubles_alpha,
                (na, n - na, target.aslots.len()),
            )?,
            beta: DeviceContractionSpin::new(
                stream,
                &pair.beta,
                &pair.doubles_beta,
                (nb, n - nb, target.bslots.len()),
            )?,
            alpha_records: seed(&pair.reference_alpha, (2, 3))?,
            beta_records: seed(&pair.reference_beta, (0, 1))?,
            source_aslots: slots(&source.aslots)?,
            source_bslots: slots(&source.bslots)?,
            target_aslots: slots(&target.aslots)?,
            target_bslots: slots(&target.bslots)?,
            column: DeviceSourceClass::new(stream, &column)?,
            row: DeviceSourceClass::new(stream, &row)?,
            grouped: DeviceSourceClass::new(stream, &grouped)?,
            ncol: columns.len(),
            columns: index(columns.iter().map(|&b| b as u64).collect())?,
            ntarget: target.entries.len(),
            targets: index(targets)?,
            nsa: aids.len(),
            nsb: bids.len(),
            aids: index(aids)?,
            arows: index(arows)?,
            bids: index(bids)?,
            brows: index(brows)?,
        })
    }

    /// Apply the pair to a determinant vector and add `(F + \lambda S) x` into `y` at the target
    /// determinants, the counterpart of `ContractedPair::apply_pair`. The vector passes through the
    /// pipeline one plane at a time, each plane added back with its phase.
    /// # Arguments:
    /// - `self`: Pair on the GPU.
    /// - `kernels`: Kernels and cuBLAS handle of the Krylov scalar `R`.
    /// - `stream`: Stream of the GPU.
    /// - `vectors`: Source vector `x` and the product `y` being accumulated.
    /// - `lambda`: Overlap shift `\lambda`.
    /// # Returns:
    /// - `Result<(), DriverError>`: Adds the pair's contribution into `y`.
    /// # Errors:
    /// - A device operation fails during the contraction.
    pub(crate) fn apply_pair<R: NOCIScalar>(
        &self,
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        vectors: (&CudaSlice<R::Device>, &mut CudaSlice<R::Device>),
        lambda: R,
    ) -> Result<(), DriverError> {
        let (x, y) = vectors;
        let lambda = lambda.to_device();

        // Each plane of `x` in the chemistry scalar: the real and imaginary parts of a complex
        // vector over real chemistry, otherwise the vector itself.
        for plane in 0..R::LANES / T::LANES {
            let phase = if plane == 0 {
                R::from_real(1.0)
            } else {
                R::from_imag(1.0)
            };
            self.apply_pair_plane::<R>(
                kernels,
                stream,
                (x, &mut *y),
                plane as i32,
                (lambda, phase),
            )?;
        }

        Ok(())
    }

    /// Apply the pair to one plane of a determinant vector and add `\phi (F + \lambda S) x_p` into
    /// `y` at the target determinants, where `\phi` is the plane's phase.
    /// # Arguments:
    /// - `self`: Pair on the GPU.
    /// - `kernels`: Kernels and cuBLAS handle of the Krylov scalar `R`.
    /// - `stream`: Stream of the GPU.
    /// - `vectors`: Source vector `x` and the product `y` being accumulated.
    /// - `plane`: Plane `p` of `x`.
    /// - `scalars`: Overlap shift `\lambda` and phase `\phi`.
    /// # Returns:
    /// - `Result<(), DriverError>`: Adds the plane's contribution into `y`.
    /// # Errors:
    /// - A device operation fails during the contraction.
    fn apply_pair_plane<R: NOCIScalar>(
        &self,
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        vectors: (&CudaSlice<R::Device>, &mut CudaSlice<R::Device>),
        plane: i32,
        scalars: (R::Device, R),
    ) -> Result<(), DriverError> {
        let (x, y) = vectors;
        let (lambda, phase) = (scalars.0, scalars.1.to_device());

        // Each spin, and the dimensions of a batch of `nb` vectors of it.
        let (alpha, beta) = (&self.alpha, &self.beta);
        let adims = |nb: usize, doubles: bool| (alpha.o, alpha.v, nb, doubles);
        let bdims = |nb: usize, doubles: bool| (beta.o, beta.v, nb, doubles);

        let apply = DeviceContractionPoint::apply;
        let ncol = self.ncol;

        // Class 1, the beta-reference column, as alpha amplitudes with `F^\alpha c` and
        // `S^\alpha c`.
        let c = DeviceStringAmplitudes::gather::<R>(
            kernels,
            stream,
            x,
            plane,
            &self.column,
            &self.source_aslots,
            adims(1, true),
        )?;
        let (fa1, sa1) = apply(alpha, kernels, stream, &c, (true, true))?;

        // Class 2, the alpha-reference row over excited beta strings, as beta amplitudes with
        // `F^\beta c` and `S^\beta c`.
        let c = DeviceStringAmplitudes::gather::<R>(
            kernels,
            stream,
            x,
            plane,
            &self.row,
            &self.source_bslots,
            bdims(1, true),
        )?;
        let (fb2, sb2) = apply(beta, kernels, stream, &c, (true, true))?;

        // Class 3, one column of `D^{11}` per beta single, every column a vector of one batch per
        // spin: the alpha singles of the columns, and each column's beta single with unit
        // amplitude, read as plane zero of a unit vector of the Krylov scalar. The unit vector,
        // and a class with one entry per column at that column's beta single.
        let ones = upload(stream, &[R::from_real(1.0)])?;
        let unit = DeviceSourceClass {
            det: stream.alloc_zeros(ncol.max(1))?,
            batch: stream.clone_htod(&(0..ncol.max(1) as u64).collect::<Vec<_>>())?,
            id: stream.clone_dtod(&self.columns)?,
            n: ncol,
        };

        // The alpha singles of every column, and the unit beta single of every column.
        let ca = DeviceStringAmplitudes::gather::<R>(
            kernels,
            stream,
            x,
            plane,
            &self.grouped,
            &self.source_aslots,
            adims(ncol, false),
        )?;
        let cb = DeviceStringAmplitudes::gather::<R>(
            kernels,
            stream,
            &ones,
            0,
            &unit,
            &self.source_bslots,
            bdims(ncol, false),
        )?;

        // `F c` and `S c` of both spins of every column. Without single-single sources the batch
        // is empty and every class-3 output is zero.
        let ((fa3, sa3), (fb3, sb3)) = if ncol > 0 {
            (
                apply(alpha, kernels, stream, &ca, (true, false))?,
                apply(beta, kernels, stream, &cb, (true, false))?,
            )
        } else {
            let zero = |dims| DeviceStringAmplitudes::zeros(stream, dims);
            (
                (zero(adims(0, false))?, zero(adims(0, false))?),
                (zero(bdims(0, false))?, zero(bdims(0, false))?),
            )
        };

        // Beta-reference targets: alpha applies of `D^{11} w^S` and `D^{11} w^F`, with the
        // weighted column sum `x_{ia} = \sum_c c_{ica} w_c` of the alpha singles.
        let weighted =
            |w: &CudaSlice<T::Device>| -> Result<DeviceStringAmplitudes<T>, DriverError> {
                let mut out = DeviceStringAmplitudes::zeros(stream, adims(1, false))?;

                let (o, nc, v) = (alpha.o as u64, ncol as u64, alpha.v as u64);
                let mut launch = stream.launch_builder(&kernels.weighted);
                launch
                    .arg(&ca.c1)
                    .arg(w)
                    .arg(&o)
                    .arg(&nc)
                    .arg(&v)
                    .arg(&mut out.c1);
                unsafe { launch.launch(threads(alpha.o * alpha.v)) }?;

                Ok(out)
            };

        let (fws, sws) = apply(alpha, kernels, stream, &weighted(&sb3.c0)?, (true, true))?;
        let (_, swf) = apply(alpha, kernels, stream, &weighted(&fb3.c0)?, (false, true))?;

        // Alpha-reference targets: beta applies of the reference rows of `F^\alpha D^{11}` and
        // `S^\alpha D^{11}`, each column's value placed at its beta single,
        // `x_{ia} = pick_c \phi_c`.
        let reference_row =
            |pick: &CudaSlice<T::Device>| -> Result<DeviceStringAmplitudes<T>, DriverError> {
                let mut out = DeviceStringAmplitudes::zeros(stream, bdims(1, false))?;

                let (nc, v) = (ncol as u64, beta.v as u64);
                let mut launch = stream.launch_builder(&kernels.reference);
                launch
                    .arg(pick)
                    .arg(&self.columns)
                    .arg(&nc)
                    .arg(&self.source_bslots)
                    .arg(&v)
                    .arg(&mut out.c1);
                unsafe { launch.launch(threads(ncol)) }?;

                Ok(out)
            };

        let (_, suf) = apply(
            beta,
            kernels,
            stream,
            &reference_row(&fa3.c0)?,
            (false, true),
        )?;
        let (fus, sus) = apply(
            beta,
            kernels,
            stream,
            &reference_row(&sa3.c0)?,
            (true, true),
        )?;

        // Single-single targets: `Y^F = X^F (S^\beta)^T + X^S (F^\beta)^T` and
        // `Y^S = X^S (S^\beta)^T`, with one row per target alpha single and one column per target
        // beta single.
        let (nsa, nsb) = (self.nsa, self.nsb);
        let mut yf = stream.alloc_zeros::<T::Device>((nsa * nsb).max(1))?;
        let mut ys = stream.alloc_zeros::<T::Device>((nsa * nsb).max(1))?;

        if ncol > 0 && nsa > 0 && nsb > 0 {
            // Single rows `m_{cr} = c_{i_r c a_r} \phi_r` of a batch at every target single `r`.
            let rows = |c: &DeviceStringAmplitudes<T>,
                        ids: &CudaSlice<u64>,
                        nsingle: usize,
                        slots: &CudaSlice<DeviceStringSlot>,
                        v: usize|
             -> Result<CudaSlice<T::Device>, DriverError> {
                // Written in full by the kernel below, so left uninitialised.
                let mut m = unsafe { stream.alloc::<T::Device>(ncol * nsingle) }?;

                let (ns, nc, vu) = (nsingle as u64, ncol as u64, v as u64);
                let mut launch = stream.launch_builder(&kernels.singles);
                launch
                    .arg(&c.c1)
                    .arg(ids)
                    .arg(&ns)
                    .arg(slots)
                    .arg(&nc)
                    .arg(&vu)
                    .arg(&mut m);
                unsafe { launch.launch(threads(ncol * nsingle)) }?;

                Ok(m)
            };

            // `X^F` and `X^S` of the alpha singles, and `F^\beta` and `S^\beta` of the beta
            // singles, each `ncol x nsingle`.
            let xf = rows(&fa3, &self.aids, nsa, &self.target_aslots, alpha.v)?;
            let xs = rows(&sa3, &self.aids, nsa, &self.target_aslots, alpha.v)?;

            let bf = rows(&fb3, &self.bids, nsb, &self.target_bslots, beta.v)?;
            let bs = rows(&sb3, &self.bids, nsb, &self.target_bslots, beta.v)?;

            // Unbatched cuBLAS products and the scalars `0` and `1`.
            let single = (1, [0, 0, 0]);
            let (zero, one) = (T::from_real(0.0), T::from_real(1.0));
            let blas = &kernels.blas;

            // `Y^F = X^F (S^\beta)^T`.
            blas.gemm(
                (true, false),
                (nsa, nsb, ncol),
                (nsa, nsb, nsb),
                (&xf, &bs),
                (one, zero),
                single,
                &mut yf,
            );

            // `Y^F += X^S (F^\beta)^T`.
            blas.gemm(
                (true, false),
                (nsa, nsb, ncol),
                (nsa, nsb, nsb),
                (&xs, &bf),
                (one, one),
                single,
                &mut yf,
            );

            // `Y^S = X^S (S^\beta)^T`.
            blas.gemm(
                (true, false),
                (nsa, nsb, ncol),
                (nsa, nsb, nsb),
                (&xs, &bs),
                (one, zero),
                single,
                &mut ys,
            );
        }

        // Every class at the target strings, seven entries per string: alpha
        // `[F_1, S_1, F_0, S_0, F_{ws}, S_{ws}, S_{wf}]` and beta
        // `[F_0, S_0, F_2, S_2, S_{uf}, F_{us}, S_{us}]`.
        let records = |spin: &DeviceContractionSpin<T>,
                       slots: &CudaSlice<DeviceStringSlot>,
                       seed: &CudaSlice<T::Device>,
                       fields: [Option<&DeviceStringAmplitudes<T>>; 7]|
         -> Result<CudaSlice<T::Device>, DriverError> {
            let nstring = spin.nstring;
            let mut out = stream.clone_dtod(seed)?;

            for (field, amplitudes) in fields.iter().enumerate() {
                // Field `field` of every record from vector zero of the amplitudes, `c_0`,
                // `c_{ia}` or `d_2` of each string times its phase.
                if let Some(c) = amplitudes {
                    let none = 0u64;
                    let (ns, n0, nb, v) = (nstring as u64, 0u64, c.nb as u64, spin.v as u64);
                    let (stride, f) = (7u64, field as u64);

                    let mut launch = stream.launch_builder(&kernels.read);
                    launch.arg(slots).arg(&ns).arg(&c.c0).arg(&c.c1);
                    // Amplitudes without applied doubles pass a null pointer.
                    match c.d2.as_ref() {
                        Some(d2) => launch.arg(d2),
                        None => launch.arg(&none),
                    };
                    launch
                        .arg(&n0)
                        .arg(&nb)
                        .arg(&v)
                        .arg(&stride)
                        .arg(&f)
                        .arg(&mut out);
                    unsafe { launch.launch(threads(nstring)) }?;
                }
            }

            Ok(out)
        };

        let alpha_fields = [
            Some(&fa1),
            Some(&sa1),
            None,
            None,
            Some(&fws),
            Some(&sws),
            Some(&swf),
        ];
        let arecords = records(
            alpha,
            &self.target_aslots,
            &self.alpha_records,
            alpha_fields,
        )?;

        let beta_fields = [
            None,
            None,
            Some(&fb2),
            Some(&sb2),
            Some(&suf),
            Some(&fus),
            Some(&sus),
        ];
        let brecords = records(beta, &self.target_bslots, &self.beta_records, beta_fields)?;

        // `y_{det} += \phi (F + \lambda S)` at every target determinant.
        let (nt, nbu) = (self.ntarget as u64, nsb as u64);
        let mut launch = stream.launch_builder(&kernels.targets);
        launch
            .arg(&self.targets)
            .arg(&nt)
            .arg(&arecords)
            .arg(&brecords);
        launch
            .arg(&self.target_aslots)
            .arg(&self.target_bslots)
            .arg(&self.arows)
            .arg(&self.brows);
        launch.arg(&yf).arg(&ys).arg(&nbu);
        launch.arg(&lambda).arg(&phase).arg(y);
        unsafe { launch.launch(threads(self.ntarget)) }?;

        Ok(())
    }
}
