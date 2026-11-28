// noci/factorise/contracted/device.rs
//! `DeviceContractedPair`, the GPU counterpart of `ContractedPair` in `contracted.rs`, with its
//! kernels in `device.cu`. Each type and method mirrors the host one of the same name:
//! `DeviceContractionPoint` for `ContractionPoint`, `DeviceStringAmplitudes` for
//! `StringAmplitudes`, and `apply` and `apply_pair` for the host methods. The host builds every
//! contraction point, as `ContractedPair::new` does, and the device copies its matrices once,
//! together with the packed products of passes A and B that the host forms within each `apply`.
//! The matrix products run in cuBLAS and the elementwise stages in the kernels. Two layouts differ
//! from the host's: the doubles of a vector are stored by hole pair, `c2[p, a, b]`, so each pair's
//! virtual tile is contiguous for batched products, and the columns of class 3 form one batch
//! rather than chunks for threads. Real scalars only.

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, StridedBatchedConfig};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, DriverError,
    LaunchConfig, PushKernelArg,
};
use ndarray::{Array2, Array3, s};

// Crate-root imports.
use crate::NOCIScalar;
use crate::gpu::Device;

// Parent/sibling imports.
use super::super::{SpinFactorisation, StringSlot};
use super::{ContractedPair, ContractionPoint};

/// Kernels of `device.cu`, compiled by `build/build.rs`.
const KERNELS: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/noci/factorise/contracted/device.fatbin"
));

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

/// The kernels of `device.cu` with the cuBLAS handle of their stream.
pub(crate) struct DeviceContractedKernels {
    /// cuBLAS handle bound to the stream of the one-body operator.
    blas: CudaBlas,
    /// Kernel `gather_string_amplitudes`.
    gather: CudaFunction,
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

/// Device counterpart of `ContractionPoint`: one extrapolation point of one spin, with the packed
/// products of passes A and B formed from it once.
struct DeviceContractionPoint {
    /// Lagrange weight of the point times `\det M_0`.
    scale: f64,
    /// `G = M_0^{-1}`, `o x o`.
    g: CudaSlice<f64>,
    /// `\alpha`, `o x v`.
    alpha: CudaSlice<f64>,
    /// `\beta`, `v x o`.
    beta: CudaSlice<f64>,
    /// `Q`, `v x v`.
    q: CudaSlice<f64>,
    /// `f_{oo}`, `o x o`.
    f_oo: CudaSlice<f64>,
    /// `f_{ov}`, `o x v`.
    f_ov: CudaSlice<f64>,
    /// `f_{vo}`, `v x o`.
    f_vo: CudaSlice<f64>,
    /// `f_{vv}`, `v x v`.
    f_vv: CudaSlice<f64>,
    /// `e_0 = \operatorname{tr} f_{oo}`.
    e0: f64,
    /// Pass A, `D_{qp} = (G^T E_q G)_p`, `npair x npair`.
    d: CudaSlice<f64>,
    /// Pass A for `F c`, `M_{qp} = (e_0 E_q - E_q f_{oo} + (E_q f_{oo})^T)_p`, `npair x npair`.
    m: CudaSlice<f64>,
    /// Rows `E_p x_b` with `x = \alpha` then `x = \tilde f = f_{ov} Q`, `npair x v x 2o`.
    e: CudaSlice<f64>,
}

/// The device data of one spin of a contracted pair: its points, orbital counts and the target
/// doubles grouped by hole pair.
struct DeviceContractionSpin {
    /// Extrapolation points.
    points: Vec<DeviceContractionPoint>,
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
pub(crate) struct DeviceStringAmplitudes {
    /// Reference amplitudes, `nb`.
    c0: CudaSlice<f64>,
    /// Single amplitudes, `o x nb x v`.
    c1: CudaSlice<f64>,
    /// Double amplitudes of a single vector, `npair x v x v`.
    c2: Option<CudaSlice<f64>>,
    /// Applied doubles of a single vector at every target string.
    d2: Option<CudaSlice<f64>>,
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
pub(crate) struct DeviceContractedPair {
    /// Target parent `Q`, the bra.
    pub(crate) target_parent: usize,
    /// Source parent `P`, the ket.
    pub(crate) source_parent: usize,
    /// Alpha points and doubles.
    alpha: DeviceContractionSpin,
    /// Beta points and doubles.
    beta: DeviceContractionSpin,
    /// Alpha records seeded with `F^\alpha c_0` and `S^\alpha c_0` of the ket alpha reference in
    /// fields two and three of every target alpha string, the rest zero.
    alpha_records: CudaSlice<f64>,
    /// Beta records seeded with `F^\beta c_0` and `S^\beta c_0` of the ket beta reference in
    /// fields zero and one of every target beta string, the rest zero.
    beta_records: CudaSlice<f64>,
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
    /// Load the kernels and bind cuBLAS to the device's stream.
    /// # Arguments:
    /// - `device`: GPU of the one-body operator.
    /// # Returns:
    /// - `Result<DeviceContractedKernels, DriverError>`: The kernels.
    pub(crate) fn new(device: &Device) -> Result<Self, DriverError> {
        let module = device.load(KERNELS)?;
        let blas = CudaBlas::new(device.stream.clone())
            .unwrap_or_else(|e| panic!("failed to start cuBLAS: {e}"));

        Ok(Self {
            blas,
            gather: module.load_function("gather_string_amplitudes")?,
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

/// Row-major `C = \alpha op(A) op(B) + \beta C` through column-major cuBLAS, as
/// `C^T = op(B)^T op(A)^T`, optionally for a batch of products at fixed strides.
/// # Arguments:
/// - `blas`: cuBLAS handle.
/// - `trans`: Whether `A` and `B` are transposed.
/// - `dims`: `m`, `n` and `k` of `C = op(A) op(B)`, with `C` an `m x n` matrix.
/// - `lds`: Row lengths of `A`, `B` and `C` as stored.
/// - `operands`: `A` and `B`.
/// - `scalars`: `\alpha` and `\beta`.
/// - `batch`: Number of products and the strides of `A`, `B` and `C` between them.
/// - `c`: `C`, updated in place.
/// # Returns:
/// - `()`: Writes `C`.
#[allow(clippy::too_many_arguments)]
fn gemm<A: DevicePtr<f64>, B: DevicePtr<f64>, C: DevicePtrMut<f64>>(
    blas: &CudaBlas,
    trans: (bool, bool),
    dims: (usize, usize, usize),
    lds: (usize, usize, usize),
    operands: (&A, &B),
    scalars: (f64, f64),
    batch: (usize, [usize; 3]),
    c: &mut C,
) {
    let ((ta, tb), (m, n, k), (lda, ldb, ldc)) = (trans, dims, lds);
    let op = |t: bool| {
        if t {
            cublasOperation_t::CUBLAS_OP_T
        } else {
            cublasOperation_t::CUBLAS_OP_N
        }
    };
    let config = GemmConfig {
        transa: op(tb),
        transb: op(ta),
        m: n as i32,
        n: m as i32,
        k: k as i32,
        alpha: scalars.0,
        lda: ldb as i32,
        ldb: lda as i32,
        beta: scalars.1,
        ldc: ldc as i32,
    };
    let (a, b) = operands;
    let (count, [sa, sb, sc]) = batch;

    let result = if count == 1 {
        unsafe { blas.gemm(config, b, a, c) }
    } else {
        let config = StridedBatchedConfig {
            gemm: config,
            batch_size: count as i32,
            stride_a: sb as i64,
            stride_b: sa as i64,
            stride_c: sc as i64,
        };
        unsafe { blas.gemm_strided_batched(config, b, a, c) }
    };
    result.unwrap_or_else(|e| panic!("cuBLAS product failed: {e}"));
}

/// Launch configuration with one thread per work item in blocks of 128.
/// # Arguments:
/// - `items`: Number of threads needed.
/// # Returns:
/// - `LaunchConfig`: Grid covering `items`, at least one thread.
fn threads(items: usize) -> LaunchConfig {
    LaunchConfig::for_num_elems(items.max(1) as u32)
}

impl DeviceContractionPoint {
    /// Copy one host contraction point and form its packed products.
    /// # Arguments:
    /// - `stream`: Stream of the GPU.
    /// - `point`: Host point, with its one-body operator.
    /// # Returns:
    /// - `Result<DeviceContractionPoint, DriverError>`: The point on the GPU.
    fn new<T: NOCIScalar>(
        stream: &Arc<CudaStream>,
        point: &ContractionPoint<T>,
    ) -> Result<Self, DriverError> {
        let real = |a: &Array2<T>| a.mapv(|z| z.re());
        let (g, alpha, beta, q) = (
            real(&point.g),
            real(&point.alpha),
            real(&point.beta),
            real(&point.q),
        );
        let f = real(
            point
                .f
                .as_ref()
                .expect("one-body points carry their operator"),
        );
        let (o, v) = alpha.dim();
        let f_oo = f.slice(s![..o, ..o]).to_owned();
        let f_ov = f.slice(s![..o, o..]).to_owned();
        let f_vo = f.slice(s![o.., ..o]).to_owned();
        let f_vv = f.slice(s![o.., o..]).to_owned();
        let e0 = f_oo.diag().sum();

        // Occupied pairs `k < l` in packed order `p = l(l-1)/2 + k`, with the unit antisymmetric
        // matrix `E_p` of each and the packed coefficients of an antisymmetric matrix.
        let pairs = (0..o)
            .flat_map(|l| (0..l).map(move |k| (k, l)))
            .collect::<Vec<_>>();
        let npair = pairs.len();
        let unit = |p: usize| {
            let (k, l) = pairs[p];
            let mut e = Array2::<f64>::zeros((o, o));
            e[(k, l)] = 1.0;
            e[(l, k)] = -1.0;
            e
        };
        let pack = |x: &Array2<f64>| pairs.iter().map(|&(k, l)| x[(k, l)]).collect::<Vec<_>>();

        // Pass A, `D_{qp} = (G^T E_q G)_p` and `M_{qp} = (e_0 E_q - E_q f_{oo} + (E_q f_{oo})^T)_p`.
        let mut d = Array2::<f64>::zeros((npair, npair));
        let mut m = Array2::<f64>::zeros((npair, npair));
        for p in 0..npair {
            let packed = pack(&g.t().dot(&unit(p)).dot(&g));
            d.row_mut(p).assign(&ndarray::Array1::from(packed));
            let ef = unit(p).dot(&f_oo);
            let packed = pack(&(unit(p).mapv(|x| x * e0) - &ef + ef.t()));
            m.row_mut(p).assign(&ndarray::Array1::from(packed));
        }

        // Pass B rows `E_p x_b`, `x_{lb}` at `k` and `-x_{kb}` at `l`, for `x = \alpha` in the first
        // `o` columns and `x = \tilde f = f_{ov} Q` in the next `o`.
        let f_tilde = f_ov.dot(&q);
        let mut e = Array3::<f64>::zeros((npair, v, 2 * o));
        for (p, &(k, l)) in pairs.iter().enumerate() {
            for b in 0..v {
                e[(p, b, k)] = alpha[(l, b)];
                e[(p, b, l)] = -alpha[(k, b)];
                e[(p, b, o + k)] = f_tilde[(l, b)];
                e[(p, b, o + l)] = -f_tilde[(k, b)];
            }
        }

        let upload = |a: &[f64]| stream.clone_htod(a);
        Ok(Self {
            scale: point.scale.re(),
            g: upload(g.as_slice().expect("standard layout"))?,
            alpha: upload(alpha.as_slice().expect("standard layout"))?,
            beta: upload(beta.as_slice().expect("standard layout"))?,
            q: upload(q.as_slice().expect("standard layout"))?,
            f_oo: upload(f_oo.as_slice().expect("standard layout"))?,
            f_ov: upload(f_ov.as_slice().expect("standard layout"))?,
            f_vo: upload(f_vo.as_slice().expect("standard layout"))?,
            f_vv: upload(f_vv.as_slice().expect("standard layout"))?,
            e0,
            d: upload(d.as_slice().expect("standard layout"))?,
            m: upload(m.as_slice().expect("standard layout"))?,
            e: upload(e.as_slice().expect("standard layout"))?,
        })
    }

    /// Apply the points of one spin to a batch of string amplitudes, the counterpart of
    /// `ContractionPoint::apply`: `F c` when `fock` holds and `S c` always, with the applied
    /// doubles at the target strings when `doubles` holds.
    /// # Arguments:
    /// - `points`: The spin's points with their orbital counts and target doubles.
    /// - `kernels`: Kernels and cuBLAS handle.
    /// - `stream`: Stream of the GPU.
    /// - `c`: Source amplitudes.
    /// - `flags`: Whether to form `F c`, and whether to apply the doubles.
    /// # Returns:
    /// - `Result<(DeviceStringAmplitudes, DeviceStringAmplitudes), DriverError>`: `F c` and `S c`.
    fn apply(
        spin: &DeviceContractionSpin,
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        c: &DeviceStringAmplitudes,
        flags: (bool, bool),
    ) -> Result<(DeviceStringAmplitudes, DeviceStringAmplitudes), DriverError> {
        let (fock, doubles) = flags;
        let (o, v, npair, nb) = (spin.o, spin.v, spin.npair, c.nb);
        let blas = &kernels.blas;
        let doubles = doubles && spin.ndouble > 0;

        let output = || -> Result<DeviceStringAmplitudes, DriverError> {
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
        let one = (1, [0, 0, 0]);

        // Every intermediate below is written in full before it is read, by a product with
        // `\beta = 0` or a kernel covering every element, so it is left uninitialised.
        let scratch = |n: usize| unsafe { stream.alloc::<f64>(n) };

        for point in &spin.points {
            // Ket singles, `t_{knb} = \sum_j G_{jk} c_{jnb}`.
            let mut t1 = scratch(o * nb * v)?;
            gemm(
                blas,
                (true, false),
                (o, nb * v, o),
                (o, nb * v, nb * v),
                (&point.g, &c.c1),
                (1.0, 0.0),
                one,
                &mut t1,
            );

            // Pass A, `t_p = \sum_q D_{qp} c_q`, and for `F c` `m_p = \sum_q M_{qp} t_q`, with the
            // contraction `zy` of the transformed doubles with `\alpha` and `\tilde f`.
            let doubles_in = c.c2.as_ref().filter(|_| npair > 0);
            let mut t2 = None;
            let mut m2 = None;
            let mut zy = None;
            if let Some(c2) = doubles_in {
                let mut t = scratch(npair * v * v)?;
                gemm(
                    blas,
                    (true, false),
                    (npair, v * v, npair),
                    (npair, v * v, v * v),
                    (&point.d, c2),
                    (1.0, 0.0),
                    one,
                    &mut t,
                );
                if fock {
                    let mut m = scratch(npair * v * v)?;
                    gemm(
                        blas,
                        (true, false),
                        (npair, v * v, npair),
                        (npair, v * v, v * v),
                        (&point.m, &t),
                        (1.0, 0.0),
                        one,
                        &mut m,
                    );
                    m2 = Some(m);
                }
                let mut z = scratch(v * 2 * o)?;
                let (np, vv, width) = (npair as u64, v as u64, 2 * o as u64);
                let mut launch = stream.launch_builder(&kernels.lowered);
                launch
                    .arg(&t)
                    .arg(&point.e)
                    .arg(&np)
                    .arg(&vv)
                    .arg(&width)
                    .arg(&mut z);
                unsafe { launch.launch(threads(v * 2 * o)) }?;
                t2 = Some(t);
                zy = Some(z);
            }

            // Lower the rank through `\alpha`, `r_0 = c_0 + \sum_{kb} t_{knb} \alpha_{kb}`, fold in the
            // doubles of vector zero, and carry the virtual index through `Q`.
            let (ou, nbu, vu) = (o as u64, nb as u64, v as u64);
            let mut r0 = scratch(nb)?;
            let mut launch = stream.launch_builder(&kernels.traced);
            launch.arg(&t1).arg(&point.alpha).arg(&c.c0).arg(&1.0f64);
            launch.arg(&ou).arg(&nbu).arg(&vu).arg(&mut r0);
            unsafe { launch.launch(threads(nb)) }?;
            if let Some(z) = &zy {
                let width = 2 * ou;
                let mut launch = stream.launch_builder(&kernels.fold);
                launch.arg(z).arg(&width).arg(&point.alpha);
                launch.arg(&ou).arg(&nbu).arg(&vu).arg(&mut r0).arg(&mut t1);
                unsafe { launch.launch(threads(1)) }?;
            }
            let mut r1 = scratch(o * nb * v)?;
            gemm(
                blas,
                (false, true),
                (o * nb, v, v),
                (v, v, v),
                (&t1, &point.q),
                (1.0, 0.0),
                one,
                &mut r1,
            );

            // One-body sigma by the orthogonal rules, `s_0 = e_0 r_0 + \sum_{kc} f_{kc} r_{knc}` and
            // `s_{ina} = f_{ai} r_0 + e_0 r_{ina} + (r f_{vv}^T)_{ina} - (f_{oo}^T r)_{ina}`, with the
            // doubles of vector zero through `\tilde f`.
            let sigma = if fock {
                let mut s0 = scratch(nb)?;
                let mut launch = stream.launch_builder(&kernels.traced);
                launch.arg(&r1).arg(&point.f_ov).arg(&r0).arg(&point.e0);
                launch.arg(&ou).arg(&nbu).arg(&vu).arg(&mut s0);
                unsafe { launch.launch(threads(nb)) }?;

                let mut vv = scratch(o * nb * v)?;
                gemm(
                    blas,
                    (false, true),
                    (o * nb, v, v),
                    (v, v, v),
                    (&r1, &point.f_vv),
                    (1.0, 0.0),
                    one,
                    &mut vv,
                );
                let mut oo = scratch(o * nb * v)?;
                gemm(
                    blas,
                    (true, false),
                    (o, nb * v, o),
                    (o, nb * v, nb * v),
                    (&point.f_oo, &r1),
                    (1.0, 0.0),
                    one,
                    &mut oo,
                );
                let y = match &zy {
                    Some(z) => {
                        let mut y = scratch(o * v)?;
                        let fy = z.slice(o..);
                        gemm(
                            blas,
                            (true, true),
                            (o, v, v),
                            (2 * o, v, v),
                            (&fy, &point.q),
                            (1.0, 0.0),
                            one,
                            &mut y,
                        );
                        Some(y)
                    }
                    None => None,
                };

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

            // Raise through `\beta`, weighted by the point's scale.
            let raise =
                |x0: &CudaSlice<f64>, x1: &CudaSlice<f64>, out: &mut DeviceStringAmplitudes| {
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

            // Pass B, the tiles `r_p = Q t_p Q^T`, `qm_p = Q m_p Q^T` and `vv_p = r_p f_{vv}^T` of every
            // hole pair as batched products, then the raised doubles at the target strings.
            let fixed = (npair, [0, v * v, v * v]);
            let after = (npair, [v * v, 0, v * v]);
            let sandwich = |x: &CudaSlice<f64>| -> Result<CudaSlice<f64>, DriverError> {
                let mut half = scratch(npair * v * v)?;
                gemm(
                    blas,
                    (false, false),
                    (v, v, v),
                    (v, v, v),
                    (&point.q, x),
                    (1.0, 0.0),
                    fixed,
                    &mut half,
                );
                let mut out = scratch(npair * v * v)?;
                gemm(
                    blas,
                    (false, true),
                    (v, v, v),
                    (v, v, v),
                    (&half, &point.q),
                    (1.0, 0.0),
                    after,
                    &mut out,
                );
                Ok(out)
            };
            let r = t2.as_ref().map(sandwich).transpose()?;
            let (qm, vvt) = match (&m2, &r) {
                (Some(m2), Some(r)) => {
                    let qm = sandwich(m2)?;
                    let mut vvt = scratch(npair * v * v)?;
                    gemm(
                        blas,
                        (false, true),
                        (v, v, v),
                        (v, v, v),
                        (r, &point.f_vv),
                        (1.0, 0.0),
                        after,
                        &mut vvt,
                    );
                    (Some(qm), Some(vvt))
                }
                _ => (None, None),
            };
            // An absent tile or operator block is passed as a null pointer.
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

impl DeviceContractionSpin {
    /// Copy the points of one spin of a contracted pair and its target doubles.
    /// # Arguments:
    /// - `stream`: Stream of the GPU.
    /// - `points`: Host points of the spin.
    /// - `doubles`: Target doubles grouped by packed hole pair, `(string, a, b)` each.
    /// - `dims`: Occupied and virtual orbital counts, and the number of target strings.
    /// # Returns:
    /// - `Result<DeviceContractionSpin, DriverError>`: The spin on the GPU.
    fn new<T: NOCIScalar>(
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

impl DeviceStringAmplitudes {
    /// Zero amplitudes, the counterpart of `StringAmplitudes::zeros`.
    /// # Arguments:
    /// - `stream`: Stream of the GPU.
    /// - `dims`: Occupied and virtual orbital counts, the number of vectors, and whether doubles
    ///   are kept.
    /// # Returns:
    /// - `Result<DeviceStringAmplitudes, DriverError>`: The amplitudes.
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

    /// Gather the amplitudes of one class from a determinant vector, the counterpart of
    /// `StringAmplitudes::gather`.
    /// # Arguments:
    /// - `kernels`: Kernels and cuBLAS handle.
    /// - `stream`: Stream of the GPU.
    /// - `x`: Determinant vector.
    /// - `class`: Entries of the class.
    /// - `slots`: Slot of each string.
    /// - `dims`: Occupied and virtual orbital counts, the number of vectors, and whether doubles
    ///   are kept.
    /// # Returns:
    /// - `Result<DeviceStringAmplitudes, DriverError>`: The amplitudes.
    fn gather(
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f64>,
        class: &DeviceSourceClass,
        slots: &CudaSlice<DeviceStringSlot>,
        dims: (usize, usize, usize, bool),
    ) -> Result<Self, DriverError> {
        let (_, v, nb, _) = dims;
        let mut out = Self::zeros(stream, dims)?;

        let (n, nbu, vu) = (class.n as u64, nb as u64, v as u64);
        let none = 0u64;
        let mut launch = stream.launch_builder(&kernels.gather);
        launch
            .arg(x)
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
    fn new(
        stream: &Arc<CudaStream>,
        entries: &[(usize, usize, usize)],
    ) -> Result<Self, DriverError> {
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

impl DeviceContractedPair {
    /// Copy a host contracted pair, its points and its source and target layouts.
    /// # Arguments:
    /// - `stream`: Stream of the GPU.
    /// - `pair`: Host contracted pair, with its one-body operator.
    /// - `spin`: Shared determinant-space factorisation.
    /// - `dims`: Number of orbitals and the occupied counts of the ket's alpha and beta strings.
    /// # Returns:
    /// - `Result<DeviceContractedPair, DriverError>`: The pair on the GPU.
    pub(crate) fn new<T: NOCIScalar>(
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
        let targets = target
            .entries
            .iter()
            .flat_map(|e| [e.det as u64, e.a as u64, e.b as u64])
            .collect::<Vec<_>>();

        // Records of seven entries per target string, seeded with the reference fields, which do
        // not depend on the amplitudes.
        let seed = |reference: &(Vec<T>, Vec<T>), at: (usize, usize)| {
            let mut records = vec![0.0; (7 * reference.0.len()).max(1)];
            for (k, (f, s)) in reference.0.iter().zip(&reference.1).enumerate() {
                records[7 * k + at.0] = f.re();
                records[7 * k + at.1] = s.re();
            }
            stream.clone_htod(&records)
        };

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
    /// determinants, the counterpart of `ContractedPair::apply_pair`.
    /// # Arguments:
    /// - `self`: Pair on the GPU.
    /// - `kernels`: Kernels and cuBLAS handle.
    /// - `stream`: Stream of the GPU.
    /// - `vectors`: Source vector `x` and the product `y` being accumulated.
    /// - `lambda`: Overlap shift `\lambda`.
    /// # Returns:
    /// - `Result<(), DriverError>`: Adds the pair's contribution into `y`.
    pub(crate) fn apply_pair(
        &self,
        kernels: &DeviceContractedKernels,
        stream: &Arc<CudaStream>,
        vectors: (&CudaSlice<f64>, &mut CudaSlice<f64>),
        lambda: f64,
    ) -> Result<(), DriverError> {
        let (x, y) = vectors;
        let (alpha, beta) = (&self.alpha, &self.beta);
        let adims = |nb: usize, doubles: bool| (alpha.o, alpha.v, nb, doubles);
        let bdims = |nb: usize, doubles: bool| (beta.o, beta.v, nb, doubles);
        let apply = DeviceContractionPoint::apply;
        let ncol = self.ncol;

        // Class 1, the beta-reference column, and class 2, the alpha-reference row over excited
        // beta strings.
        let c = DeviceStringAmplitudes::gather(
            kernels,
            stream,
            x,
            &self.column,
            &self.source_aslots,
            adims(1, true),
        )?;
        let (fa1, sa1) = apply(alpha, kernels, stream, &c, (true, true))?;
        let c = DeviceStringAmplitudes::gather(
            kernels,
            stream,
            x,
            &self.row,
            &self.source_bslots,
            bdims(1, true),
        )?;
        let (fb2, sb2) = apply(beta, kernels, stream, &c, (true, true))?;

        // Class 3, one column of `D^{11}` per beta single, every column a vector of one batch per
        // spin: the alpha singles of the columns, and each column's beta single with unit amplitude.
        let ones = stream.clone_htod(&[1.0f64])?;
        let unit = DeviceSourceClass {
            det: stream.alloc_zeros((ncol).max(1))?,
            batch: stream.clone_htod(&(0..ncol.max(1) as u64).collect::<Vec<_>>())?,
            id: stream.clone_dtod(&self.columns)?,
            n: ncol,
        };
        let ca = DeviceStringAmplitudes::gather(
            kernels,
            stream,
            x,
            &self.grouped,
            &self.source_aslots,
            adims(ncol, false),
        )?;
        let cb = DeviceStringAmplitudes::gather(
            kernels,
            stream,
            &ones,
            &unit,
            &self.source_bslots,
            bdims(ncol, false),
        )?;
        // Without single-single sources the batch is empty and every class-3 output is zero.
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

        // Beta-reference targets: alpha applies of `D^{11} w^S` and `D^{11} w^F`.
        let weighted = |w: &CudaSlice<f64>| -> Result<DeviceStringAmplitudes, DriverError> {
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
        // `S^\alpha D^{11}`.
        let reference_row = |pick: &CudaSlice<f64>| -> Result<DeviceStringAmplitudes, DriverError> {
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

        // Single-single targets: `Y^F = X^F (S^\beta)^T + X^S (F^\beta)^T` and `Y^S = X^S (S^\beta)^T`,
        // with one row per target alpha single and one column per target beta single.
        let (nsa, nsb) = (self.nsa, self.nsb);
        let mut yf = stream.alloc_zeros::<f64>((nsa * nsb).max(1))?;
        let mut ys = stream.alloc_zeros::<f64>((nsa * nsb).max(1))?;
        if ncol > 0 && nsa > 0 && nsb > 0 {
            let rows = |c: &DeviceStringAmplitudes,
                        ids: &CudaSlice<u64>,
                        nsingle: usize,
                        slots: &CudaSlice<DeviceStringSlot>,
                        v: usize|
             -> Result<CudaSlice<f64>, DriverError> {
                // Written in full by the kernel below, so left uninitialised.
                let mut m = unsafe { stream.alloc::<f64>(ncol * nsingle) }?;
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
            let xf = rows(&fa3, &self.aids, nsa, &self.target_aslots, alpha.v)?;
            let xs = rows(&sa3, &self.aids, nsa, &self.target_aslots, alpha.v)?;
            let bf = rows(&fb3, &self.bids, nsb, &self.target_bslots, beta.v)?;
            let bs = rows(&sb3, &self.bids, nsb, &self.target_bslots, beta.v)?;
            let one = (1, [0, 0, 0]);
            let blas = &kernels.blas;
            gemm(
                blas,
                (true, false),
                (nsa, nsb, ncol),
                (nsa, nsb, nsb),
                (&xf, &bs),
                (1.0, 0.0),
                one,
                &mut yf,
            );
            gemm(
                blas,
                (true, false),
                (nsa, nsb, ncol),
                (nsa, nsb, nsb),
                (&xs, &bf),
                (1.0, 1.0),
                one,
                &mut yf,
            );
            gemm(
                blas,
                (true, false),
                (nsa, nsb, ncol),
                (nsa, nsb, nsb),
                (&xs, &bs),
                (1.0, 0.0),
                one,
                &mut ys,
            );
        }

        // Every class at the target strings, seven entries per string: alpha
        // `[F_1, S_1, F_0, S_0, F_{ws}, S_{ws}, S_{wf}]` and beta
        // `[F_0, S_0, F_2, S_2, S_{uf}, F_{us}, S_{us}]`.
        let records = |spin: &DeviceContractionSpin,
                       slots: &CudaSlice<DeviceStringSlot>,
                       seed: &CudaSlice<f64>,
                       fields: [Option<&DeviceStringAmplitudes>; 7]|
         -> Result<CudaSlice<f64>, DriverError> {
            let nstring = spin.nstring;
            let mut out = stream.clone_dtod(seed)?;
            for (field, amplitudes) in fields.iter().enumerate() {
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

        // `Y^Q = F + \lambda S` at every target determinant.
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
        launch.arg(&yf).arg(&ys).arg(&nbu).arg(&lambda).arg(y);
        unsafe { launch.launch(threads(self.ntarget)) }?;

        Ok(())
    }
}
