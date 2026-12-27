// elements/nonorthogonalwicks/gpu/build.rs
//! Construction of the same-spin and different-spin Wick intermediates on a GPU.
//! `SpinPair` chooses the occupied orbital pairs on both backends. All subsequent
//! contractions use the offsets of `assign_offsets` and the scalar type of the host.

// Standard library imports.
use std::collections::HashMap;
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use ndarray::Array2;

// Crate-root imports.
use crate::determinant::ParentDeterminant;
use crate::gpu::{Blas, Device, Fatbins, WARP, download_into, fatbins, upload_matrix};
use crate::maths::{adjoint, eri::DeviceERIs, real2_as};
use crate::{AoData, NOCIScalar};

// Parent/sibling imports.
use super::super::{
    WicksShared,
    build::WicksBuild,
    pairing::{SpinBranch, SpinPair},
    shared::update_fock_branches,
    types::{DiffSpinMeta, DiffSpinOffset, PairOffset, SameSpinMeta, SameSpinOffset},
};

/// CUDA module shared by initial construction and subsequent Fock updates.
const KERNELS: Fatbins = fatbins!("elements/nonorthogonalwicks/gpu/build");

/// Root-independent factors indexed by the first Fock column of each branch.
type DeviceCache<T> = HashMap<usize, Vec<DeviceFockFactors<T>>>;

/// One- and two-electron integrals, work arrays and final evaluator storage.
pub(in crate::elements::nonorthogonalwicks) struct DeviceWicksBuild<T: NOCIScalar> {
    /// Orbital transformations and their reusable workspace.
    contractions: DeviceContractions<T>,
    /// AO core Hamiltonian.
    h: CudaSlice<T::Device>,
    /// AO integrals and workspace for the four-index transformations.
    eri: DeviceERIs<T>,
    /// Direct term in `[r,c,i,j]` order.
    direct: CudaSlice<T::Device>,
    /// Exchange term in `[r,i,c,j]` order.
    exchange: CudaSlice<T::Device>,
    /// Final scalar-independent matrices and tensors at their evaluator offsets.
    pub(in crate::elements::nonorthogonalwicks) slab: CudaSlice<T::Device>,
    /// Selected NOCI retains factors for subsequent roots and iterations.
    pub(in crate::elements::nonorthogonalwicks) cache: Option<DeviceCache<T>>,
}

/// Matrix products common to core, Coulomb, exchange and generalised Fock columns.
struct DeviceColumns<T: NOCIScalar> {
    /// cuBLAS handle on the same stream as the integral transformations.
    blas: Blas,
    /// AO dimension of each operator.
    nao: usize,
    /// MO dimension of a column matrix.
    nmo: usize,
    /// Partial transformation `C_X^\dagger O` shared by both right assignments.
    partial: CudaSlice<T::Device>,
}

/// Workspace for the initial spin contractions or a rank inheriting a host slab.
struct DeviceContractions<T: NOCIScalar> {
    /// All kernels and transfers are ordered on this stream.
    stream: Arc<CudaStream>,
    /// AO overlap matrix in the chemistry scalar type.
    s: CudaSlice<T::Device>,
    /// Reused for `S M` and the AO contraction `S M S`.
    work: [CudaSlice<T::Device>; 2],
    /// Column products and their cuBLAS handle.
    columns: DeviceColumns<T>,
    /// Tiled layout conversion with the virtual-orbital subtraction.
    store_factors: CudaFunction,
    /// Antisymmetrisation into the final same-spin layout.
    write4ijrc: CudaFunction,
    /// Combined Hamiltonian columns for pairs without zero overlaps.
    write_hcol0: CudaFunction,
}

/// Root-independent factors in the orientations consumed by the device products.
pub(in crate::elements::nonorthogonalwicks) struct DeviceFockFactors<T: NOCIScalar> {
    /// `M^T` for the unconjugated trace `\operatorname{Tr}(M O)`.
    mt: CudaSlice<T::Device>,
    /// Adjoint of the CPU coefficient matrix `C_X`, including the bra conjugation.
    cx_adj: CudaSlice<T::Device>,
    /// Plain transpose of the ket coefficient matrix `X_C`.
    xc_t: CudaSlice<T::Device>,
}

/// Contractions used during the integral transformations of one corner.
struct DeviceFundamentals<T: NOCIScalar> {
    /// AO contractions `M^{(m_i)}` for Coulomb and exchange.
    m: Vec<CudaSlice<T::Device>>,
    /// Untransposed right coefficients for the fourth integral index.
    xc: Vec<CudaSlice<T::Device>>,
    /// Reusable factors in active assignment order.
    factors: Vec<DeviceFockFactors<T>>,
}

/// Same-spin contributions still needed by the mixed-spin build.
pub(in crate::elements::nonorthogonalwicks) struct DeviceSameSpinBuild<T: NOCIScalar> {
    /// Coefficients of the fourth integral index.
    xc: Vec<CudaSlice<T::Device>>,
    /// Static factors shared with the Fock update.
    factors: Vec<DeviceFockFactors<T>>,
    /// Coulomb matrices retained before subtracting exchange.
    coulomb: Vec<CudaSlice<T::Device>>,
}

impl<T: NOCIScalar> DeviceColumns<T> {
    /// Reserve one partial transformation for every operator and branch on this stream.
    /// # Arguments:
    /// - `stream`: Stream of the Wick evaluator.
    /// - `nao`, `nmo`: AO and MO dimensions.
    /// # Returns
    /// - `Self`: Column workspace.
    /// # Errors
    /// - If the partial transformation cannot be allocated.
    fn new(
        stream: &Arc<CudaStream>,
        nao: usize,
        nmo: usize,
    ) -> Result<Self, DriverError> {
        Ok(Self {
            blas: Blas::new(stream),
            nao,
            nmo,
            partial: stream.alloc_zeros(nao * nmo)?,
        })
    }

    /// Form `(C_X^\dagger O X_C)^T` directly in the evaluator layout.
    /// # Arguments:
    /// - `self`: Shared partial transformation and BLAS handle.
    /// - `factors`: Active left and right assignments of this spin branch.
    /// - `op`: AO operator, `J-K` or the opposite-spin `J`.
    /// - `offset`: Slab address for each left and right assignment.
    /// - `slab`: Final Wick storage.
    /// # Returns
    /// - `()`: Writes the active column matrices in `[z,r]` order.
    fn contract_columns(
        &mut self,
        factors: &[DeviceFockFactors<T>],
        op: &CudaSlice<T::Device>,
        offset: impl Fn(usize, usize) -> usize,
        slab: &mut CudaSlice<T::Device>,
    ) {
        let (v, n) = (self.nmo, self.nao);
        for (i, left) in factors.iter().enumerate() {
            // Reuse the left transformation for every right assignment.
            self.blas
                .product::<T>(&left.cx_adj, op, (v, n, n), &mut self.partial);

            for (j, right) in factors.iter().enumerate() {
                let at = offset(i, j);
                self.blas.gemm(
                    (false, true),
                    ((v, v, n), (n, n, v)),
                    (&right.xc_t, &self.partial),
                    (T::one(), T::zero()),
                    (1, [0; 3]),
                    &mut slab.slice_mut(at..at + v * v),
                );
            }
        }
    }

    /// Form the traces `\operatorname{Tr}(M O)` and one-column contractions of `O`.
    /// # Arguments:
    /// - `self`: Workspace for the column products.
    /// - `f`: AO core Hamiltonian or generalised Fock operator.
    /// - `factors`: Active factors of the current spin branch.
    /// - `off`: Destination offsets by assignment.
    /// - `slab`: Device Wick storage.
    /// # Returns
    /// - `[T; 2]`: Scalar terms in assignment order.
    fn construct_f_scalar(
        &mut self,
        f: &CudaSlice<T::Device>,
        factors: &[DeviceFockFactors<T>],
        off: [[usize; 2]; 2],
        slab: &mut CudaSlice<T::Device>,
    ) -> [T; 2] {
        self.contract_columns(factors, f, |i, j| off[i][j], slab);

        let mut scalar = [T::zero(); 2];
        for (i, left) in factors.iter().enumerate() {
            scalar[i] = self.blas.dot(&left.mt, f, f.len(), false);
        }
        scalar
    }
}

impl<T: NOCIScalar> DeviceContractions<T> {
    /// Load the AO overlap and kernels shared by all branches.
    /// # Arguments:
    /// - `device`: GPU selected by this rank.
    /// - `s`: AO overlap.
    /// - `nmo`: Number of molecular orbitals.
    /// # Returns
    /// - `Self`: Contractions in the chemistry scalar.
    /// # Errors
    /// - If loading the kernels or copying the overlap fails.
    fn new(
        device: &Device,
        s: &Array2<f64>,
        nmo: usize,
    ) -> Result<Self, DriverError> {
        let stream = device.stream.clone();
        let module = device.load(KERNELS.select::<T, T>())?;
        let n = s.nrows();

        // Products sharing the stream can reuse these two buffers across all pairs.
        Ok(Self {
            columns: DeviceColumns::new(&stream, n, nmo)?,
            s: upload_matrix(&stream, &real2_as::<T>(s))?,
            work: [stream.alloc_zeros(n * n)?, stream.alloc_zeros(n * n)?],
            stream,
            store_factors: module.load_function("store_factors_device")?,
            write4ijrc: module.load_function("write4ijrc_device")?,
            write_hcol0: module.load_function("write_hcol0_device")?,
        })
    }

    /// Construct `W` and any exact-zero projectors with the same products as the CPU.
    /// # Arguments:
    /// - `self`: Stream, overlap and matrix workspace.
    /// - `pair`: Paired occupied orbitals.
    /// - `branch`: Weighted ket and optional zero-pair coefficients.
    /// # Returns
    /// - `Vec<CudaSlice>`: Active AO contractions in assignment order.
    /// # Errors
    /// - If uploading orbitals or allocating an AO contraction fails.
    fn construct_m(
        &self,
        pair: &SpinPair<T>,
        branch: &SpinBranch<T>,
    ) -> Result<Vec<CudaSlice<T::Device>>, DriverError> {
        let n = self.columns.nao;
        let o = branch.scaled.ncols();
        let blas = &self.columns.blas;
        let mut m0 = self.stream.alloc_zeros(n * n)?;

        // Scale before upload. The ordinary contraction is a single GEMM, including
        // for complex orbitals where the bra must be conjugated.
        if o != 0 {
            let scaled = upload_matrix(&self.stream, &branch.scaled)?;
            let bra = upload_matrix(&self.stream, &adjoint(&pair.l_tilde_c_occ))?;
            blas.product::<T>(&scaled, &bra, (n, n, o), &mut m0);
        }

        let Some((ket, bra)) = &branch.projectors else {
            return Ok(vec![m0]);
        };

        // Accumulate the ket projector into W and retain the transition projector as M1.
        let ket_adj = upload_matrix(&self.stream, &adjoint(ket))?;
        let bra_adj = upload_matrix(&self.stream, &adjoint(bra))?;
        let ket = upload_matrix(&self.stream, ket)?;
        let mut m1 = self.stream.alloc_zeros(n * n)?;
        let k = branch.m;

        blas.product::<T>(&ket, &bra_adj, (n, n, k), &mut m1);
        blas.gemm(
            (false, false),
            ((n, n, k), (k, n, n)),
            (&ket, &ket_adj),
            (T::one(), T::one()),
            (1, [0; 3]),
            &mut m0,
        );
        blas.axpy(T::one(), &m1, &mut m0, n * n);
        Ok(vec![m0, m1])
    }

    /// Store `X=S M S` and `Y=X-\delta_{m_i,0} S` in both bases.
    /// # Arguments:
    /// - `self`: Reusable AO product buffers.
    /// - `m`: AO fundamental contraction.
    /// - `orbitals`: Adjoint row and ordinary column coefficients.
    /// - `mi`: Zero-overlap assignment.
    /// - `off`: Contraction offsets.
    /// - `slab`: Final device storage.
    /// # Returns
    /// - `()`: Stores the AO and MO contractions.
    /// # Errors
    /// - If a device copy fails.
    fn construct_xy(
        &mut self,
        m: &CudaSlice<T::Device>,
        orbitals: (&CudaSlice<T::Device>, &CudaSlice<T::Device>),
        mi: usize,
        off: &SameSpinOffset,
        slab: &mut CudaSlice<T::Device>,
    ) -> Result<(), DriverError> {
        let (n, v) = (self.columns.nao, self.columns.nmo);
        let blas = &self.columns.blas;
        let [partial, x] = &mut self.work;

        // Apply both AO overlaps once. The first work buffer then becomes
        // the partial transformation into the contraction row basis.
        blas.product::<T>(&self.s, m, (n, n, n), partial);
        blas.product::<T>(partial, &self.s, (n, n, n), x);

        for (ao, mo) in [(off.xrdm[mi], off.x[mi]), (off.yrdm[mi], off.y[mi])] {
            if ao == off.yrdm[mi] {
                if mi == 1 {
                    // X and Y coincide in both bases for the projector.
                    let (before, mut after) = slab.split_at_mut(mo);
                    self.stream.memcpy_dtod(
                        &before.slice(off.x[mi]..off.x[mi] + v * v),
                        &mut after.slice_mut(..v * v),
                    )?;
                    self.stream
                        .memcpy_dtod(x, &mut slab.slice_mut(ao..ao + n * n))?;
                    break;
                }
                blas.axpy(-T::one(), &self.s, x, n * n);
            }

            self.stream
                .memcpy_dtod(x, &mut slab.slice_mut(ao..ao + n * n))?;
            blas.product::<T>(orbitals.0, x, (v, n, n), partial);
            blas.product::<T>(
                partial,
                orbitals.1,
                (v, v, n),
                &mut slab.slice_mut(mo..mo + v * v),
            );
        }
        Ok(())
    }

    /// Form `C_X^\dagger=C_{\text{row}}^\dagger S M` and `X_C=M S C_{\text{col}}`.
    /// # Arguments:
    /// - `self`: AO overlap, reusable products and layout kernel.
    /// - `pair`: Orbitals of the ordered spin pair.
    /// - `branch`: Weights of one near-zero corner.
    /// - `output`: Final contraction offsets and slab, absent on a peer's first Fock update.
    /// # Returns
    /// - `DeviceFundamentals`: Active AO contractions and transformed coefficients.
    /// # Errors
    /// - If a device allocation, transfer or kernel launch fails.
    fn build_cx_xc(
        &mut self,
        pair: &SpinPair<T>,
        branch: &SpinBranch<T>,
        mut output: Option<(&SameSpinOffset, &mut CudaSlice<T::Device>)>,
    ) -> Result<DeviceFundamentals<T>, DriverError> {
        let (n, v) = (self.columns.nao, self.columns.nmo);
        let nocc = branch.scaled.ncols();
        let m = self.construct_m(pair, branch)?;

        // The bra is conjugated once before upload. Multiplying on the left
        // produces the adjoint of the CPU's C_X without an extra transpose.
        let row = upload_matrix(&self.stream, &adjoint(&pair.rowc))?;
        let col = upload_matrix(&self.stream, &pair.colc)?;
        let mut xc = Vec::with_capacity(m.len());
        let mut factors = Vec::with_capacity(m.len());

        for (mi, density) in m.iter().enumerate() {
            if let Some((off, slab)) = &mut output {
                self.construct_xy(density, (&row, &col), mi, off, slab)?;
            }

            // S is Hermitian. Both products select just the orbital columns
            // that enter the contraction determinant.
            let blas = &self.columns.blas;
            let tmp = &mut self.work[0];
            let mut cx_adj = self.stream.alloc_zeros(n * v)?;
            let mut right = self.stream.alloc_zeros(n * v)?;

            blas.product::<T>(&row, &self.s, (v, n, n), tmp);
            blas.product::<T>(tmp, density, (v, n, n), &mut cx_adj);
            blas.product::<T>(density, &self.s, (n, n, n), tmp);
            blas.product::<T>(tmp, &col, (n, v, n), &mut right);

            // The bra virtuals occupy contiguous rows after conjugate transpose.
            // The ket virtuals are strided and are corrected during the tiled store.
            if mi == 0 && nocc < v {
                blas.axpy(-T::one(), &row, &mut cx_adj, (v - nocc) * n);
            }

            let mut mt = self.stream.alloc_zeros(n * n)?;
            let mut xc_t = self.stream.alloc_zeros(n * v)?;
            let first = if mi == 0 { nocc as u32 } else { v as u32 };
            let (rows, cols) = (n as u32, v as u32);
            let config = LaunchConfig {
                grid_dim: (rows.max(cols).div_ceil(WARP), rows.div_ceil(WARP), 2),
                block_dim: (WARP, 8, 1),
                shared_mem_bytes: 0,
            };

            let mut args = self.stream.launch_builder(&self.store_factors);
            args.arg(density)
                .arg(&col)
                .arg(&rows)
                .arg(&cols)
                .arg(&first)
                .arg(&mut right)
                .arg(&mut mt)
                .arg(&mut xc_t);

            // SAFETY: each plane checks the bounds of its own matrix and writes
            // to a distinct transpose. All later reads use this same stream.
            unsafe {
                args.launch(config)?;
            }

            xc.push(right);
            factors.push(DeviceFockFactors { mt, cx_adj, xc_t });
        }

        Ok(DeviceFundamentals { m, xc, factors })
    }
}

impl<T: NOCIScalar> DeviceWicksBuild<T> {
    /// Reserve the integral transforms and evaluator storage once for all reference pairs.
    /// # Arguments:
    /// - `ao`: AO integrals.
    /// - `nmo`: Number of molecular orbitals.
    /// - `len`: Number of chemistry scalars in the slab.
    /// - `keep_factors`: Retain root-independent factors for selected NOCI.
    /// # Returns
    /// - `Self`: Device integrals and storage for the ordered pairs.
    /// # Errors
    /// - If a device allocation, module load or transfer fails.
    pub(in crate::elements::nonorthogonalwicks) fn new(
        ao: &AoData,
        nmo: usize,
        len: usize,
        keep_factors: bool,
    ) -> Result<Self, DriverError> {
        let eri = DeviceERIs::new(&ao.eri_coul, nmo)?;
        let contractions = DeviceContractions::<T>::new(&eri.device, &ao.s, nmo)?;
        let stream = &contractions.stream;
        Ok(Self {
            h: upload_matrix(stream, &real2_as::<T>(&ao.h))?,
            // SAFETY: each transform overwrites the complete output before use.
            direct: unsafe { stream.alloc(nmo.pow(4))? },
            exchange: unsafe { stream.alloc(nmo.pow(4))? },
            slab: stream.alloc_zeros(len)?,
            cache: keep_factors.then(HashMap::new),
            contractions,
            eri,
        })
    }

    /// Antisymmetrise and permute `\mathcal J` in one tiled kernel.
    /// # Arguments:
    /// - `self`: Both transformed tensors and the evaluator slab.
    /// - `offset`: Same-spin slot in the common layout.
    /// # Returns
    /// - `()`: Writes `D_{rcij}-K_{ricj}` in `[i,j,r,c]` order.
    /// # Errors
    /// - If the kernel launch fails.
    fn write4ijrc(
        &mut self,
        offset: usize,
    ) -> Result<(), DriverError> {
        let n = self.contractions.columns.nmo;
        let mut out = self.slab.slice_mut(offset..offset + n.pow(4));

        let tiles = ((n * n) as u32).div_ceil(WARP);
        let config = LaunchConfig {
            grid_dim: (tiles, tiles, 1),
            block_dim: (WARP, 8, 1),
            shared_mem_bytes: 0,
        };

        let n = n as u64;
        let mut args = self
            .contractions
            .stream
            .launch_builder(&self.contractions.write4ijrc);
        args.arg(&self.direct)
            .arg(&self.exchange)
            .arg(&n)
            .arg(&mut out);

        // SAFETY: both composite indices are bounded by n^2 in the kernel.
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }
}

impl<T: NOCIScalar> WicksBuild<T> for DeviceWicksBuild<T> {
    type Spin = DeviceSameSpinBuild<T>;
    type Error = DriverError;

    /// Form and store all same-spin intermediates for a branch.
    /// # Arguments:
    /// - `self`: AO integrals, scratch and destination.
    /// - `pair`: Shared Löwdin pairing.
    /// - `branch`: Weights and reduced overlap of this corner.
    /// - `off`: Same-spin offsets.
    /// # Returns
    /// - Scalar metadata and the factors reused by the mixed-spin build.
    /// # Errors
    /// - If a device operation fails.
    fn write_same_spin(
        &mut self,
        pair: &SpinPair<T>,
        branch: &SpinBranch<T>,
        off: &SameSpinOffset,
    ) -> Result<(SameSpinMeta<T>, Self::Spin), DriverError> {
        let DeviceFundamentals {
            m: densities,
            xc,
            factors,
        } = self
            .contractions
            .build_cx_xc(pair, branch, Some((off, &mut self.slab)))?;
        let c = &mut self.contractions.columns;
        let f0h = c.construct_f_scalar(&self.h, &factors, off.fh, &mut self.slab);

        // Keep J for the opposite spin. Only the same-spin operator contains exchange.
        let m = branch.m;
        let mut coulomb = Vec::with_capacity(factors.len());
        let mut v0 = [T::zero(); 3];
        for (k, density) in densities.iter().enumerate() {
            let j = self.eri.build_j_coulomb_device(density)?;
            let mut jk = self.eri.build_k_exchange_device(density)?;
            c.blas.scal(-T::one(), &mut jk, c.nao * c.nao);
            c.blas.axpy(T::one(), &j, &mut jk, c.nao * c.nao);
            coulomb.push(j);

            // Interchanging the two pairs leaves the scalar unchanged.
            for (i, left) in factors.iter().enumerate() {
                if i >= k && i + k <= m {
                    v0[i + k] = c.blas.dot(&left.mt, &jk, jk.len(), false);
                }
            }

            c.contract_columns(&factors, &jk, |i, j| off.v[i][j][k], &mut self.slab);
        }

        // Transform exactly the rank-four tensors allocated in the common layout.
        for (at, (i, j, k, l)) in off.j_blocks() {
            // `C_X^\dagger` and `X_C^T` already contain exactly the conjugations
            // required by the direct term and the exchanged second and third indices.
            self.eri.eri_ao2mo_hermitian_into_device(
                [
                    &factors[i].cx_adj,
                    &factors[j].xc_t,
                    &factors[k].cx_adj,
                    &xc[l],
                ],
                &mut self.direct,
            )?;
            self.eri.eri_ao2mo_hermitian_into_device(
                [
                    &factors[i].cx_adj,
                    &factors[k].cx_adj,
                    &factors[j].xc_t,
                    &xc[l],
                ],
                &mut self.exchange,
            )?;

            self.write4ijrc(at)?;
        }

        let meta = SameSpinMeta::new(pair, branch, f0h, v0);
        Ok((
            meta,
            DeviceSameSpinBuild {
                xc,
                factors,
                coulomb,
            },
        ))
    }

    /// Form the different-spin scalar, one-column and two-column terms.
    /// # Arguments:
    /// - `self`: Device integrals and storage.
    /// - `aa`, `bb`: Same-spin factors and Coulomb contractions of this combination.
    /// - `off`: Mixed-spin offsets.
    /// # Returns
    /// - `DiffSpinMeta`: Reference contributions of both spin orders.
    /// # Errors
    /// - If a device operation fails.
    fn write_diff_spin(
        &mut self,
        aa: &DeviceSameSpinBuild<T>,
        bb: &DeviceSameSpinBuild<T>,
        off: &DiffSpinOffset,
    ) -> Result<DiffSpinMeta<T>, DriverError> {
        let c = &mut self.contractions.columns;
        let (a, b) = (&aa.factors, &bb.factors);

        // Unconjugated traces of each spin density with the other Coulomb matrix.
        let mut vab0 = [[T::zero(); 2]; 2];
        let mut vba0 = [[T::zero(); 2]; 2];
        for (i, ai) in a.iter().enumerate() {
            for (j, bj) in b.iter().enumerate() {
                vab0[i][j] = c.blas.dot(&bj.mt, &aa.coulomb[i], bj.mt.len(), false);
                vba0[j][i] = c.blas.dot(&ai.mt, &bb.coulomb[j], ai.mt.len(), false);
            }
        }

        // The active assignment counts of the two spins are independent.
        for (j, op) in bb.coulomb.iter().enumerate() {
            c.contract_columns(a, op, |i, k| off.vab[i][j][k], &mut self.slab);
        }
        for (i, op) in aa.coulomb.iter().enumerate() {
            c.contract_columns(b, op, |j, k| off.vba[j][i][k], &mut self.slab);
        }

        // Different spins have no exchange. The last GEMM therefore writes the
        // final [r,c,i,j] layout directly into the reachable two-column slots.
        for (at, (i, k, j, l)) in off.iiab_blocks() {
            self.eri.eri_ao2mo_hermitian_into_device(
                [&a[i].cx_adj, &a[k].xc_t, &b[j].cx_adj, &bb.xc[l]],
                &mut self.slab.slice_mut(at..at + c.nmo.pow(4)),
            )?;
        }

        Ok(DiffSpinMeta {
            nmo: c.nmo,
            vab0,
            vba0,
        })
    }

    /// Combine the three one-column contributions for pairs with `m_\alpha=m_\beta=0`.
    /// # Arguments:
    /// - `self`: Evaluator storage.
    /// - `off`: Offsets of this branch combination.
    /// # Returns
    /// - `()`: Writes both combined columns when allocated.
    /// # Errors
    /// - If the kernel launch fails.
    fn write_hcol0(
        &mut self,
        off: &PairOffset,
    ) -> Result<(), DriverError> {
        // Both spin results are adjacent by construction in assign_offsets.
        let len = self.contractions.columns.nmo.pow(2) as u32;
        let ha = off.aa.fh[0][0] as u64;
        let va = off.aa.v[0][0][0] as u64;
        let ab = off.ab.vab[0][0][0] as u64;
        let hb = off.bb.fh[0][0] as u64;
        let vb = off.bb.v[0][0][0] as u64;
        let ba = off.ab.vba[0][0][0] as u64;
        let out = off.aa.hcol0 as u64;

        let mut args = self
            .contractions
            .stream
            .launch_builder(&self.contractions.write_hcol0);
        args.arg(&mut self.slab)
            .arg(&ha)
            .arg(&va)
            .arg(&ab)
            .arg(&hb)
            .arg(&vb)
            .arg(&ba)
            .arg(&out)
            .arg(&len);

        // SAFETY: every input and both consecutive output blocks contain len entries.
        unsafe {
            args.launch(LaunchConfig::for_num_elems(len))?;
        }
        Ok(())
    }

    /// Retain root-independent factors after the mixed-spin contractions.
    /// # Arguments:
    /// - `self`: Optional device cache.
    /// - `at`: First Fock column of this branch.
    /// - `spin`: Completed spin contractions.
    /// # Returns
    /// - `()`: Stores only the factors used again.
    fn cache_factors(
        &mut self,
        at: usize,
        spin: Self::Spin,
    ) {
        if let Some(cache) = &mut self.cache {
            cache.insert(at, spin.factors);
        }
    }
}

/// Update the Fock columns on the device. The host receives the small columns
/// for host consumers, while the original four-index tensors remain resident.
/// # Arguments:
/// - `fa`, `fb`: Root-specific AO Fock matrices.
/// - `parents`: Ordered reference frames.
/// - `s`: AO overlap.
/// - `tol`: Zero-overlap tolerance.
/// - `wicks`: Wick storage and metadata.
/// # Returns
/// - `bool`: Whether the device was exclusively available and updated.
/// # Errors
/// - If copying or building a column fails. The caller repeats the update on the host.
pub(in crate::elements::nonorthogonalwicks) fn update_wicks_fock_device<T: NOCIScalar>(
    fa: &Array2<T>,
    fb: &Array2<T>,
    parents: &[ParentDeterminant<T>],
    s: &Array2<f64>,
    tol: f64,
    wicks: &mut WicksShared<T>,
) -> Result<bool, DriverError> {
    let Some(mut shared) = wicks.view_mut().device.take() else {
        return Ok(false);
    };
    // Keep the device attached even on failure, so the host path can refresh
    // every Fock column or recover a missing tensor before dropping the device.
    let result = (|| {
        let Some(device) = Arc::get_mut(&mut shared) else {
            return Ok(false);
        };
        let nmo = parents[0].ca.ncols();
        let gpu = Device::new()?;
        let stream = &gpu.stream;
        let mut columns = DeviceColumns::<T>::new(stream, s.nrows(), nmo)?;
        let fa = upload_matrix(stream, fa)?;
        let fb = upload_matrix(stream, fb)?;

        // A rank with resident factors needs neither the AO overlap nor the build
        // kernels. A peer that inherited the host slab initialises these once.
        let mut peer = None;
        update_fock_branches(
            &mut wicks.view,
            &mut wicks.factors.gpu,
            parents,
            s,
            tol,
            |pair, branch| {
                if peer.is_none() {
                    peer = Some(DeviceContractions::<T>::new(&gpu, s, nmo)?);
                }
                let c = peer.as_mut().expect("Initialised the peer workspace");
                Ok::<_, DriverError>(c.build_cx_xc(pair, branch, None)?.factors)
            },
            |alpha, u, off, target| {
                let op = if alpha { &fa } else { &fb };
                let f0 = columns.construct_f_scalar(op, u, off.ff, &mut device.slab);

                // The four consecutive columns belong to this rank's root.
                // Copy them into the private view, leaving the MPI window immutable.
                let at = off.ff[0][0];
                download_into(&device.slab, at, target)?;
                Ok(f0)
            },
        )?;

        device.update_wicks_fock(wicks.view(), false)?;
        Ok(true)
    })();
    wicks.view_mut().device = Some(shared);
    result
}
