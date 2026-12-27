// elements/nonorthogonalwicks/gpu/build.rs
//! Construction of the same-spin and different-spin Wick intermediates on a GPU.
//! `SpinPair` chooses the occupied orbital pairs on both backends. All subsequent
//! contractions use the offsets of `assign_offsets` and the scalar type of the host.

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaViewMut, DevicePtr, DriverError, LaunchConfig,
    PushKernelArg,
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
    build::{SameSpinBuild, WicksBuild},
    pairing::{SpinBranch, SpinPair},
    shared::{BranchFactors, update_fock_branches},
    types::{DiffSpinMeta, DiffSpinOffset, PairOffset, SameSpinMeta, SameSpinOffset},
};

/// CUDA module shared by initial construction and subsequent Fock updates.
const KERNELS: Fatbins = fatbins!("elements/nonorthogonalwicks/gpu/build");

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
    pub(in crate::elements::nonorthogonalwicks) cache: Option<BranchFactors<DeviceFockFactors<T>>>,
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
    /// AO products for `X` and `Y`, reused for the coefficient transformations.
    work: [CudaSlice<T::Device>; 2],
    /// Column products and their cuBLAS handle.
    columns: DeviceColumns<T>,
    /// Final virtual corrections and tiled transposes of the contraction factors.
    build_cx_xc: CudaFunction,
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

    /// Store `(C_X^\dagger O X_C)^T` in contiguous replacement-column order.
    /// The last product writes directly to the slab with a plain transpose on the partial.
    /// # Arguments:
    /// - `self`: Partial transformation and cuBLAS handle.
    /// - `slab`: Device Wick storage.
    /// - `off`: Offset of the first matrix entry in units of `T`.
    /// - `xc_t`: Transposed right coefficients of this assignment.
    /// # Returns
    /// - `()`: Writes the matrix in `[z,r]` order.
    fn write2t(
        &self,
        slab: &mut CudaSlice<T::Device>,
        off: usize,
        xc_t: &CudaSlice<T::Device>,
    ) {
        let (v, n) = (self.nmo, self.nao);
        self.blas.gemm(
            (false, true),
            ((v, v, n), (n, n, v)),
            (xc_t, &self.partial),
            (T::one(), T::zero()),
            (1, [0; 3]),
            &mut slab.slice_mut(off..off + v * v),
        );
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
                self.write2t(slab, offset(i, j), &right.xc_t);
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

        // The trace contracts `M_{ba} F_{ab}` without conjugating the density.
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
            build_cx_xc: module.load_function("build_cx_xc_device")?,
            write4ijrc: module.load_function("write4ijrc_device")?,
            write_hcol0: module.load_function("write_hcol0_device")?,
        })
    }

    /// Construct `W = C_w \operatorname{diag}(w) C_x^\dagger` and add the exact-zero
    /// projectors to obtain `M^{(0)}=W+{}^{ww}P+{}^{xw}P` and `M^{(1)}={}^{xw}P`.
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

        // The branch has already scaled the ket. Upload the adjoint of the bra
        // so the same matrix product handles real and complex orbitals.
        if o != 0 {
            let scaled = upload_matrix(&self.stream, &branch.scaled)?;
            let bra = upload_matrix(&self.stream, &adjoint(&pair.l_tilde_c_occ))?;
            blas.product::<T>(&scaled, &bra, (n, n, o), &mut m0);
        }

        let Some((ket, bra)) = &branch.projectors else {
            return Ok(vec![m0]);
        };

        // Both projectors share the ket columns of the zero-overlap pairs.
        let ket_adj = upload_matrix(&self.stream, &adjoint(ket))?;
        let bra_adj = upload_matrix(&self.stream, &adjoint(bra))?;
        let ket = upload_matrix(&self.stream, ket)?;
        let mut m1 = self.stream.alloc_zeros(n * n)?;
        let k = branch.m;

        blas.product::<T>(&ket, &bra_adj, (n, n, k), &mut m1);

        // Accumulate `{}^{ww}P` into W in place, then add the transition projector.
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

    /// Form `X_{\text{AO}} = S M^{(m_i)} S` and
    /// `Y_{\text{AO}} = X_{\text{AO}} - \delta_{m_i,0} S`.
    /// In the contraction basis, each matrix becomes
    /// `D = C_{\text{row}}^\dagger D_{\text{AO}} C_{\text{col}}` for `D = X,Y`.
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

        // Apply both AO overlaps once. The rectangular column buffer holds
        // the subsequent partial transformation into the contraction row basis.
        blas.product::<T>(&self.s, m, (n, n, n), partial);
        blas.product::<T>(partial, &self.s, (n, n, n), x);

        // Store X first. Its AO buffer can then be reused for Y.
        for (ao, mo) in [(off.xrdm[mi], off.x[mi]), (off.yrdm[mi], off.y[mi])] {
            if ao == off.yrdm[mi] {
                if mi == 1 {
                    // X and Y coincide in both bases for the projector.
                    let (before, mut after) = slab.split_at_mut(mo);
                    write2(&mut after, 0, &before.slice(off.x[mi]..off.x[mi] + v * v))?;
                    write2(&mut slab.as_view_mut(), ao, x)?;
                    break;
                }
                blas.axpy(-T::one(), &self.s, x, n * n);
            }

            // Preserve the AO block for densities before transforming into the orbital basis.
            write2(&mut slab.as_view_mut(), ao, x)?;

            let partial = &mut self.columns.partial;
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
    /// - `nocc`: Number of occupied orbitals.
    /// - `densities`: AO contractions for the active assignments.
    /// - `output`: Final contraction offsets and slab, absent on a peer's first Fock update.
    /// # Returns
    /// - `Vec<DeviceFockFactors<T>>`: Factors in assignment order.
    /// # Errors
    /// - If a device allocation, transfer or kernel launch fails.
    fn build_cx_xc(
        &mut self,
        pair: &SpinPair<T>,
        nocc: usize,
        densities: &[CudaSlice<T::Device>],
        mut output: Option<(&SameSpinOffset, &mut CudaSlice<T::Device>)>,
    ) -> Result<Vec<DeviceFockFactors<T>>, DriverError> {
        let (n, v) = (self.columns.nao, self.columns.nmo);

        // The bra is conjugated once before upload. Multiplying on the left
        // produces the adjoint of the CPU's C_X without an extra transpose.
        let row = upload_matrix(&self.stream, &adjoint(&pair.rowc))?;
        let col = upload_matrix(&self.stream, &pair.colc)?;
        let mut factors = Vec::with_capacity(densities.len());

        for (mi, density) in densities.iter().enumerate() {
            if let Some((off, slab)) = &mut output {
                self.construct_xy(density, (&row, &col), mi, off, slab)?;
            }

            // S is Hermitian. Both products select just the orbital columns
            // that enter the contraction determinant.
            let blas = &self.columns.blas;
            let tmp = &mut self.work[0];
            let partial = &mut self.columns.partial;
            let mut cx_adj = self.stream.alloc_zeros(n * v)?;

            // The same rectangular buffer holds the left partial and then X_C.
            blas.product::<T>(&row, &self.s, (v, n, n), partial);
            blas.product::<T>(partial, density, (v, n, n), &mut cx_adj);
            blas.product::<T>(density, &self.s, (n, n, n), tmp);
            blas.product::<T>(tmp, &col, (n, v, n), partial);

            // Correct both sets of virtuals while transposing M and X_C. The
            // bra virtuals occupy the first v - nocc rows of the adjoint.
            let mut mt = self.stream.alloc_zeros(n * n)?;
            let mut xc_t = self.stream.alloc_zeros(n * v)?;
            let first = if mi == 0 { nocc as u32 } else { v as u32 };
            let (rows, cols) = (n as u32, v as u32);
            let config = LaunchConfig {
                grid_dim: (rows.max(cols).div_ceil(WARP), rows.div_ceil(WARP), 2),
                block_dim: (WARP, 8, 1),
                shared_mem_bytes: 0,
            };

            // One grid plane stores `M^T` for traces. The other stores `X_C^T` for
            // column contractions and applies both corrections while the tile is resident.
            let mut args = self.stream.launch_builder(&self.build_cx_xc);
            args.arg(density)
                .arg(&row)
                .arg(&col)
                .arg(&rows)
                .arg(&cols)
                .arg(&first)
                .arg(&*partial)
                .arg(&mut cx_adj)
                .arg(&mut mt)
                .arg(&mut xc_t);

            // SAFETY: each plane checks the bounds of its own matrix and writes
            // to a distinct transpose. All later reads use this same stream.
            unsafe {
                args.launch(config)?;
            }

            factors.push(DeviceFockFactors { mt, cx_adj, xc_t });
        }

        Ok(factors)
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
            cache: keep_factors.then(BranchFactors::new),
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

        // Tile the two composite indices `(r,c)` and `(i,j)` of the integral transform.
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
    type Spin = SameSpinBuild<DeviceFockFactors<T>, CudaSlice<T::Device>>;
    type Error = DriverError;

    /// Build the same-spin one- and two-body intermediates for one Löwdin branch.
    /// The fundamental contractions `X^{(m_i)}` and `Y^{(m_i)}` use `m_i = 0` and, when
    /// `m > 0`, also `m_i = 1`. The one-body columns use the core Hamiltonian, while
    /// the same-spin two-body columns use `J^{(m_k)} - K^{(m_k)}`. The evaluator reads
    /// only two-column tensors `\mathcal J` with `m_1 + m_2 + m_3 + m_4 \leq m`.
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
        // The same factors enter the Hamiltonian and every later Fock update.
        let densities = self.contractions.construct_m(pair, branch)?;
        let factors = self.contractions.build_cx_xc(
            pair,
            branch.scaled.ncols(),
            &densities,
            Some((off, &mut self.slab)),
        )?;

        let c = &mut self.contractions.columns;
        let f0h = c.construct_f_scalar(&self.h, &factors, off.fh, &mut self.slab);

        // Keep `J` for the opposite spin. Only the same-spin terms require exchange.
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
                    &factors[l].xc_t,
                ],
                &mut self.direct,
            )?;

            // Exchange the middle factors to form `K_{ricj}` before subtracting it from `D_{rcij}`.
            self.eri.eri_ao2mo_hermitian_into_device(
                [
                    &factors[i].cx_adj,
                    &factors[k].cx_adj,
                    &factors[j].xc_t,
                    &factors[l].xc_t,
                ],
                &mut self.exchange,
            )?;

            self.write4ijrc(at)?;
        }

        let meta = SameSpinMeta::new(pair, branch, f0h, v0);
        Ok((meta, SameSpinBuild { factors, coulomb }))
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
        aa: &Self::Spin,
        bb: &Self::Spin,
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
                [&a[i].cx_adj, &a[k].xc_t, &b[j].cx_adj, &b[l].xc_t],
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

/// Copy a contiguous matrix into the tensor slab without changing its row-major ordering.
/// # Arguments:
/// - `slab`: Writable part of the device slab.
/// - `off`: Offset of the first matrix entry in units of `T`.
/// - `a`: Matrix to copy, either a work buffer or another slab region.
/// # Returns
/// - `()`: Writes the matrix into the tensor slab.
/// # Errors
/// - If the device copy fails.
fn write2<T>(
    slab: &mut CudaViewMut<'_, T>,
    off: usize,
    a: &impl DevicePtr<T>,
) -> Result<(), DriverError> {
    a.stream()
        .memcpy_dtod(a, &mut slab.slice_mut(off..off + a.len()))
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

        // Only the Fock operators depend on the current root.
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
                let densities = c.construct_m(pair, branch)?;
                c.build_cx_xc(pair, branch.scaled.ncols(), &densities, None)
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
