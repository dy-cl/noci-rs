// elements/nonorthogonalwicks/build/device.rs
//! Construction of the same-spin and different-spin Wick intermediates on a GPU.
//! `SpinPair` chooses the occupied orbital pairs on both backends. All subsequent
//! contractions use the offsets of `assign_offsets` and the scalar type of the host.

// Standard library imports.
use std::collections::HashMap;
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DriverError, LaunchConfig,
    PushKernelArg,
};
use ndarray::Array2;

// Crate-root imports.
use crate::determinant::ParentDeterminant;
use crate::gpu::{Blas, Device, Fatbins, WARP, fatbins, upload};
use crate::input::Spin;
use crate::maths::{adjoint, eri::DeviceERIs, real2_as};
use crate::{AoData, NOCIScalar};

// Parent/sibling imports.
use super::super::{
    WicksShared,
    pairing::{SAMESPINJBRANCHES, SpinBranch, SpinPair},
    shared::update_fock_branches,
    types::{
        DiffSpinMeta, DiffSpinOffset, PairBranches, PairMeta, PairOffset, SameSpinMeta,
        SameSpinOffset,
    },
};

/// CUDA module shared by initial construction and subsequent Fock updates.
const KERNELS: Fatbins = fatbins!("elements/nonorthogonalwicks/build/device");

/// Root-independent factors indexed by the first Fock column of each branch.
type DeviceCache<T> = HashMap<usize, Vec<DeviceFockFactors<T>>>;

/// Completed tensor slab, scalar metadata and optional factors in the common pair layout.
type DeviceWicksSlab<T> = (
    CudaSlice<<T as NOCIScalar>::Device>,
    Vec<PairMeta<T>>,
    DeviceCache<T>,
);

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
    slab: CudaSlice<T::Device>,
    /// Selected NOCI retains factors for subsequent roots and iterations.
    cache: Option<DeviceCache<T>>,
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
struct DeviceSameSpinBuild<T: NOCIScalar> {
    /// Reduced overlap, phase, orbital counts and reference contractions.
    meta: SameSpinMeta<T>,
    /// Coefficients of the fourth integral index.
    xc: Vec<CudaSlice<T::Device>>,
    /// Static factors shared with the Fock update.
    factors: Vec<DeviceFockFactors<T>>,
    /// Coulomb matrices retained before subtracting exchange.
    coulomb: Vec<CudaSlice<T::Device>>,
}

/// Two spin corners of a single reference-pair combination.
struct DeviceDiffSpinBuild<'a, T: NOCIScalar> {
    /// Alpha contractions for this corner.
    aa: &'a DeviceSameSpinBuild<T>,
    /// Beta contractions for this corner.
    bb: &'a DeviceSameSpinBuild<T>,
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
    /// - `u`: Active left and right assignments of this spin branch.
    /// - `op`: AO operator, `J-K` or the opposite-spin `J`.
    /// - `offset`: Slab address for each left and right assignment.
    /// - `slab`: Final Wick storage.
    /// # Returns
    /// - `()`: Writes the active column matrices in `[z,r]` order.
    fn contract_columns_device(
        &mut self,
        u: &[DeviceFockFactors<T>],
        op: &CudaSlice<T::Device>,
        offset: impl Fn(usize, usize) -> usize,
        slab: &mut CudaSlice<T::Device>,
    ) {
        let (v, n) = (self.nmo, self.nao);
        for (i, left) in u.iter().enumerate() {
            // Reuse the left transformation for every right assignment.
            self.blas.gemm(
                (false, false),
                ((v, n, n), (n, n, n)),
                (&left.cx_adj, op),
                (T::one(), T::zero()),
                (1, [0; 3]),
                &mut self.partial,
            );

            for (j, right) in u.iter().enumerate() {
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
    /// - `u`: Active factors of the current spin branch.
    /// - `off`: Destination offsets by assignment.
    /// - `slab`: Device Wick storage.
    /// # Returns
    /// - `[T; 2]`: Scalar terms in assignment order.
    fn construct_f_scalar_device(
        &mut self,
        f: &CudaSlice<T::Device>,
        u: &[DeviceFockFactors<T>],
        off: [[usize; 2]; 2],
        slab: &mut CudaSlice<T::Device>,
    ) -> [T; 2] {
        self.contract_columns_device(u, f, |i, j| off[i][j], slab);

        let mut scalar = [T::zero(); 2];
        for (i, left) in u.iter().enumerate() {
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
            s: Self::upload_matrix(&stream, &real2_as::<T>(s))?,
            work: [stream.alloc_zeros(n * n)?, stream.alloc_zeros(n * n)?],
            stream,
            store_factors: module.load_function("store_factors_device")?,
            write4ijrc: module.load_function("write4ijrc_device")?,
            write_hcol0: module.load_function("write_hcol0_device")?,
        })
    }

    /// Copy a matrix to the device in row-major order.
    /// # Arguments:
    /// - `stream`: Stream of the Wick build.
    /// - `a`: Host matrix.
    /// # Returns
    /// - `CudaSlice`: Row-major device matrix.
    /// # Errors
    /// - If the upload fails.
    fn upload_matrix(
        stream: &Arc<CudaStream>,
        a: &Array2<T>,
    ) -> Result<CudaSlice<T::Device>, DriverError> {
        upload(
            stream,
            a.as_standard_layout()
                .as_slice()
                .expect("Standard matrix layout"),
        )
    }

    /// Multiply two row-major matrices into a caller-owned buffer.
    /// # Arguments:
    /// - `blas`: Handle on the build stream.
    /// - `a`, `b`: Matrices with shapes `m \times k` and `k \times n`.
    /// - `shape`: Product dimensions `(m,n,k)`.
    /// - `out`: Reusable workspace or final destination.
    /// # Returns
    /// - `()`: Overwrites the product without conjugating either factor.
    fn product(
        blas: &Blas,
        a: &impl DevicePtr<T::Device>,
        b: &impl DevicePtr<T::Device>,
        shape: (usize, usize, usize),
        out: &mut impl DevicePtrMut<T::Device>,
    ) {
        let (_, n, k) = shape;
        blas.gemm(
            (false, false),
            (shape, (k, n, n)),
            (a, b),
            (T::one(), T::zero()),
            (1, [0; 3]),
            out,
        );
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
    fn construct_m_device(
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
            let scaled = Self::upload_matrix(&self.stream, &branch.scaled)?;
            let bra = Self::upload_matrix(&self.stream, &adjoint(&pair.l_tilde_c_occ))?;
            Self::product(blas, &scaled, &bra, (n, n, o), &mut m0);
        }

        let Some((ket, bra)) = &branch.projectors else {
            return Ok(vec![m0]);
        };

        // Accumulate the ket projector into W and retain the transition projector as M1.
        let ket_adj = Self::upload_matrix(&self.stream, &adjoint(ket))?;
        let bra_adj = Self::upload_matrix(&self.stream, &adjoint(bra))?;
        let ket = Self::upload_matrix(&self.stream, ket)?;
        let mut m1 = self.stream.alloc_zeros(n * n)?;
        let k = branch.m;

        Self::product(blas, &ket, &bra_adj, (n, n, k), &mut m1);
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
    fn construct_xy_device(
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
        Self::product(blas, &self.s, m, (n, n, n), partial);
        Self::product(blas, partial, &self.s, (n, n, n), x);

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
            Self::product(blas, orbitals.0, x, (v, n, n), partial);
            Self::product(
                blas,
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
    fn build_cx_xc_device(
        &mut self,
        pair: &SpinPair<T>,
        branch: &SpinBranch<T>,
        mut output: Option<(&SameSpinOffset, &mut CudaSlice<T::Device>)>,
    ) -> Result<DeviceFundamentals<T>, DriverError> {
        let (n, v) = (self.columns.nao, self.columns.nmo);
        let nocc = branch.scaled.ncols();
        let m = self.construct_m_device(pair, branch)?;

        // The bra is conjugated once before upload. Multiplying on the left
        // produces the adjoint of the CPU's C_X without an extra transpose.
        let row = Self::upload_matrix(&self.stream, &adjoint(&pair.rowc))?;
        let col = Self::upload_matrix(&self.stream, &pair.colc)?;
        let mut xc = Vec::with_capacity(m.len());
        let mut factors = Vec::with_capacity(m.len());

        for (mi, density) in m.iter().enumerate() {
            if let Some((off, slab)) = &mut output {
                self.construct_xy_device(density, (&row, &col), mi, off, slab)?;
            }

            // S is Hermitian. Both products select just the orbital columns
            // that enter the contraction determinant.
            let blas = &self.columns.blas;
            let tmp = &mut self.work[0];
            let mut cx_adj = self.stream.alloc_zeros(n * v)?;
            let mut right = self.stream.alloc_zeros(n * v)?;

            Self::product(blas, &row, &self.s, (v, n, n), tmp);
            Self::product(blas, tmp, density, (v, n, n), &mut cx_adj);
            Self::product(blas, density, &self.s, (n, n, n), tmp);
            Self::product(blas, tmp, &col, (n, v, n), &mut right);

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
    /// Allocate the build workspace and form every ordered pair.
    /// # Arguments:
    /// - `ao`: AO integrals.
    /// - `parents`: Parent orbital frames.
    /// - `tol`: Zero-overlap tolerance.
    /// - `layout`: Shared offsets and near-zero branches.
    /// - `len`: Number of chemistry scalars in the slab.
    /// - `rank`: MPI world rank.
    /// - `keep_factors`: Retain the root-independent factors for selected NOCI.
    /// # Returns
    /// - Completed slab, host scalar metadata and retained factors.
    /// # Errors
    /// - If allocation, copying or a CUDA launch fails, the caller can build on the CPU.
    pub(in crate::elements::nonorthogonalwicks) fn build_wicks_pairs_device(
        ao: &AoData,
        parents: &[ParentDeterminant<T>],
        tol: f64,
        layout: (&[PairOffset], &[PairBranches]),
        len: usize,
        rank: i32,
        keep_factors: bool,
    ) -> Result<DeviceWicksSlab<T>, DriverError> {
        let nmo = parents[0].ca.ncols();
        let eri = DeviceERIs::new(&ao.eri_coul, nmo)?;
        let contractions = DeviceContractions::<T>::new(&eri.device, &ao.s, nmo)?;
        let stream = &contractions.stream;
        let mut build = Self {
            h: DeviceContractions::<T>::upload_matrix(stream, &real2_as::<T>(&ao.h))?,
            // SAFETY: each transform overwrites the complete output before use.
            direct: unsafe { stream.alloc(nmo.pow(4))? },
            exchange: unsafe { stream.alloc(nmo.pow(4))? },
            slab: stream.alloc_zeros(len)?,
            cache: keep_factors.then(HashMap::new),
            contractions,
            eri,
        };

        // Publish the slab only after all ordered pairs have completed.
        let mut meta = vec![PairMeta::default(); layout.0.len()];
        for (i, bra) in parents.iter().enumerate() {
            for (j, ket) in parents.iter().enumerate() {
                println!(
                    "Building intermediates for reference pair: {}, {} on world rank {}",
                    i, j, rank
                );
                build.build_wicks_pair_into_device(
                    layout,
                    i * parents.len() + j,
                    &ao.s,
                    (ket, bra),
                    tol,
                    &mut meta,
                )?;
            }
        }
        Ok((build.slab, meta, build.cache.unwrap_or_default()))
    }

    /// Build each spin branch once and then every different-spin combination.
    /// # Arguments:
    /// - `self`: Build workspace and output slab.
    /// - `layout`: Shared offsets and near-zero branches.
    /// - `idx`: Ordered reference pair.
    /// - `s`: AO overlap.
    /// - `parents`: Ket and bra parents.
    /// - `tol`: Zero-overlap tolerance.
    /// - `meta`: Scalar fields of each branch.
    /// # Returns
    /// - `()`: Writes the matrices, tensors and scalar fields of this pair.
    /// # Errors
    /// - If a device operation fails.
    fn build_wicks_pair_into_device(
        &mut self,
        layout: (&[PairOffset], &[PairBranches]),
        idx: usize,
        s: &Array2<f64>,
        parents: (&ParentDeterminant<T>, &ParentDeterminant<T>),
        tol: f64,
        meta: &mut [PairMeta<T>],
    ) -> Result<(), DriverError> {
        let off = layout.0;
        let branches = layout.1[idx];

        // The paired orbitals are independent of the near-zero corner.
        let alpha = SpinPair::new(s, parents.0, parents.1, Spin::Alpha, tol);
        let beta = SpinPair::new(s, parents.0, parents.1, Spin::Beta, tol);
        let mut aa = Vec::with_capacity(branches.na);
        let mut bb = Vec::with_capacity(branches.nb);

        for ia in 0..branches.na {
            let at = &off[branches.index(idx, ia, 0)].aa;
            aa.push(DeviceSameSpinBuild::write_same_spin_device(
                self,
                &alpha,
                alpha.branch(ia),
                at,
            )?);
        }
        for ib in 0..branches.nb {
            let at = &off[branches.index(idx, 0, ib)].bb;
            bb.push(DeviceSameSpinBuild::write_same_spin_device(
                self,
                &beta,
                beta.branch(ib),
                at,
            )?);
        }

        // Mixed-spin columns depend on both corners and cannot be shared.
        for (ia, a) in aa.iter().enumerate() {
            for (ib, b) in bb.iter().enumerate() {
                let k = branches.index(idx, ia, ib);
                let ab = DeviceDiffSpinBuild { aa: a, bb: b }
                    .write_diff_spin_device(self, &off[k].ab)?;

                self.write_hcol0_device(&off[k])?;
                meta[k] = PairMeta {
                    aa: a.meta.clone(),
                    bb: b.meta.clone(),
                    ab,
                };
            }
        }

        // Release the Coulomb and integral work arrays, retaining only the
        // factors used by subsequent root-specific Fock contractions.
        if let Some(cache) = &mut self.cache {
            for (ia, a) in aa.into_iter().enumerate() {
                cache.insert(off[branches.index(idx, ia, 0)].aa.ff[0][0], a.factors);
            }
            for (ib, b) in bb.into_iter().enumerate() {
                cache.insert(off[branches.index(idx, 0, ib)].bb.ff[0][0], b.factors);
            }
        }

        Ok(())
    }

    /// Antisymmetrise and permute `\mathcal J` in one tiled kernel.
    /// # Arguments:
    /// - `self`: Both transformed tensors and the evaluator slab.
    /// - `offset`: Same-spin slot in the common layout.
    /// # Returns
    /// - `()`: Writes `D_{rcij}-K_{ricj}` in `[i,j,r,c]` order.
    /// # Errors
    /// - If the kernel launch fails.
    fn write4ijrc_device(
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

    /// Combine the three one-column contributions for pairs with `m_\alpha=m_\beta=0`.
    /// # Arguments:
    /// - `self`: Evaluator storage.
    /// - `off`: Offsets of this branch combination.
    /// # Returns
    /// - `()`: Writes both combined columns when allocated.
    /// # Errors
    /// - If the kernel launch fails.
    fn write_hcol0_device(
        &mut self,
        off: &PairOffset,
    ) -> Result<(), DriverError> {
        if off.aa.hcol0 == usize::MAX {
            return Ok(());
        }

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
}

impl<T: NOCIScalar> DeviceSameSpinBuild<T> {
    /// Form and store all same-spin intermediates for a branch.
    /// # Arguments:
    /// - `build`: AO integrals, scratch and destination.
    /// - `pair`: Shared Löwdin pairing.
    /// - `branch`: Weights and reduced overlap of this corner.
    /// - `off`: Same-spin offsets.
    /// # Returns
    /// - `Self`: Scalars and the terms reused by the mixed-spin build.
    /// # Errors
    /// - If a device operation fails.
    fn write_same_spin_device(
        build: &mut DeviceWicksBuild<T>,
        pair: &SpinPair<T>,
        branch: SpinBranch<T>,
        off: &SameSpinOffset,
    ) -> Result<Self, DriverError> {
        let DeviceFundamentals {
            m: densities,
            xc,
            factors: u,
        } = build
            .contractions
            .build_cx_xc_device(pair, &branch, Some((off, &mut build.slab)))?;
        let c = &mut build.contractions.columns;
        let f0h = c.construct_f_scalar_device(&build.h, &u, off.fh, &mut build.slab);

        // Keep J for the opposite spin. Only the same-spin operator contains exchange.
        let m = branch.m;
        let mut coulomb = Vec::with_capacity(u.len());
        let mut v0 = [T::zero(); 3];
        for (k, density) in densities.iter().enumerate() {
            let j = build.eri.build_j_coulomb_device(density)?;
            let mut jk = build.eri.build_k_exchange_device(density)?;
            c.blas.scal(-T::one(), &mut jk, c.nao * c.nao);
            c.blas.axpy(T::one(), &j, &mut jk, c.nao * c.nao);
            coulomb.push(j);

            // Interchanging the two pairs leaves the scalar unchanged.
            for (i, left) in u.iter().enumerate() {
                if i >= k && i + k <= m {
                    v0[i + k] = c.blas.dot(&left.mt, &jk, jk.len(), false);
                }
            }

            c.contract_columns_device(&u, &jk, |i, j| off.v[i][j][k], &mut build.slab);
        }

        let meta = SameSpinMeta {
            tilde_s_prod: branch.tilde_s_prod,
            phase: pair.phase,
            m,
            nmo: c.nmo,
            nocc: branch.scaled.ncols(),
            f0h,
            f0f: [T::zero(); 2],
            v0,
        };

        // Only symmetry-unique distributions with enough exact zeros own a slot.
        for (slot, &(i, j, k, l)) in SAMESPINJBRANCHES.iter().enumerate() {
            if off.j[slot] == usize::MAX {
                continue;
            }

            // `C_X^\dagger` and `X_C^T` already contain exactly the conjugations
            // required by the direct term and the exchanged second and third indices.
            build.eri.eri_ao2mo_hermitian_into_device(
                [&u[i].cx_adj, &u[j].xc_t, &u[k].cx_adj, &xc[l]],
                &mut build.direct,
            )?;
            build.eri.eri_ao2mo_hermitian_into_device(
                [&u[i].cx_adj, &u[k].cx_adj, &u[j].xc_t, &xc[l]],
                &mut build.exchange,
            )?;

            build.write4ijrc_device(off.j[slot])?;
        }

        Ok(Self {
            meta,
            xc,
            factors: u,
            coulomb,
        })
    }
}

impl<T: NOCIScalar> DeviceDiffSpinBuild<'_, T> {
    /// Form the different-spin scalar, one-column and two-column terms.
    /// # Arguments:
    /// - `self`: Same-spin contractions of this combination.
    /// - `build`: Device integrals and storage.
    /// - `off`: Mixed-spin offsets.
    /// # Returns
    /// - `DiffSpinMeta`: Reference contributions of both spin orders.
    /// # Errors
    /// - If a device operation fails.
    fn write_diff_spin_device(
        &self,
        build: &mut DeviceWicksBuild<T>,
        off: &DiffSpinOffset,
    ) -> Result<DiffSpinMeta<T>, DriverError> {
        let c = &mut build.contractions.columns;
        let (a, b) = (&self.aa.factors, &self.bb.factors);

        // Unconjugated traces of each spin density with the other Coulomb matrix.
        let mut vab0 = [[T::zero(); 2]; 2];
        let mut vba0 = [[T::zero(); 2]; 2];
        for (i, ai) in a.iter().enumerate() {
            for (j, bj) in b.iter().enumerate() {
                vab0[i][j] = c.blas.dot(&bj.mt, &self.aa.coulomb[i], bj.mt.len(), false);
                vba0[j][i] = c.blas.dot(&ai.mt, &self.bb.coulomb[j], ai.mt.len(), false);
            }
        }

        // The active assignment counts of the two spins are independent.
        for (j, op) in self.bb.coulomb.iter().enumerate() {
            c.contract_columns_device(a, op, |i, k| off.vab[i][j][k], &mut build.slab);
        }
        for (i, op) in self.aa.coulomb.iter().enumerate() {
            c.contract_columns_device(b, op, |j, k| off.vba[j][i][k], &mut build.slab);
        }

        // Different spins have no exchange. The last GEMM therefore writes the
        // final [r,c,i,j] layout directly into the reachable two-column slots.
        for (i, ai) in a.iter().enumerate() {
            for (k, ak) in a.iter().enumerate() {
                for (j, bj) in b.iter().enumerate() {
                    for (l, bl) in self.bb.xc.iter().enumerate() {
                        let at = off.iiab[i][k][j][l];
                        if at == usize::MAX {
                            continue;
                        }

                        build.eri.eri_ao2mo_hermitian_into_device(
                            [&ai.cx_adj, &ak.xc_t, &bj.cx_adj, bl],
                            &mut build.slab.slice_mut(at..at + c.nmo.pow(4)),
                        )?;
                    }
                }
            }
        }

        Ok(DiffSpinMeta {
            nmo: c.nmo,
            vab0,
            vba0,
        })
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
        let fa = DeviceContractions::<T>::upload_matrix(stream, fa)?;
        let fb = DeviceContractions::<T>::upload_matrix(stream, fb)?;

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
                Ok::<_, DriverError>(c.build_cx_xc_device(pair, branch, None)?.factors)
            },
            |alpha, u, off, target| {
                let op = if alpha { &fa } else { &fb };
                let f0 = columns.construct_f_scalar_device(op, u, off.ff, &mut device.slab);

                // The four consecutive columns belong to this rank's root.
                // Copy them into the private view, leaving the MPI window immutable.
                let at = off.ff[0][0];
                let values = stream.clone_dtoh(&device.slab.slice(at..at + target.len()))?;
                for (x, value) in target.iter_mut().zip(values) {
                    *x = T::from_device(value);
                }
                Ok(f0)
            },
        )?;

        device.update_wicks_fock(wicks.view(), false)?;
        Ok(true)
    })();
    wicks.view_mut().device = Some(shared);
    result
}
