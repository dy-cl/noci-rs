// elements/nonorthogonalwicks/build/device.rs
//! Construction of the same-spin and different-spin Wick intermediates on a GPU.
//! `SpinPair` chooses the occupied orbital pairs on both backends. All subsequent
//! contractions use the offsets of `assign_offsets` and the scalar type of the host.

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use ndarray::Array2;

// Crate-root imports.
use crate::determinant::ParentDeterminant;
use crate::gpu::{Blas, Device, Fatbins, fatbins, upload};
use crate::input::Spin;
use crate::maths::{eri::DeviceERIs, real2_as};
use crate::{AoData, NOCIScalar};

// Parent/sibling imports.
use super::super::{
    WicksShared,
    types::{
        DiffSpinMeta, DiffSpinOffset, PairBranches, PairMeta, PairOffset, SameSpinMeta,
        SameSpinOffset,
    },
};
use super::{SAMESPINJBRANCHES, SpinPair};

/// CUDA module shared by initial construction and subsequent Fock updates.
const KERNELS: Fatbins = fatbins!("elements/nonorthogonalwicks/build/device");

/// Completed tensor slab and the associated scalar metadata, in the host pair order.
type DeviceWicksSlab<T> = (CudaSlice<<T as NOCIScalar>::Device>, Vec<PairMeta<T>>);

/// One- and two-electron integrals, work arrays and final evaluator storage.
pub(in crate::elements::nonorthogonalwicks) struct DeviceWicksBuild<T: NOCIScalar> {
    contractions: DeviceContractions<T>,
    h: CudaSlice<T::Device>,
    eri: DeviceERIs<T>,
    direct: CudaSlice<T::Device>,
    exchange: CudaSlice<T::Device>,
    slab: CudaSlice<T::Device>,
}

/// Common contractions of `SameSpinBuild`, `DiffSpinBuild` and the Fock update.
struct DeviceContractions<T: NOCIScalar> {
    stream: Arc<CudaStream>,
    blas: Blas,
    nao: usize,
    nmo: usize,
    s: CudaSlice<T::Device>,
    construct_m: CudaFunction,
    transpose: CudaFunction,
    build_cx_xc: CudaFunction,
    write4ijrc: CudaFunction,
    write_hcol0: CudaFunction,
}

/// Fundamental contractions for one value of `m_i`. Store the left coefficients
/// as `C_X^\dagger`, the right as `X_C` and its ordinary transpose.
struct DeviceFundamentals<T: NOCIScalar> {
    m: CudaSlice<T::Device>,
    mt: CudaSlice<T::Device>,
    cx: CudaSlice<T::Device>,
    xc: CudaSlice<T::Device>,
    xc_t: CudaSlice<T::Device>,
}

/// Reuse the partial transformations and Coulomb contractions in every mixed-spin
/// combination of this same-spin branch, without another SVD or AO contraction.
struct DeviceSameSpinBuild<T: NOCIScalar> {
    meta: SameSpinMeta<T>,
    fundamentals: [DeviceFundamentals<T>; 2],
    j: [CudaSlice<T::Device>; 2],
}

/// The different-spin build borrows both sets of same-spin intermediates.
struct DeviceDiffSpinBuild<'a, T: NOCIScalar> {
    aa: &'a DeviceSameSpinBuild<T>,
    bb: &'a DeviceSameSpinBuild<T>,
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
        Ok(Self {
            blas: Blas::new(&stream),
            nao: s.nrows(),
            nmo,
            s: Self::upload_matrix(&stream, &real2_as::<T>(s))?,
            stream,
            construct_m: module.load_function("construct_m_device")?,
            transpose: module.load_function("transpose_device")?,
            build_cx_xc: module.load_function("build_cx_xc_device")?,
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

    /// Form `A B` without implicitly conjugating either factor.
    /// # Arguments:
    /// - `self`: Build stream and cuBLAS handle.
    /// - `a`, `b`: Row-major matrices with a common inner dimension.
    /// - `k`: Inner dimension.
    /// # Returns
    /// - `CudaSlice`: Product in row-major order.
    /// # Errors
    /// - If the result cannot be allocated.
    fn product(
        &self,
        a: &CudaSlice<T::Device>,
        b: &CudaSlice<T::Device>,
        k: usize,
    ) -> Result<CudaSlice<T::Device>, DriverError> {
        let (m, n) = (a.len() / k, b.len() / k);
        // SAFETY: the product with zero beta overwrites the allocation.
        let mut out = unsafe { self.stream.alloc(m * n)? };
        self.blas.gemm(
            (false, false),
            (m, n, k),
            (k, n, n),
            (a, b),
            (T::one(), T::zero()),
            (1, [0; 3]),
            &mut out,
        );
        Ok(out)
    }

    /// Transpose a rectangular matrix, conjugating only on the bra side.
    /// # Arguments:
    /// - `self`: Device kernels.
    /// - `a`: Row-major matrix.
    /// - `cols`: Column count.
    /// - `adjoint`: Whether to conjugate the entries.
    /// # Returns
    /// - `CudaSlice`: Transposed matrix.
    /// # Errors
    /// - If allocation or the kernel launch fails.
    fn transpose_device(
        &self,
        a: &CudaSlice<T::Device>,
        cols: usize,
        adjoint: bool,
    ) -> Result<CudaSlice<T::Device>, DriverError> {
        let (rows, cols, adjoint) = ((a.len() / cols) as u32, cols as u32, u32::from(adjoint));
        let mut out = self.stream.alloc_zeros(a.len())?;
        let mut args = self.stream.launch_builder(&self.transpose);
        args.arg(a)
            .arg(&rows)
            .arg(&cols)
            .arg(&adjoint)
            .arg(&mut out);
        // SAFETY: each valid input has exactly one output at the transposed index.
        unsafe {
            args.launch(LaunchConfig::for_num_elems(a.len() as u32))?;
        }
        Ok(out)
    }

    /// Construct `M^{(0)}` and `M^{(1)}` for the current Löwdin pairing.
    /// # Arguments:
    /// - `self`: Contraction kernels and AO dimensions.
    /// - `pair`: Occupied orbitals and their branch assignments.
    /// # Returns
    /// - `[CudaSlice; 2]`: AO contractions in assignment order.
    /// # Errors
    /// - If copying the pairing, allocating matrices or launching the kernel fails.
    fn construct_m_device(
        &self,
        pair: &SpinPair<T>,
    ) -> Result<[CudaSlice<T::Device>; 2], DriverError> {
        let n = self.nao;
        let mut m0 = self.stream.alloc_zeros(n * n)?;
        let mut m1 = self.stream.alloc_zeros(n * n)?;
        if pair.tilde_s_occ.is_empty() {
            return Ok([m0, m1]);
        }
        // A negative weight marks an exact zero, which contributes both
        // `{}^{ww}P` and `{}^{xw}P`. All inverse singular values are positive.
        let weights = pair
            .tilde_s_occ
            .iter()
            .enumerate()
            .map(|(k, &s)| {
                if pair.zeros.contains(&k) {
                    -1.0
                } else if pair.unit.contains(&k) {
                    1.0
                } else if pair.removed.contains(&k) {
                    0.0
                } else {
                    s.recip()
                }
            })
            .collect::<Vec<_>>();
        let weights = self.stream.clone_htod(&weights)?;
        let ket = Self::upload_matrix(&self.stream, &pair.g_tilde_c_occ)?;
        let bra = Self::upload_matrix(&self.stream, &pair.l_tilde_c_occ)?;
        let (n, o) = (n as u32, weights.len() as u32);
        let mut args = self.stream.launch_builder(&self.construct_m);
        args.arg(&ket)
            .arg(&bra)
            .arg(&weights)
            .arg(&n)
            .arg(&o)
            .arg(&mut m0)
            .arg(&mut m1);
        // SAFETY: both inputs have shape (n,o), both outputs have shape (n,n).
        unsafe {
            args.launch(LaunchConfig::for_num_elems(n * n))?;
        }
        Ok([m0, m1])
    }

    /// Build `X^{(m_i)}` and `Y^{(m_i)}` in the AO and contraction bases.
    /// # Arguments:
    /// - `self`: AO overlap and device products.
    /// - `m`: AO fundamental contraction.
    /// - `orbitals`: Adjoint row coefficients and ordinary column coefficients.
    /// - `mi`: Zero-overlap assignment.
    /// - `off`: Matrix offsets.
    /// - `slab`: Final evaluator storage.
    /// # Returns
    /// - `()`: Writes all four matrices into their final positions.
    /// # Errors
    /// - If a device allocation or copy fails.
    fn construct_xy_device(
        &self,
        m: &CudaSlice<T::Device>,
        orbitals: (&CudaSlice<T::Device>, &CudaSlice<T::Device>),
        mi: usize,
        off: &SameSpinOffset,
        slab: &mut CudaSlice<T::Device>,
    ) -> Result<(), DriverError> {
        let n = self.nao;
        let mut x = self.product(&self.product(&self.s, m, n)?, &self.s, n)?;
        for (ao, mo) in [(off.xrdm[mi], off.x[mi]), (off.yrdm[mi], off.y[mi])] {
            if ao == off.yrdm[mi] && mi == 0 {
                self.blas.axpy(-T::one(), &self.s, &mut x, n * n);
            }
            let y = self.product(&self.product(orbitals.0, &x, n)?, orbitals.1, n)?;
            self.stream
                .memcpy_dtod(&x, &mut slab.slice_mut(ao..ao + x.len()))?;
            self.stream
                .memcpy_dtod(&y, &mut slab.slice_mut(mo..mo + y.len()))?;
        }
        Ok(())
    }

    /// Form `C_X^\dagger` and `X_C` restricted to the contraction determinant.
    /// # Arguments:
    /// - `self`: AO overlap and device kernels.
    /// - `m`: AO contraction for this assignment.
    /// - `orbitals`: Row and column orbitals in contraction order.
    /// - `nocc`: Occupied orbital count of this spin.
    /// - `mi`: Zero-overlap assignment.
    /// # Returns
    /// - `DeviceFundamentals`: Matrices reused by all operator insertions.
    /// # Errors
    /// - If a temporary allocation or kernel launch fails.
    fn build_cx_xc_device(
        &self,
        m: CudaSlice<T::Device>,
        orbitals: (&CudaSlice<T::Device>, &CudaSlice<T::Device>),
        nocc: usize,
        mi: usize,
    ) -> Result<DeviceFundamentals<T>, DriverError> {
        let (n, v) = (self.nao, self.nmo);
        let mh = self.transpose_device(&m, n, true)?;
        let mut cx = self.product(&self.product(&mh, &self.s, n)?, orbitals.0, n)?;
        let mut xc = self.product(&self.product(&m, &self.s, n)?, orbitals.1, n)?;
        if mi == 0 {
            // Rows are `V_x \cup O_w`, columns `O_x \cup V_w`.
            for (source, product, first, last) in [
                (orbitals.0, &mut cx, 0, v - nocc),
                (orbitals.1, &mut xc, nocc, v),
            ] {
                let (first, last, cols, len) =
                    (first as u32, last as u32, v as u32, (n * v) as u32);
                let mut args = self.stream.launch_builder(&self.build_cx_xc);
                args.arg(source)
                    .arg(&first)
                    .arg(&last)
                    .arg(&cols)
                    .arg(&len)
                    .arg(product);
                // SAFETY: both matrices contain exactly len entries.
                unsafe {
                    args.launch(LaunchConfig::for_num_elems(len))?;
                }
            }
        }
        Ok(DeviceFundamentals {
            mt: self.transpose_device(&m, n, false)?,
            m,
            cx: self.transpose_device(&cx, v, true)?,
            xc_t: self.transpose_device(&xc, v, false)?,
            xc,
        })
    }

    /// Form the two endpoints used by the initial build and every Fock update.
    /// # Arguments:
    /// - `self`: Device products and AO overlap.
    /// - `pair`: Bra and ket orbitals in a single spin branch.
    /// - `output`: Destination for the fundamental contractions, omitted for Fock updates.
    /// # Returns
    /// - `[DeviceFundamentals; 2]`: Endpoints in assignment order.
    /// # Errors
    /// - If a device operation fails.
    fn fundamentals(
        &self,
        pair: &SpinPair<T>,
        output: Option<(&SameSpinOffset, &mut CudaSlice<T::Device>)>,
    ) -> Result<[DeviceFundamentals<T>; 2], DriverError> {
        let row = Self::upload_matrix(&self.stream, &pair.rowc)?;
        let col = Self::upload_matrix(&self.stream, &pair.colc)?;
        let [m0, m1] = self.construct_m_device(pair)?;
        if let Some((off, slab)) = output {
            let adj = self.transpose_device(&row, self.nmo, true)?;
            self.construct_xy_device(&m0, (&adj, &col), 0, off, slab)?;
            self.construct_xy_device(&m1, (&adj, &col), 1, off, slab)?;
        }
        let o = pair.lo.count_ones() as usize;
        Ok([
            self.build_cx_xc_device(m0, (&row, &col), o, 0)?,
            self.build_cx_xc_device(m1, (&row, &col), o, 1)?,
        ])
    }

    /// Form a one-column intermediate `C_X^\dagger A X_C` in the transposed
    /// layout of `write2t`, using an ordinary transpose for complex columns.
    /// # Arguments:
    /// - `self`: Device products.
    /// - `left`, `right`: Partial transformations.
    /// - `op`: AO operator.
    /// - `slab`: Device output.
    /// - `at`: Column offset.
    /// # Returns
    /// - `()`: Writes the transposed matrix directly into the slab.
    /// # Errors
    /// - If the intermediate cannot be allocated.
    fn write2t_device(
        &self,
        left: &DeviceFundamentals<T>,
        op: &CudaSlice<T::Device>,
        right: &DeviceFundamentals<T>,
        slab: &mut CudaSlice<T::Device>,
        at: usize,
    ) -> Result<(), DriverError> {
        let tmp = self.product(&left.cx, op, self.nao)?;
        let (o, n) = (self.nmo, self.nao);
        self.blas.gemm(
            (false, true),
            (o, o, n),
            (n, n, o),
            (&right.xc_t, &tmp),
            (T::one(), T::zero()),
            (1, [0; 3]),
            &mut slab.slice_mut(at..at + o * o),
        );
        Ok(())
    }

    /// Construct the scalar and four one-column terms of a one-body operator.
    /// # Arguments:
    /// - `self`: Device products.
    /// - `f`: AO one-electron integrals or generalised Fock matrix.
    /// - `u`: Partial transformations of one spin branch.
    /// - `off`: Four destination offsets.
    /// - `slab`: Wick storage.
    /// # Returns
    /// - `[T; 2]`: Scalar terms `F_0^{(m_i)}` in assignment order.
    /// # Errors
    /// - If a temporary cannot be allocated.
    fn construct_f_scalar_device(
        &self,
        f: &CudaSlice<T::Device>,
        u: &[DeviceFundamentals<T>; 2],
        off: [[usize; 2]; 2],
        slab: &mut CudaSlice<T::Device>,
    ) -> Result<[T; 2], DriverError> {
        for (i, left) in u.iter().enumerate() {
            for (j, right) in u.iter().enumerate() {
                self.write2t_device(left, f, right, slab, off[i][j])?;
            }
        }
        Ok(std::array::from_fn(|i| {
            self.blas.dot(&u[i].mt, f, f.len(), false)
        }))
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
    /// # Returns
    /// - Completed device slab and host scalar metadata.
    /// # Errors
    /// - If allocation, copying or a CUDA launch fails, the caller can build on the CPU.
    pub(in crate::elements::nonorthogonalwicks) fn build_wicks_pairs_device(
        ao: &AoData,
        parents: &[ParentDeterminant<T>],
        tol: f64,
        layout: (&[PairOffset], &[PairBranches]),
        len: usize,
        rank: i32,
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
            contractions,
            eri,
        };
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
        Ok((build.slab, meta))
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
        let aa = (0..branches.na)
            .map(|ia| {
                let pair = SpinPair::new(s, parents.0, parents.1, Spin::Alpha, tol, ia);
                DeviceSameSpinBuild::write_same_spin_device(
                    self,
                    &pair,
                    &off[branches.index(idx, ia, 0)].aa,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bb = (0..branches.nb)
            .map(|ib| {
                let pair = SpinPair::new(s, parents.0, parents.1, Spin::Beta, tol, ib);
                DeviceSameSpinBuild::write_same_spin_device(
                    self,
                    &pair,
                    &off[branches.index(idx, 0, ib)].bb,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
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
        let n = self.contractions.nmo;
        let mut out = self.slab.slice_mut(offset..offset + n.pow(4));
        let tiles = (n * n).div_ceil(32) as u32;
        let config = LaunchConfig {
            grid_dim: (tiles, tiles, 1),
            block_dim: (32, 8, 1),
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

    /// Write `\mathcal{II}_{rcij}` by making its destination the final GEMM output.
    /// # Arguments:
    /// - `eri`: Resident AO integrals and transformation workspace.
    /// - `slab`: Final evaluator storage.
    /// - `at`: Mixed-spin slot.
    /// - `len`: Number of entries in the slot.
    /// - `coefficients`: Partial transformations in evaluator order.
    /// # Returns
    /// - `()`: Writes the slot directly, without an extra copy or transpose.
    /// # Errors:
    /// - The coefficient matrices do not match the integral transformation.
    fn write4rcij_device(
        eri: &mut DeviceERIs<T>,
        slab: &mut CudaSlice<T::Device>,
        at: usize,
        len: usize,
        coefficients: [&CudaSlice<T::Device>; 4],
    ) -> Result<(), DriverError> {
        eri.eri_ao2mo_hermitian_into_device(coefficients, &mut slab.slice_mut(at..at + len))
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
        let len = self.contractions.nmo.pow(2) as u32;
        for (spin, mixed) in [
            (&off.aa, off.ab.vab[0][0][0]),
            (&off.bb, off.ab.vba[0][0][0]),
        ] {
            let (fh, v, ab, out) = (
                spin.fh[0][0] as u64,
                spin.v[0][0][0] as u64,
                mixed as u64,
                spin.hcol0 as u64,
            );
            let mut args = self
                .contractions
                .stream
                .launch_builder(&self.contractions.write_hcol0);
            args.arg(&mut self.slab)
                .arg(&fh)
                .arg(&v)
                .arg(&ab)
                .arg(&out)
                .arg(&len);
            // SAFETY: assign_offsets reserves a separate matrix at each of the four offsets.
            unsafe {
                args.launch(LaunchConfig::for_num_elems(len))?;
            }
        }
        Ok(())
    }
}

impl<T: NOCIScalar> DeviceSameSpinBuild<T> {
    /// Form and store all same-spin intermediates for a branch.
    /// # Arguments:
    /// - `build`: AO integrals, scratch and destination.
    /// - `pair`: Shared Löwdin pairing.
    /// - `off`: Same-spin offsets.
    /// # Returns
    /// - `Self`: Scalars and the terms reused by the mixed-spin build.
    /// # Errors
    /// - If a device operation fails.
    fn write_same_spin_device(
        build: &mut DeviceWicksBuild<T>,
        pair: &SpinPair<T>,
        off: &SameSpinOffset,
    ) -> Result<Self, DriverError> {
        let c = &build.contractions;
        let u = c.fundamentals(pair, Some((off, &mut build.slab)))?;
        let f0h = c.construct_f_scalar_device(&build.h, &u, off.fh, &mut build.slab)?;
        let j = [
            build.eri.build_j_coulomb_device(&u[0].m)?,
            build.eri.build_j_coulomb_device(&u[1].m)?,
        ];
        let m = pair.zeros.len();
        let mut v0 = [T::zero(); 3];
        for (mk, coulomb) in j.iter().enumerate() {
            // Form J-K in the exchange buffer, keeping J for the mixed-spin build.
            let mut jk = build.eri.build_k_exchange_device(&u[mk].m)?;
            c.blas.scal(-T::one(), &mut jk, c.nao * c.nao);
            c.blas.axpy(T::one(), coulomb, &mut jk, c.nao * c.nao);
            for (mi, left) in u.iter().enumerate() {
                if mi >= mk && mi + mk <= m {
                    v0[mi + mk] = c.blas.dot(&left.mt, &jk, jk.len(), false);
                }
                for (mj, right) in u.iter().enumerate() {
                    c.write2t_device(left, &jk, right, &mut build.slab, off.v[mi][mj][mk])?;
                }
            }
        }
        let meta = SameSpinMeta {
            tilde_s_prod: pair.tilde_s_prod,
            phase: pair.phase,
            m,
            nmo: c.nmo,
            nocc: pair.lo.count_ones() as usize,
            f0h,
            f0f: [T::zero(); 2],
            v0,
        };
        for (slot, &(i, j, k, l)) in SAMESPINJBRANCHES.iter().enumerate() {
            if off.j[slot] == usize::MAX {
                continue;
            }
            // `C_X^\dagger` and `X_C^T` already contain exactly the conjugations
            // required by the direct term and the exchanged second and third indices.
            build.eri.eri_ao2mo_hermitian_into_device(
                [&u[i].cx, &u[j].xc_t, &u[k].cx, &u[l].xc],
                &mut build.direct,
            )?;
            build.eri.eri_ao2mo_hermitian_into_device(
                [&u[i].cx, &u[k].cx, &u[j].xc_t, &u[l].xc],
                &mut build.exchange,
            )?;
            build.write4ijrc_device(off.j[slot])?;
        }
        Ok(Self {
            meta,
            fundamentals: u,
            j,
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
        let c = &build.contractions;
        let (a, b) = (&self.aa.fundamentals, &self.bb.fundamentals);
        let mut vab0 = [[T::zero(); 2]; 2];
        let mut vba0 = [[T::zero(); 2]; 2];
        for (i, ai) in a.iter().enumerate() {
            for (j, bj) in b.iter().enumerate() {
                vab0[i][j] = c.blas.dot(&bj.mt, &self.aa.j[i], bj.mt.len(), false);
                vba0[j][i] = c.blas.dot(&ai.mt, &self.bb.j[j], ai.mt.len(), false);
                for (k, ak) in a.iter().enumerate() {
                    c.write2t_device(ai, &self.bb.j[j], ak, &mut build.slab, off.vab[i][j][k])?;
                    c.write2t_device(bj, &self.aa.j[i], &b[k], &mut build.slab, off.vba[j][i][k])?;
                    for (l, bl) in b.iter().enumerate() {
                        let at = off.iiab[i][k][j][l];
                        if at == usize::MAX {
                            continue;
                        }
                        DeviceWicksBuild::write4rcij_device(
                            &mut build.eri,
                            &mut build.slab,
                            at,
                            c.nmo.pow(4),
                            [&ai.cx, &ak.xc_t, &bj.cx, &bl.xc],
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
        let c = DeviceContractions::<T>::new(&Device::new()?, s, nmo)?;
        let fa = DeviceContractions::<T>::upload_matrix(&c.stream, fa)?;
        let fb = DeviceContractions::<T>::upload_matrix(&c.stream, fb)?;
        for (i, bra) in parents.iter().enumerate() {
            for (j, ket) in parents.iter().enumerate() {
                let idx = i * parents.len() + j;
                let branches = wicks.view().branches[idx];
                for (alpha, count, f) in [(true, branches.na, &fa), (false, branches.nb, &fb)] {
                    for branch in 0..count {
                        let spin = if alpha { Spin::Alpha } else { Spin::Beta };
                        let pair = SpinPair::new(s, ket, bra, spin, tol, branch);
                        let u = c.fundamentals(&pair, None)?;
                        let ordinary = if alpha {
                            branches.index(idx, branch, 0)
                        } else {
                            branches.index(idx, 0, branch)
                        };
                        let off = &wicks.view().off[ordinary];
                        let ff = if alpha { off.aa.ff } else { off.bb.ff };
                        let f0 = c.construct_f_scalar_device(f, &u, ff, &mut device.slab)?;
                        // The four Fock matrices are consecutive in assign_same_spin.
                        let at = ff[0][0];
                        let end = at + 4 * nmo * nmo;
                        let columns = c.stream.clone_dtoh(&device.slab.slice(at..end))?;
                        for (x, v) in wicks.columns_mut()[at..end].iter_mut().zip(columns) {
                            *x = T::from_device(v);
                        }
                        for other in 0..if alpha { branches.nb } else { branches.na } {
                            if alpha {
                                wicks.view_mut().meta[branches.index(idx, branch, other)]
                                    .aa
                                    .f0f = f0;
                            } else {
                                wicks.view_mut().meta[branches.index(idx, other, branch)]
                                    .bb
                                    .f0f = f0;
                            }
                        }
                    }
                }
            }
        }
        device.update_wicks_fock(wicks.view(), false)?;
        Ok(true)
    })();
    wicks.view_mut().device = Some(shared);
    result
}
