// elements/nonorthogonalwicks/cpu/build.rs
//! Construction of Löwdin-paired nonorthogonal Wick intermediates.

// Standard library imports.
use std::convert::Infallible;

// External crate imports.
use ndarray::{Array2, Array4, ArrayViewMut2, ArrayViewMut4, Axis, linalg::general_mat_mul, s};
use rayon::prelude::*;

// Crate-root imports.
use crate::determinant::ParentDeterminant;
use crate::maths::{ERIAO2MOScratch, adjoint, eri_ao2mo_hermitian_into, real2_as};
use crate::{AoData, NOCIScalar};

// Parent/sibling imports.
use super::super::WicksShared;
use super::super::build::{SameSpinBuild, WicksBuild};
use super::super::pairing::{SpinBranch, SpinPair};
use super::super::shared::{BranchFactors, update_fock_branches};
use super::super::types::{DiffSpinMeta, DiffSpinOffset, PairOffset, SameSpinMeta, SameSpinOffset};

/// AO operators and the host slab shared by all ordered reference pairs.
pub(in crate::elements::nonorthogonalwicks) struct CpuWicksBuild<'a, T: NOCIScalar> {
    /// Orbital transformations and their reusable workspace.
    contractions: CpuContractions<T>,
    /// Core Hamiltonian in the chemistry scalar type.
    h: Array2<T>,
    /// AO two-electron integrals.
    eri: &'a Array4<f64>,
    /// Partial integral transformations reused by all spin branches.
    scratch: ERIAO2MOScratch<T>,
    /// Direct transformation in `[r,c,i,j]` order.
    direct: Array4<T>,
    /// Exchange transformation in `[r,i,c,j]` order.
    exchange: Array4<T>,
    /// Destination matrices and tensors in evaluator order.
    slab: &'a mut [T],
    /// Factors retained for subsequent selected NOCI roots.
    cache: Option<&'a mut BranchFactors<CpuFockFactors<T>>>,
}

/// Matrix products common to core, Coulomb, exchange and generalised Fock columns.
struct CpuColumns<T: NOCIScalar> {
    /// Partial transformation `C_X^\dagger O` shared by both right assignments.
    partial: Array2<T>,
}

/// Workspace for the initial spin contractions or a rank inheriting a host slab.
struct CpuContractions<T: NOCIScalar> {
    /// AO overlap matrix in the chemistry scalar type.
    s: Array2<T>,
    /// AO products for `X` and `Y`, reused for the coefficient transformations.
    work: [Array2<T>; 2],
    /// Column products shared by all operators and branches.
    columns: CpuColumns<T>,
}

/// Root-independent contractions for one active assignment `m_i`.
pub(in crate::elements::nonorthogonalwicks) struct CpuFockFactors<T: NOCIScalar> {
    /// Fundamental contraction `M^{(m_i)}` in the AO basis.
    m: Array2<T>,
    /// Left coefficients `C_X` before the bra conjugation in the integral transform.
    cx: Array2<T>,
    /// Right coefficients `X_C` in contraction-column order.
    xc: Array2<T>,
}

impl<T: NOCIScalar> CpuColumns<T> {
    /// Reserve one partial transformation for every operator and branch.
    /// # Arguments:
    /// - `nao`, `nmo`: AO and MO dimensions.
    /// # Returns
    /// - `Self`: Column workspace.
    fn new(
        nao: usize,
        nmo: usize,
    ) -> Self {
        Self {
            partial: Array2::zeros((nmo, nao)),
        }
    }

    /// Store `(C_X^\dagger O X_C)^T` in contiguous replacement-column order.
    /// The last product writes directly to the slab with plain transposes on both factors.
    /// # Arguments:
    /// - `self`: Partial transformation.
    /// - `slab`: Host Wick storage.
    /// - `off`: Offset of the first matrix entry in units of `T`.
    /// - `xc`: Right coefficients of this assignment.
    /// # Returns
    /// - `()`: Writes the matrix in `[z,r]` order.
    fn write2t(
        &self,
        slab: &mut [T],
        off: usize,
        xc: &Array2<T>,
    ) {
        let v = self.partial.nrows();
        let mut dst = ArrayViewMut2::from_shape((v, v), &mut slab[off..off + v * v])
            .expect("One complete replacement matrix");
        general_mat_mul(T::one(), &xc.t(), &self.partial.t(), T::zero(), &mut dst);
    }

    /// Form `(C_X^\dagger O X_C)^T` directly in the evaluator layout.
    /// # Arguments:
    /// - `self`: Shared partial transformation.
    /// - `factors`: Active left and right assignments of this spin branch.
    /// - `op`: AO operator, `J-K` or the opposite-spin `J`.
    /// - `offset`: Slab address for each left and right assignment.
    /// - `slab`: Final Wick storage.
    /// # Returns
    /// - `()`: Writes the active column matrices in `[z,r]` order.
    fn contract_columns(
        &mut self,
        factors: &[CpuFockFactors<T>],
        op: &Array2<T>,
        offset: impl Fn(usize, usize) -> usize,
        slab: &mut [T],
    ) {
        for (i, left) in factors.iter().enumerate() {
            // Reuse the left transformation for every right assignment.
            general_mat_mul(
                T::one(),
                &adjoint(&left.cx),
                op,
                T::zero(),
                &mut self.partial,
            );

            for (j, right) in factors.iter().enumerate() {
                self.write2t(slab, offset(i, j), &right.xc);
            }
        }
    }

    /// Form the traces `\operatorname{Tr}(M O)` and one-column contractions of `O`.
    /// # Arguments:
    /// - `self`: Workspace for the column products.
    /// - `f`: AO core Hamiltonian or generalised Fock operator.
    /// - `factors`: Active factors of the current spin branch.
    /// - `off`: Destination offsets by assignment.
    /// - `slab`: Host Wick storage.
    /// # Returns
    /// - `[T; 2]`: Scalar terms in assignment order.
    fn construct_f_scalar(
        &mut self,
        f: &Array2<T>,
        factors: &[CpuFockFactors<T>],
        off: [[usize; 2]; 2],
        slab: &mut [T],
    ) -> [T; 2] {
        self.contract_columns(factors, f, |i, j| off[i][j], slab);

        let mut scalar = [T::zero(); 2];
        for (i, left) in factors.iter().enumerate() {
            scalar[i] = T::einsum_ba_ab(&left.m, f);
        }
        scalar
    }
}

impl<T: NOCIScalar> CpuContractions<T> {
    /// Convert the AO overlap once and reserve the products shared by all branches.
    /// # Arguments:
    /// - `s`: AO overlap.
    /// - `nmo`: Number of molecular orbitals.
    /// # Returns
    /// - `Self`: Contractions in the chemistry scalar.
    fn new(
        s: &Array2<f64>,
        nmo: usize,
    ) -> Self {
        let n = s.nrows();
        Self {
            columns: CpuColumns::new(n, nmo),
            s: real2_as(s),
            work: [Array2::zeros((n, n)), Array2::zeros((n, n))],
        }
    }

    /// Construct `W = C_w \operatorname{diag}(w) C_x^\dagger` and add the exact-zero
    /// projectors to obtain `M^{(0)}=W+{}^{ww}P+{}^{xw}P` and `M^{(1)}={} ^{xw}P`.
    /// # Arguments:
    /// - `self`: AO product buffer for the zero-overlap projector.
    /// - `pair`: Paired occupied orbitals.
    /// - `branch`: Weights and zero count of this corner.
    /// # Returns
    /// - `Vec<Array2<T>>`: Only `M^{(0)}` when there are no exact zeros, otherwise both matrices.
    fn construct_m(
        &mut self,
        pair: &SpinPair<T>,
        branch: &SpinBranch<T>,
    ) -> Vec<Array2<T>> {
        let mut m0 = branch.scaled.dot(&adjoint(&pair.l_tilde_c_occ));
        let Some((ket, bra)) = &branch.projectors else {
            return vec![m0];
        };

        // Both projectors contribute to `M^{(0)}`. Only the transition density
        // contributes to `M^{(1)}`.
        let m1 = ket.dot(&adjoint(bra));
        let projector = &mut self.work[0];
        general_mat_mul(T::one(), ket, &adjoint(ket), T::zero(), projector);
        m0 += &*projector;
        m0 += &m1;
        vec![m0, m1]
    }

    /// Construct the MO fundamental contractions `X^{(m_i)}` and `Y^{(m_i)}` from the AO
    /// fundamental contraction `M^{(m_i)}`.
    /// The AO fundamental contractions are:
    /// `X_{\mathrm{AO}}^{(m_i)} = \mathbf S M^{(m_i)}\mathbf S,`
    /// `Y_{\mathrm{AO}}^{(0)} = X_{\mathrm{AO}}^{(0)} - \mathbf S,`
    /// `Y_{\mathrm{AO}}^{(1)} = X_{\mathrm{AO}}^{(1)}.`
    /// These are transformed into the orbital spaces required by the contraction determinant as:
    /// `X^{(m_i)} = \mathbf C_{\mathrm{row}}^\dagger X_{\mathrm{AO}}^{(m_i)}\mathbf C_{\mathrm{col}},`
    /// `Y^{(m_i)} = \mathbf C_{\mathrm{row}}^\dagger Y_{\mathrm{AO}}^{(m_i)}\mathbf C_{\mathrm{col}}.`
    /// The row orbitals are drawn from the x-reference virtual orbitals and w-reference occupied
    /// orbitals, while the column orbitals are drawn from the x-reference occupied orbitals and
    /// w-reference virtual orbitals. The stored matrices therefore contain the `{}^{xx}X`,
    /// `{}^{xx}Y`, `{}^{xw}Y`, `{}^{wx}X` and `{}^{ww}X` contractions required by
    /// the overlap contraction determinant.
    /// # Arguments:
    /// - `self`: Reusable AO product buffers.
    /// - `m`: AO fundamental contraction.
    /// - `orbitals`: Adjoint row and ordinary column coefficients.
    /// - `mi`: Zero-overlap assignment.
    /// - `off`: Contraction offsets.
    /// - `slab`: Final host storage.
    /// # Returns
    /// - `()`: Stores the AO and MO contractions.
    fn construct_xy(
        &mut self,
        m: &Array2<T>,
        orbitals: (&Array2<T>, &Array2<T>),
        mi: usize,
        off: &SameSpinOffset,
        slab: &mut [T],
    ) {
        let [partial, x] = &mut self.work;
        let v = self.columns.partial.nrows();
        general_mat_mul(T::one(), &self.s, m, T::zero(), partial);
        general_mat_mul(T::one(), partial, &self.s, T::zero(), x);

        for (ao, mo) in [(off.xrdm[mi], off.x[mi]), (off.yrdm[mi], off.y[mi])] {
            if ao == off.yrdm[mi] {
                if mi == 1 {
                    // X and Y coincide in both bases for the projector.
                    slab.copy_within(off.x[mi]..off.x[mi] + v * v, mo);
                    write2(slab, ao, x);
                    break;
                }
                x.scaled_add(-T::one(), &self.s);
            }

            write2(slab, ao, x);
            let partial = &mut self.columns.partial;
            general_mat_mul(T::one(), orbitals.0, x, T::zero(), partial);
            let mut dst = ArrayViewMut2::from_shape((v, v), &mut slab[mo..mo + v * v])
                .expect("One complete orbital contraction");
            general_mat_mul(T::one(), partial, orbitals.1, T::zero(), &mut dst);
        }
    }

    /// Form `C_X=M^\dagger S C_{\text{row}}` and `X_C=M S C_{\text{col}}`.
    /// Only virtual columns receive the subtraction for `Y^{(0)}`.
    /// # Arguments:
    /// - `self`: AO overlap and reusable products.
    /// - `pair`: Orbitals of the ordered spin pair.
    /// - `nocc`: Number of occupied orbitals.
    /// - `densities`: AO contractions for the active assignments.
    /// - `output`: Final contraction offsets and slab, absent on a peer's first Fock update.
    /// # Returns
    /// - `Vec<CpuFockFactors<T>>`: Factors in assignment order.
    fn build_cx_xc(
        &mut self,
        pair: &SpinPair<T>,
        nocc: usize,
        densities: Vec<Array2<T>>,
        output: Option<(&SameSpinOffset, &mut [T])>,
    ) -> Vec<CpuFockFactors<T>> {
        let nvirt = pair.rowc.ncols() - nocc;
        let mut output = output.map(|(off, slab)| (off, slab, adjoint(&pair.rowc)));
        let mut factors = Vec::with_capacity(densities.len());

        for (mi, m) in densities.into_iter().enumerate() {
            if let Some((off, slab, row)) = &mut output {
                self.construct_xy(&m, (row, &pair.colc), mi, off, slab);
            }

            let tmp = &mut self.work[0];
            general_mat_mul(T::one(), &adjoint(&m), &self.s, T::zero(), tmp);
            let mut cx = tmp.dot(&pair.rowc);
            general_mat_mul(T::one(), &m, &self.s, T::zero(), tmp);
            let mut xc = tmp.dot(&pair.colc);

            if mi == 0 && nvirt != 0 {
                cx.slice_mut(s![.., ..nvirt])
                    .scaled_add(-T::one(), &pair.rowc.slice(s![.., ..nvirt]));
                xc.slice_mut(s![.., nocc..])
                    .scaled_add(-T::one(), &pair.colc.slice(s![.., nocc..]));
            }

            factors.push(CpuFockFactors { m, cx, xc });
        }

        factors
    }
}

impl<'a, T: NOCIScalar> CpuWicksBuild<'a, T> {
    /// Prepare the one-body operators and reusable integral transforms for all reference pairs.
    /// # Arguments:
    /// - `ao`: AO integrals.
    /// - `nmo`: Number of molecular orbitals.
    /// - `slab`: Destination of the Wick intermediates.
    /// - `cache`: Optional storage for the next generalised Fock update.
    /// # Returns
    /// - `Self`: Host integrals and storage for the ordered pairs.
    pub(in crate::elements::nonorthogonalwicks) fn new(
        ao: &'a AoData,
        nmo: usize,
        slab: &'a mut [T],
        cache: Option<&'a mut BranchFactors<CpuFockFactors<T>>>,
    ) -> Self {
        Self {
            contractions: CpuContractions::new(&ao.s, nmo),
            h: real2_as(&ao.h),
            eri: &ao.eri_coul,
            scratch: ERIAO2MOScratch::new(&ao.eri_coul, nmo, nmo, nmo),
            direct: Array4::zeros((nmo, nmo, nmo, nmo)),
            exchange: Array4::zeros((nmo, nmo, nmo, nmo)),
            slab,
            cache,
        }
    }

    /// Construct the Coulomb contraction required by the same-spin and different-spin two-body intermediates.
    /// The AO contraction is:
    /// `J_{st}^{(m_i)} = \sum_{\mu\nu}(st|\mu\nu){}^{xw}M_{\mu\nu}^{(m_i)}.`
    /// # Arguments:
    /// - `eri`: Non-antisymmetrised AO two-electron integrals.
    /// - `m`: `AO fundamental contraction {}^{xw}M^{(m_i)}.`
    /// # Returns
    /// - `Array2<T>`: `Coulomb contraction J^{(m_i)}.`
    fn build_j_coulomb(
        eri: &Array4<f64>,
        m: &Array2<T>,
    ) -> Array2<T> {
        let n = m.nrows();
        let mut j = Array2::<T>::zeros((n, n));

        // Each row of `J^{(m_i)}` is independent and may be evaluated in parallel.
        j.axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(s, mut row)| {
                for t in 0..n {
                    let mut acc = <T as From<f64>>::from(0.0);
                    for mu in 0..n {
                        for nu in 0..n {
                            acc += <T as From<f64>>::from(eri[(s, t, mu, nu)]) * m[(mu, nu)];
                        }
                    }
                    row[t] = acc;
                }
            });
        j
    }

    /// Construct the exchange contraction required by the same-spin two-body intermediates.
    /// The AO contraction is:
    /// `K_{st}^{(m_i)} = \sum_{\mu\nu}(s\mu|\nu t){}^{xw}M_{\mu\nu}^{(m_i)}.`
    /// # Arguments:
    /// - `eri`: Non-antisymmetrised AO two-electron integrals.
    /// - `m`: `AO fundamental contraction {}^{xw}M^{(m_i)}.`
    /// # Returns
    /// - `Array2<T>`: `Exchange contraction K^{(m_i)}.`
    fn build_k_exchange(
        eri: &Array4<f64>,
        m: &Array2<T>,
    ) -> Array2<T> {
        let n = m.nrows();
        let mut k = Array2::<T>::zeros((n, n));

        // Each row of `K^{(m_i)}` is independent and may be evaluated in parallel.
        k.axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(s, mut row)| {
                for t in 0..n {
                    let mut acc = <T as From<f64>>::from(0.0);
                    for mu in 0..n {
                        for nu in 0..n {
                            acc += <T as From<f64>>::from(eri[(s, mu, nu, t)]) * m[(mu, nu)];
                        }
                    }
                    row[t] = acc;
                }
            });
        k
    }
}

impl<T: NOCIScalar> WicksBuild<T> for CpuWicksBuild<'_, T> {
    type Spin = SameSpinBuild<CpuFockFactors<T>, Array2<T>>;
    type Error = Infallible;

    /// Construct the same-spin intermediates required to evaluate matrix elements between
    /// arbitrary excited determinants.
    /// For the reference determinant pair `\langle{}^x\Psi|` and `|{}^w\Psi\rangle`, the
    /// occupied orbital overlap matrix is
    /// singular-value decomposed as:
    /// `{}^{xw}\mathbf S_{\mathrm{occ}} = \mathbf U{}^{xw}\tilde{\mathbf S}_{\mathrm{occ}}\mathbf V^\dagger.`
    /// The occupied orbitals are rotated into the Löwdin paired basis, allowing the number `m`
    /// of zero-overlap orbital pairs and the reduced overlap to be identified. The reduced
    /// overlap is:
    /// `{}^{xw}\tilde S = \phi^{xw}\prod_{\{i\mid{}^{xw}\tilde S_i \neq 0\}}{}^{xw}\tilde S_i.`
    /// The fundamental contractions `X^{(m_i)}` and `Y^{(m_i)}` are constructed for
    /// `m_i = 0` and `m_i = 1`. They form the one-body intermediates `\mathcal F`, the
    /// same-spin one-column intermediates `\mathcal V` and the same-spin two-column
    /// intermediates `\mathcal J`. Once constructed, matrix-element cost is independent of
    /// the number of electrons and basis functions, but still depends on excitation rank and
    /// the distributions satisfying `\sum_i m_i = m`.
    /// # Arguments:
    /// - `self`: AO operators and evaluator slab.
    /// - `pair`: Shared paired orbitals of this spin.
    /// - `branch`: Near-zero weights and reduced overlap.
    /// - `off`: Offsets for this spin branch.
    /// # Returns
    /// - Scalar metadata and the factors reused by the mixed-spin build.
    /// # Errors
    /// - The host implementation is infallible.
    fn write_same_spin(
        &mut self,
        pair: &SpinPair<T>,
        branch: &SpinBranch<T>,
        off: &SameSpinOffset,
    ) -> Result<(SameSpinMeta<T>, Self::Spin), Infallible> {
        let eri = self.eri;
        let nmo = self.contractions.columns.partial.nrows();
        let m = branch.m;
        let slab = &mut *self.slab;

        // Each branch starts with its matrices and ends with the allocated rank-four
        // tensors. Zero all unused projector slots and the initial Fock columns.
        if m == 0 {
            slab[off.x[0]..off.j[0]].fill(T::zero());
        } else {
            slab[off.ff[0][0]..off.v[0][0][0]].fill(T::zero());
        }
        let densities = self.contractions.construct_m(pair, branch);
        let factors = self.contractions.build_cx_xc(
            pair,
            branch.scaled.ncols(),
            densities,
            Some((off, slab)),
        );
        let c = &mut self.contractions.columns;
        let f0h = c.construct_f_scalar(&self.h, &factors, off.fh, slab);

        // Keep `J` for the opposite spin. Only the same-spin terms require exchange.
        let mut coulomb = Vec::with_capacity(factors.len());
        let mut v0 = [T::zero(); 3];
        for (k, u) in factors.iter().enumerate() {
            let j = Self::build_j_coulomb(eri, &u.m);
            let jk = &j - &Self::build_k_exchange(eri, &u.m);
            coulomb.push(j);

            // Interchanging the two pairs leaves the scalar unchanged.
            for (i, left) in factors.iter().enumerate() {
                if i >= k && i + k <= m {
                    v0[i + k] = T::einsum_ba_ab(&jk, &left.m);
                }
            }

            c.contract_columns(&factors, &jk, |i, j| off.v[i][j][k], slab);
        }

        // Construct the same-spin two-column intermediates
        // `{}^{\chi_\eta\chi_z,\chi_\xi\chi_y}\mathcal J_{\eta z,\xi y}^{(m_1,m_2,m_3,m_4)}`
        // `[\mathcal C,\mathcal A,\mathcal D,\mathcal B]`. The direct and exchange AO-integral
        // transformations are evaluated separately and then antisymmetrised. Only the ten
        // symmetry-unique distributions in `SAMESPINJBRANCHES` are stored, and branches
        // requiring more than `m` assigned zero-overlap orbital pairs are omitted.
        // The exchange transformation pairs the two row-side `\mathcal C` and the two column-side
        // `\mathcal A` factors, so pass conjugated copies to conjugate both `\mathcal C` factors
        // and neither `\mathcal A` factor.
        let cx_conj: Vec<_> = factors.iter().map(|u| u.cx.mapv(|z| z.conj())).collect();
        let xc_conj: Vec<_> = factors.iter().map(|u| u.xc.mapv(|z| z.conj())).collect();

        // Each integral transformation is parallel over the AO pairs. Complete one
        // tensor at a time so that all assignments reuse the same work arrays.
        for (at, (i, j, k, l)) in off.j_blocks() {
            eri_ao2mo_hermitian_into(
                eri,
                &factors[i].cx,
                &factors[j].xc,
                &factors[k].cx,
                &factors[l].xc,
                self.direct.view_mut(),
                &mut self.scratch,
            );
            eri_ao2mo_hermitian_into(
                eri,
                &factors[i].cx,
                &cx_conj[k],
                &xc_conj[j],
                &factors[l].xc,
                self.exchange.view_mut(),
                &mut self.scratch,
            );
            write4ijrc(&mut slab[at..at + nmo.pow(4)], &self.direct, &self.exchange);
        }

        let meta = SameSpinMeta::new(pair, branch, f0h, v0);
        Ok((meta, SameSpinBuild { factors, coulomb }))
    }

    /// Construct the different-spin two-body intermediates required to evaluate matrix elements
    /// between arbitrary excited determinants.
    /// For a different-spin two-body operator, the contraction determinant factorises into
    /// separate alpha- and beta-spin determinants. Multiplying the two Laplace expansions gives
    /// the scalar contribution `V_{\alpha\beta,0}`, the column contributions `\mathcal V^\alpha`
    /// and `\mathcal V^\beta`, and the contribution containing one replaced column in each spin
    /// space, `\mathcal{II}`.
    /// The zero-overlap orbital pairs are distributed independently within each spin space according to:
    /// `m_{\alpha 0} + \sum_z m_{\alpha z} = m_\alpha,`
    /// `m_{\beta 0} + \sum_y m_{\beta y} = m_\beta.`
    /// No exchange term occurs between the alpha- and beta-spin operator pairs.
    /// # Arguments:
    /// - `self`: AO integrals and evaluator slab.
    /// - `aa`, `bb`: Same-spin factors and Coulomb contractions of this combination.
    /// - `off`: Mixed-spin offsets.
    /// # Returns
    /// - `DiffSpinMeta<T>`: Reference contributions of both spin orders.
    /// # Errors
    /// - The host implementation is infallible.
    fn write_diff_spin(
        &mut self,
        aa: &Self::Spin,
        bb: &Self::Spin,
        off: &DiffSpinOffset,
    ) -> Result<DiffSpinMeta<T>, Infallible> {
        let eri = self.eri;
        let nmo = self.contractions.columns.partial.nrows();
        let slab = &mut *self.slab;
        let c = &mut self.contractions.columns;
        let (a, b) = (&aa.factors, &bb.factors);

        // The scalar uses a density of one spin and the Coulomb matrix of the other.
        let mut vab0 = [[T::zero(); 2]; 2];
        let mut vba0 = [[T::zero(); 2]; 2];
        for (i, ai) in a.iter().enumerate() {
            for (j, bj) in b.iter().enumerate() {
                vab0[i][j] = T::einsum_ba_ab(&aa.coulomb[i], &bj.m);
                vba0[j][i] = T::einsum_ba_ab(&bb.coulomb[j], &ai.m);
            }
        }

        // Store the transformed spin first in each order. The number of active
        // assignments can differ between the two spins.
        if a.len() == 1 || b.len() == 1 {
            let end = off.vba[1][1][1] + nmo * nmo;
            slab[off.vab[0][0][0]..end].fill(T::zero());
        }
        for (j, op) in bb.coulomb.iter().enumerate() {
            c.contract_columns(a, op, |i, k| off.vab[i][j][k], slab);
        }
        for (i, op) in aa.coulomb.iter().enumerate() {
            c.contract_columns(b, op, |j, k| off.vba[j][i][k], slab);
        }

        // Construct the different-spin two-column intermediates:
        // `{}^{\chi_\eta\chi_z,\chi_\xi\chi_y}\mathcal{II}_{\eta z,\xi y}`
        // `[C,A,D,B]^{(m_{\alpha 0},m_{\alpha z},m_{\beta 0},m_{\beta y})}`
        // ` = \sum_{pqrs}{}^x v_{pqrs}{}^{\chi_\eta x}C_{\alpha,\eta p}^{(m_{\alpha 0})}`
        // `{}^{x\chi_z}A_{\alpha,rz}^{(m_{\alpha z})}`
        // `{}^{\chi_\xi x}D_{\beta,\xi q}^{(m_{\beta 0})}`
        // `{}^{x\chi_y}B_{\beta,sy}^{(m_{\beta y})}`. There is no different-spin exchange.
        for (at, (i, k, j, l)) in off.iiab_blocks() {
            // The last product already has the evaluator's [r,c,i,j] ordering.
            let dst = &mut slab[at..at + nmo.pow(4)];
            let block = ArrayViewMut4::from_shape((nmo, nmo, nmo, nmo), dst)
                .expect("One complete mixed-spin tensor");
            eri_ao2mo_hermitian_into(
                eri,
                &a[i].cx,
                &a[k].xc,
                &b[j].cx,
                &b[l].xc,
                block,
                &mut self.scratch,
            );
        }

        Ok(DiffSpinMeta { nmo, vab0, vba0 })
    }

    /// Combine the Hamiltonian columns `F_\alpha + V_{\alpha\alpha} + V_{\alpha\beta}`
    /// and `F_\beta + V_{\beta\beta} + V_{\beta\alpha}` in stored `[z,r]` order.
    /// # Arguments:
    /// - `self`: Host storage.
    /// - `off`: Offsets of the active combination.
    /// # Returns
    /// - `()`: Writes both precombined matrices.
    /// # Errors
    /// - The host implementation is infallible.
    fn write_hcol0(
        &mut self,
        off: &PairOffset,
    ) -> Result<(), Infallible> {
        let slab = &mut *self.slab;
        let nn2 = self.contractions.columns.partial.nrows().pow(2);
        for i in 0..nn2 {
            slab[off.aa.hcol0 + i] = slab[off.aa.fh[0][0] + i]
                + slab[off.aa.v[0][0][0] + i]
                + slab[off.ab.vab[0][0][0] + i];
            slab[off.bb.hcol0 + i] = slab[off.bb.fh[0][0] + i]
                + slab[off.bb.v[0][0][0] + i]
                + slab[off.ab.vba[0][0][0] + i];
        }
        Ok(())
    }

    /// Keep the static factors for a subsequent Fock update.
    /// # Arguments:
    /// - `self`: Optional host cache.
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
/// - `slab`: Contiguous tensor storage.
/// - `off`: Offset of the first matrix entry in units of `T`.
/// - `a`: Matrix to copy.
/// # Returns
/// - `()`: Writes the matrix into the tensor slab.
fn write2<T: NOCIScalar>(
    slab: &mut [T],
    off: usize,
    a: &Array2<T>,
) {
    let src = a.as_slice().expect("Array2 must be contiguous");
    slab[off..off + src.len()].copy_from_slice(src);
}

/// Antisymmetrise `J_{rcij} = D_{rcij} - K_{ricj}` while writing the evaluator's
/// `[i,j,r,c]` order. Both transforms are read once, as in the tiled CUDA store.
/// # Arguments:
/// - `dst`: One complete tensor in the slab.
/// - `direct`: Direct transformation in `[r,c,i,j]` order.
/// - `exchange`: Exchange transformation in `[r,i,c,j]` order.
/// # Returns
/// - `()`: Writes one contiguous replacement matrix for each `(i,j)`.
fn write4ijrc<T: NOCIScalar>(
    dst: &mut [T],
    direct: &Array4<T>,
    exchange: &Array4<T>,
) {
    let n = direct.shape()[0];
    let nn = n * n;
    let direct = direct.as_slice().expect("Contiguous direct transform");
    let exchange = exchange.as_slice().expect("Contiguous exchange transform");

    // Consecutive j values share cache lines in both inputs. Limit the number
    // of output rows being written at once while advancing along (r,c).
    const TILE: usize = 8;
    dst.par_chunks_mut(n * nn)
        .enumerate()
        .for_each(|(i, plane)| {
            for (tile, rows) in plane.chunks_mut(TILE * nn).enumerate() {
                let j = tile * TILE;
                for r in 0..n {
                    for c in 0..n {
                        let rc = r * n + c;
                        let d = rc * nn + i * n + j;
                        let k = (r * n + i) * nn + c * n + j;
                        for (dj, row) in rows.chunks_exact_mut(nn).enumerate() {
                            row[rc] = direct[d + dj] - exchange[k + dj];
                        }
                    }
                }
            }
        });
}

/// Update the scalar and column terms for one generalised Fock operator.
/// # Arguments:
/// - `fa`, `fb`: Root-specific AO Fock matrices.
/// - `parents`: Ordered reference frames.
/// - `s`: AO overlap.
/// - `tol`: Zero-overlap tolerance.
/// - `wicks`: Wick storage and metadata.
/// # Returns
/// - `()`: Updates the rank-local columns and reference elements.
pub(in crate::elements::nonorthogonalwicks) fn update_wicks_fock_cpu<T: NOCIScalar>(
    fa: &Array2<T>,
    fb: &Array2<T>,
    parents: &[ParentDeterminant<T>],
    s: &Array2<f64>,
    tol: f64,
    wicks: &mut WicksShared<T>,
) {
    // Use the same branch ordering and cache keys as the device update.
    let nmo = parents[0].ca.ncols();
    let mut columns = CpuColumns::new(s.nrows(), nmo);
    let mut peer = None;
    let result: Result<(), Infallible> = update_fock_branches(
        &mut wicks.view,
        &mut wicks.factors.cpu,
        parents,
        s,
        tol,
        |pair, branch| {
            let c = peer.get_or_insert_with(|| CpuContractions::new(s, nmo));
            let densities = c.construct_m(pair, branch);
            Ok(c.build_cx_xc(pair, branch.scaled.ncols(), densities, None))
        },
        |alpha, u, off, target| {
            let op = if alpha { fa } else { fb };
            // Each rank writes its local block starting at the first Fock column.
            let offsets = off.ff.map(|row| row.map(|at| at - off.ff[0][0]));
            Ok(columns.construct_f_scalar(op, u, offsets, target))
        },
    );
    let Ok(()) = result;
}
