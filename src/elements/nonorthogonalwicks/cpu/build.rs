// elements/nonorthogonalwicks/cpu/build.rs
//! Construction of Löwdin-paired nonorthogonal Wick intermediates.

// Standard library imports.
use std::collections::HashMap;
use std::convert::Infallible;

// External crate imports.
use ndarray::{Array2, Array4, ArrayViewMut4, Axis, s};
use rayon::prelude::*;

// Crate-root imports.
use crate::determinant::ParentDeterminant;
use crate::maths::{ERIAO2MOScratch, adjoint, eri_ao2mo_hermitian_into, real2_as};
use crate::{AoData, NOCIScalar};

// Parent/sibling imports.
use super::super::WicksShared;
use super::super::build::WicksBuild;
use super::super::pairing::{SpinBranch, SpinPair};
use super::super::shared::update_fock_branches;
use super::super::types::{DiffSpinMeta, DiffSpinOffset, PairOffset, SameSpinMeta, SameSpinOffset};

/// Root-independent contractions for one active assignment `m_i`.
pub(in crate::elements::nonorthogonalwicks) struct FockFactors<T: NOCIScalar> {
    /// Fundamental contraction `M^{(m_i)}` in the AO basis.
    m: Array2<T>,
    /// Left coefficients `C_X` before the bra conjugation in the integral transform.
    cx: Array2<T>,
    /// Right coefficients `X_C` in contraction-column order.
    xc: Array2<T>,
}

/// Root-independent factors indexed by the first Fock column of a branch.
type Cache<T> = HashMap<usize, Vec<FockFactors<T>>>;

/// AO operators and the host slab shared by all ordered reference pairs.
pub(in crate::elements::nonorthogonalwicks) struct CpuWicksBuild<'a, T: NOCIScalar> {
    /// Number of orbitals in each contraction basis.
    nmo: usize,
    /// Overlap in the chemistry scalar type.
    s: Array2<T>,
    /// Core Hamiltonian in the chemistry scalar type.
    h: Array2<T>,
    /// AO two-electron integrals.
    eri: &'a Array4<f64>,
    /// Destination matrices and tensors in evaluator order.
    slab: &'a mut [T],
    /// Factors retained for subsequent selected NOCI roots.
    cache: Option<&'a mut Cache<T>>,
}

/// Same-spin contributions still needed by the mixed-spin build.
pub(in crate::elements::nonorthogonalwicks) struct SameSpinBuild<T: NOCIScalar> {
    /// Static factors shared with the Fock update.
    factors: Vec<FockFactors<T>>,
    /// Coulomb matrices retained before subtracting exchange.
    coulomb: Vec<Array2<T>>,
}

impl<T: NOCIScalar> FockFactors<T> {
    /// Construct `W = C_w \operatorname{diag}(w) C_x^\dagger` and add the exact-zero
    /// projectors to obtain `M^{(0)}=W+{}^{ww}P+{}^{xw}P` and `M^{(1)}={} ^{xw}P`.
    /// # Arguments:
    /// - `pair`: Paired occupied orbitals.
    /// - `branch`: Weights and zero count of this corner.
    /// # Returns
    /// - `Vec<Array2<T>>`: Only `M^{(0)}` when there are no exact zeros, otherwise both matrices.
    fn construct_m(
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
        m0 += &ket.dot(&adjoint(ket));
        m0 += &m1;
        vec![m0, m1]
    }

    /// Form `C_X=M^\dagger S C_{\text{row}}` and `X_C=M S C_{\text{col}}`.
    /// Only virtual columns receive the subtraction for `Y^{(0)}`.
    /// # Arguments:
    /// - `s`: AO overlap in the working scalar type.
    /// - `pair`: Paired orbitals and contraction row and column bases.
    /// - `branch`: One corner of the near-zero expansion.
    /// # Returns
    /// - `Vec<Self>`: Factors in assignment order.
    fn build_cx_xc(
        s: &Array2<T>,
        pair: &SpinPair<T>,
        branch: &SpinBranch<T>,
    ) -> Vec<Self> {
        let nocc = branch.scaled.ncols();
        let nvirt = pair.rowc.ncols() - nocc;

        Self::construct_m(pair, branch)
            .into_iter()
            .enumerate()
            .map(|(mi, m)| {
                // The row and column bases already select the required half of each parent.
                let mut cx = adjoint(&m).dot(s).dot(&pair.rowc);
                let mut xc = m.dot(s).dot(&pair.colc);

                if mi == 0 {
                    cx.slice_mut(s![.., ..nvirt])
                        .scaled_add(-T::one(), &pair.rowc.slice(s![.., ..nvirt]));
                    xc.slice_mut(s![.., nocc..])
                        .scaled_add(-T::one(), &pair.colc.slice(s![.., nocc..]));
                }

                Self { m, cx, xc }
            })
            .collect()
    }

    /// Contract `C_X^\dagger O X_C` for all active left and right assignments.
    /// # Arguments:
    /// - `factors`: Factors of a single spin corner.
    /// - `op`: One-body operator, `J-K` or the opposite-spin `J`.
    /// - `store`: Destination indexed by the left and right assignments.
    /// # Returns
    /// - `()`: Writes each active column matrix once.
    fn contract_columns(
        factors: &[Self],
        op: &Array2<T>,
        mut store: impl FnMut(usize, usize, Array2<T>),
    ) {
        for (i, left) in factors.iter().enumerate() {
            // The partial transformation is independent of the right assignment.
            let partial = adjoint(&left.cx).dot(op);
            for (j, right) in factors.iter().enumerate() {
                store(i, j, partial.dot(&right.xc));
            }
        }
    }

    /// Form the traces `\operatorname{Tr}(M O)` and one-column contractions of `O`.
    /// # Arguments:
    /// - `factors`: Factors for the active assignments.
    /// - `op`: AO core Hamiltonian or generalised Fock matrix.
    /// - `store`: Destination of each active column matrix.
    /// # Returns
    /// - `[T; 2]`: Scalar terms in assignment order, zero for an absent projector.
    fn construct_f_scalar(
        factors: &[Self],
        op: &Array2<T>,
        store: impl FnMut(usize, usize, Array2<T>),
    ) -> [T; 2] {
        let mut scalar = [T::zero(); 2];
        for (i, u) in factors.iter().enumerate() {
            scalar[i] = T::einsum_ba_ab(&u.m, op);
        }

        Self::contract_columns(factors, op, store);
        scalar
    }
}

impl<'a, T: NOCIScalar> CpuWicksBuild<'a, T> {
    /// Convert the one-body operators once for all reference pairs.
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
        cache: Option<&'a mut Cache<T>>,
    ) -> Self {
        Self {
            nmo,
            s: real2_as(&ao.s),
            h: real2_as(&ao.h),
            eri: &ao.eri_coul,
            slab,
            cache,
        }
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
    /// w-reference virtual orbitals. The returned matrices therefore contain the `{}^{xx}X`,
    /// `{}^{xx}Y`, `{}^{xw}Y`, `{}^{wx}X` and `{}^{ww}X` contractions required by
    /// the overlap contraction determinant.
    /// # Arguments:
    /// - `rowc`: Coefficients of the orbitals associated with the contraction determinant rows.
    /// - `colc`: Coefficients of the orbitals associated with the contraction determinant columns.
    /// - `s`: `AO overlap matrix \mathbf S.`
    /// - `gl_m`: `AO fundamental contraction {}^{xw}M^{(m_i)}.`
    /// - `subtract`: `Whether to construct Y^{(0)} by subtracting the AO overlap matrix.`
    /// # Returns
    /// - `(Array2<T>, Array2<T>, Array2<T>, Array2<T>)`: MO fundamental contractions
    ///   `X^{(m_i)}` and `Y^{(m_i)}`, followed by their AO forms
    ///   `X_{\mathrm{AO}}^{(m_i)}` and `Y_{\mathrm{AO}}^{(m_i)}`.
    fn construct_xy(
        rowc: &Array2<T>,
        colc: &Array2<T>,
        s: &Array2<T>,
        gl_m: &Array2<T>,
        subtract: bool,
    ) -> (Array2<T>, Array2<T>, Array2<T>, Array2<T>) {
        let xrdm = s.dot(gl_m).dot(s);
        let yrdm = if subtract { &xrdm - s } else { xrdm.clone() };

        let x = adjoint(rowc).dot(&xrdm).dot(colc);
        let y = if subtract {
            adjoint(rowc).dot(&yrdm).dot(colc)
        } else {
            x.clone()
        };

        (x, y, xrdm, yrdm)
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
    type Spin = SameSpinBuild<T>;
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
        let nmo = self.nmo;
        let m = branch.m;
        let factors = FockFactors::build_cx_xc(&self.s, pair, branch);
        let slab = &mut *self.slab;

        // Each branch starts with its matrices and ends with the allocated rank-four
        // tensors. Zero all unused projector slots and the initial Fock columns.
        if m == 0 {
            slab[off.x[0]..off.j[0]].fill(T::zero());
        } else {
            slab[off.ff[0][0]..off.v[0][0][0]].fill(T::zero());
        }
        for (mi, u) in factors.iter().enumerate() {
            let (x, y, xrdm, yrdm) =
                Self::construct_xy(&pair.rowc, &pair.colc, &self.s, &u.m, mi == 0);
            write2(slab, off.x[mi], &x);
            write2(slab, off.y[mi], &y);
            write2(slab, off.xrdm[mi], &xrdm);
            write2(slab, off.yrdm[mi], &yrdm);
        }

        // Store the replacement column at a fixed orbital label contiguously.
        let f0h = FockFactors::construct_f_scalar(&factors, &self.h, |i, j, block| {
            write2t(slab, off.fh[i][j], &block);
        });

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

            FockFactors::contract_columns(&factors, &jk, |i, j, block| {
                write2t(slab, off.v[i][j][k], &block);
            });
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
        tensor_blocks(slab, nmo, off.j_blocks())
            .into_par_iter()
            .for_each_init(
                || ERIAO2MOScratch::new(eri, nmo, nmo, nmo),
                |scratch, (dst, (mi, mj, mk, ml))| {
                    let mut blk = Array4::<T>::zeros((nmo, nmo, nmo, nmo));
                    let mut exch = Array4::<T>::zeros((nmo, nmo, nmo, nmo));
                    // Transform the direct two-electron contribution.
                    eri_ao2mo_hermitian_into(
                        eri,
                        &factors[mi].cx,
                        &factors[mj].xc,
                        &factors[mk].cx,
                        &factors[ml].xc,
                        blk.view_mut(),
                        scratch,
                    );
                    // Transform the exchange contribution with the second pair of excitation indices interchanged.
                    eri_ao2mo_hermitian_into(
                        eri,
                        &factors[mi].cx,
                        &cx_conj[mk],
                        &xc_conj[mj],
                        &factors[ml].xc,
                        exch.view_mut(),
                        scratch,
                    );
                    write4ijrc(dst, &blk, &exch);
                },
            );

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
        aa: &SameSpinBuild<T>,
        bb: &SameSpinBuild<T>,
        off: &DiffSpinOffset,
    ) -> Result<DiffSpinMeta<T>, Infallible> {
        let eri = self.eri;
        let nmo = self.nmo;
        let slab = &mut *self.slab;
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
            FockFactors::contract_columns(a, op, |i, k, block| {
                write2t(slab, off.vab[i][j][k], &block);
            });
        }
        for (i, op) in aa.coulomb.iter().enumerate() {
            FockFactors::contract_columns(b, op, |j, k, block| {
                write2t(slab, off.vba[j][i][k], &block);
            });
        }

        // Construct the different-spin two-column intermediates:
        // `{}^{\chi_\eta\chi_z,\chi_\xi\chi_y}\mathcal{II}_{\eta z,\xi y}`
        // `[C,A,D,B]^{(m_{\alpha 0},m_{\alpha z},m_{\beta 0},m_{\beta y})}`
        // ` = \sum_{pqrs}{}^x v_{pqrs}{}^{\chi_\eta x}C_{\alpha,\eta p}^{(m_{\alpha 0})}`
        // `{}^{x\chi_z}A_{\alpha,rz}^{(m_{\alpha z})}`
        // `{}^{\chi_\xi x}D_{\beta,\xi q}^{(m_{\beta 0})}`
        // `{}^{x\chi_y}B_{\beta,sy}^{(m_{\beta y})}`. There is no different-spin exchange.
        tensor_blocks(slab, nmo, off.iiab_blocks())
            .into_par_iter()
            .for_each_init(
                || ERIAO2MOScratch::new(eri, nmo, nmo, nmo),
                |scratch, (dst, (i, k, j, l))| {
                    // The last product already has the evaluator's [r,c,i,j] ordering.
                    let block = ArrayViewMut4::from_shape((nmo, nmo, nmo, nmo), dst)
                        .expect("One complete mixed-spin tensor");
                    eri_ao2mo_hermitian_into(
                        eri, &a[i].cx, &a[k].xc, &b[j].cx, &b[l].xc, block, scratch,
                    );
                },
            );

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
        let nn2 = self.nmo * self.nmo;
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

/// Split the slab at the ordered offsets before transforming independent tensors in parallel.
/// # Arguments:
/// - `slab`: Host storage.
/// - `nmo`: Number of molecular orbitals on each tensor axis.
/// - `blocks`: Allocated offsets and their assignment labels in increasing slab order.
/// # Returns
/// - Non-overlapping output slices paired with their assignments.
fn tensor_blocks<T, A>(
    mut slab: &mut [T],
    nmo: usize,
    blocks: impl Iterator<Item = (usize, A)>,
) -> Vec<(&mut [T], A)> {
    let mut out = Vec::new();
    let mut start = 0;
    for (at, assignments) in blocks {
        let (tensor, rest) = slab[at - start..].split_at_mut(nmo.pow(4));
        out.push((tensor, assignments));
        slab = rest;
        start = at + nmo.pow(4);
    }
    out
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

/// Store a matrix constructed in `[r,z]` order in transposed `[z,r]` order. The entries of a
/// replacement column with fixed z are then contiguous and may be read as `slice[z * n + r]`.
/// # Arguments:
/// - `slab`: Contiguous tensor storage.
/// - `off`: Offset of the first stored matrix entry in units of `T`.
/// - `a`: Matrix to transpose into the slab.
/// # Returns
/// - `()`: Writes the transposed matrix into the tensor slab.
fn write2t<T: NOCIScalar>(
    slab: &mut [T],
    off: usize,
    a: &Array2<T>,
) {
    let (nr, nc) = a.dim();
    let src = a.as_slice().expect("Array2 must be contiguous");
    let dst = &mut slab[off..off + nr * nc];

    for r in 0..nr {
        let src_row = &src[r * nc..(r + 1) * nc];
        for c in 0..nc {
            dst[c * nr + r] = src_row[c];
        }
    }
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
    let overlap = real2_as::<T>(s);
    let result: Result<(), Infallible> = update_fock_branches(
        &mut wicks.view,
        &mut wicks.factors.cpu,
        parents,
        s,
        tol,
        |pair, branch| Ok(FockFactors::build_cx_xc(&overlap, pair, branch)),
        |alpha, u, off, columns| {
            let op = if alpha { fa } else { fb };
            let f0 = FockFactors::construct_f_scalar(u, op, |i, j, block| {
                write2t(columns, off.ff[i][j] - off.ff[0][0], &block);
            });
            Ok(f0)
        },
    );
    let Ok(()) = result;
}
