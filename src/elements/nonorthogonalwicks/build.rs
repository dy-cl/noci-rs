// elements/nonorthogonalwicks/build.rs
//! Construction of Löwdin-paired nonorthogonal Wick intermediates.

#[cfg(feature = "gpu")]
mod device;

// Restricted type re-exports.
#[cfg(feature = "gpu")]
pub(super) use device::{DeviceFockFactors, DeviceWicksBuild};

// Restricted function re-exports.
#[cfg(feature = "gpu")]
pub(super) use device::update_wicks_fock_device;

// External crate imports.
use ndarray::{Array2, Array4, Axis, Zip, s};
use rayon::prelude::*;

// Crate-root imports.
use crate::maths::{ERIAO2MOScratch, adjoint, eri_ao2mo_hermitian_into, real2_as};
use crate::{AoData, NOCIScalar};

// Parent/sibling imports.
use super::pairing::{SAMESPINJBRANCHES, SpinBranch, SpinPair};

/// Root-independent contractions for one active assignment `m_i`.
pub(super) struct FockFactors<T: NOCIScalar> {
    /// Fundamental contraction `M^{(m_i)}` in the AO basis.
    m: Array2<T>,
    /// Left coefficients `C_X` before the bra conjugation in the integral transform.
    cx: Array2<T>,
    /// Right coefficients `X_C` in contraction-column order.
    xc: Array2<T>,
}

/// One-column intermediates with three binary assignments.
type Columns<T> = [[[Array2<T>; 2]; 2]; 2];

/// Precomputed same-spin intermediates for a pair of non-orthogonal reference determinants.
pub struct SameSpinBuild<T: NOCIScalar> {
    /// `Fundamental contraction matrices X^{(m_i)} for m_i = 0 and m_i = 1.`
    pub x: [Array2<T>; 2],
    /// `Fundamental contraction matrices Y^{(m_i)} for m_i = 0 and m_i = 1.`
    pub y: [Array2<T>; 2],
    /// `Fundamental contraction matrices X^{(m_i)} represented in the external RDM basis.`
    pub xrdm: [Array2<T>; 2],
    /// `Fundamental contraction matrices Y^{(m_i)} represented in the external RDM basis.`
    pub yrdm: [Array2<T>; 2],
    /// `Scalar Hamiltonian one-body intermediates {}^x F_0^{(m_i)}.`
    pub f0h: [T; 2],
    /// `Hamiltonian one-body intermediates {}^{\chi_r\chi_z}\mathcal F_{rz}^{(m_i,m_j)}.`
    pub fh: [[Array2<T>; 2]; 2],
    /// `Scalar same-spin two-body intermediates {}^x V_0^{(m_i,m_j)}.`
    pub v0: [T; 3],
    /// `Same-spin one-column intermediates {}^{\chi_\eta\chi_z}\mathcal V_{\eta z}^{(m_i,m_j,m_k)}.`
    pub v: [[[Array2<T>; 2]; 2]; 2],
    /// Sparse symmetry-reduced same-spin two-column intermediates. Each entry contains the
    /// `SAMESPINJBRANCHES` slot and corresponding
    /// `{}^{\chi_\eta\chi_z,\chi_\xi\chi_y}\mathcal J` tensor, with unreachable branches omitted.
    pub j: Vec<(usize, Array4<T>)>,
    /// Product of the non-zero singular values forming the magnitude of the reduced overlap.
    pub tilde_s_prod: f64,
    /// Phase of the reduced overlap arising from the occupied orbital rotations.
    pub phase: T,
    /// Number m of zero-overlap orbital pairs.
    pub m: usize,
    /// Number of molecular orbitals in one reference orbital set.
    pub nmo: usize,
    /// Factors shared by the one- and two-body contractions and subsequent Fock updates.
    pub(super) factors: Vec<FockFactors<T>>,
    /// Coulomb matrices `J[M^{(m_i)}]` reused in each opposite-spin corner.
    coulomb: Vec<Array2<T>>,
}

/// `Distribution (m_{\alpha 0},m_{\alpha z},m_{\beta 0},m_{\beta y}) associated with a stored`
/// `different-spin \mathcal{II} intermediate.`
type IIMask = (usize, usize, usize, usize);

/// Different-spin `\mathcal{II}` intermediate stored together with its distribution of
/// zero-overlap orbital pairs.
type IIABBlock<T> = (IIMask, Array4<T>);

/// Precomputed different-spin two-body intermediates for a pair of non-orthogonal reference determinants.
pub struct DiffSpinBuild<T: NOCIScalar> {
    /// `Scalar different-spin intermediates {}^x V_{\alpha\beta,0}^{(m_{\alpha 0},m_{\beta 0})}.`
    pub vab0: [[T; 2]; 2],
    /// `Alpha-spin column intermediates \mathcal V^\alpha stored as`
    /// `vab[m_{\alpha 0}][m_{\beta 0}][m_{\alpha z}].`
    pub vab: [[[Array2<T>; 2]; 2]; 2],
    /// Scalar different-spin intermediates
    /// `{}^x V_{\alpha\beta,0}^{(m_{\alpha 0},m_{\beta 0})}`, stored with the beta-spin
    /// assignment first.
    pub vba0: [[T; 2]; 2],
    /// `Beta-spin column intermediates \mathcal V^\beta stored as`
    /// `vba[m_{\beta 0}][m_{\alpha 0}][m_{\beta y}].`
    pub vba: [[[Array2<T>; 2]; 2]; 2],
    /// `Different-spin \mathcal{II} intermediates indexed by`
    /// `(m_{\alpha 0},m_{\alpha z},m_{\beta 0},m_{\beta y}).`
    pub iiab: Vec<IIABBlock<T>>,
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
    pub(super) fn build_cx_xc(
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
    pub(super) fn construct_f_scalar(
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

impl<T: NOCIScalar> SameSpinBuild<T> {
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
    /// - `ao`: AO overlap matrix and one- and two-electron integrals.
    /// - `pair`: Shared paired orbitals of this spin.
    /// - `branch`: Near-zero weights and reduced overlap.
    /// # Returns
    /// - `Self`: Same-spin intermediates, including factors for the mixed-spin build.
    pub(super) fn new(
        ao: &AoData,
        pair: &SpinPair<T>,
        branch: SpinBranch<T>,
    ) -> Self {
        let eri = &ao.eri_coul;
        let s = real2_as::<T>(&ao.s);
        let nmo = pair.rowc.ncols();
        let nbas = s.nrows();
        let m = branch.m;

        // The evaluator addresses both slots. Leave the second slot zero when `P` vanishes.
        let factors = FockFactors::build_cx_xc(&s, pair, &branch);
        let zeros = || Array2::<T>::zeros((nmo, nmo));
        let mut x = std::array::from_fn(|_| zeros());
        let mut y = std::array::from_fn(|_| zeros());
        let mut xrdm = std::array::from_fn(|_| Array2::zeros((nbas, nbas)));
        let mut yrdm = std::array::from_fn(|_| Array2::zeros((nbas, nbas)));

        for (mi, u) in factors.iter().enumerate() {
            (x[mi], y[mi], xrdm[mi], yrdm[mi]) =
                Self::construct_xy(&pair.rowc, &pair.colc, &s, &u.m, mi == 0);
        }

        // The core Hamiltonian and the generalised Fock operator use the same contractions.
        let mut fh = std::array::from_fn(|_| std::array::from_fn(|_| zeros()));
        let f0h = FockFactors::construct_f_scalar(&factors, &real2_as(&ao.h), |i, j, block| {
            fh[i][j] = block
        });

        // Keep `J` for the opposite spin. Only the same-spin terms require exchange.
        let mut coulomb = Vec::with_capacity(factors.len());
        let mut v0 = [T::zero(); 3];
        let mut v: Columns<T> =
            std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| zeros())));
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

            FockFactors::contract_columns(&factors, &jk, |i, j, block| v[i][j][k] = block);
        }

        // Construct the same-spin two-column intermediates
        // `{}^{\chi_\eta\chi_z,\chi_\xi\chi_y}\mathcal J_{\eta z,\xi y}^{(m_1,m_2,m_3,m_4)}`
        // `[\mathcal C,\mathcal A,\mathcal D,\mathcal B]`. The direct and exchange AO-integral
        // transformations are evaluated separately and then antisymmetrised. Only the ten
        // symmetry-unique distributions in `SAMESPINJBRANCHES` are stored, and branches
        // requiring more than `m` assigned zero-overlap orbital pairs are omitted.
        let combos: Vec<(usize, (usize, usize, usize, usize))> = SAMESPINJBRANCHES
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, branch)| branch.0 + branch.1 + branch.2 + branch.3 <= m)
            .collect();
        // The exchange transformation pairs the two row-side `\mathcal C` and the two column-side
        // `\mathcal A` factors, so pass conjugated copies to conjugate both `\mathcal C` factors
        // and neither `\mathcal A` factor.
        let cx_conj: Vec<_> = factors.iter().map(|u| u.cx.mapv(|z| z.conj())).collect();
        let xc_conj: Vec<_> = factors.iter().map(|u| u.xc.mapv(|z| z.conj())).collect();
        let j: Vec<(usize, Array4<T>)> = combos
            .into_par_iter()
            .map_init(
                || ERIAO2MOScratch::new(eri, nmo, nmo, nmo),
                |scratch, (slot, (mi, mj, mk, ml))| {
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
                    // Antisymmetrise the transformed integrals to give the same-spin
                    // direct-minus-exchange intermediate, `blk_{pqrs} -= exch_{prqs}`.
                    Zip::from(&mut blk)
                        .and(&exch.view().permuted_axes([0, 2, 1, 3]))
                        .par_for_each(|b, &e| *b -= e);
                    (slot, blk)
                },
            )
            .collect();

        Self {
            x,
            y,
            xrdm,
            yrdm,
            f0h,
            fh,
            v0,
            v,
            j,
            tilde_s_prod: branch.tilde_s_prod,
            phase: pair.phase,
            m,
            nmo,
            factors,
            coulomb,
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

impl<T: NOCIScalar> DiffSpinBuild<T> {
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
    /// - `ao`: AO overlap matrix and two-electron integrals.
    /// - `g`: `Ket reference determinant |{}^w\Psi\rangle.`
    /// - `aa`, `bb`: Same-spin factors and Coulomb contractions of this combination.
    /// # Returns
    /// - `Self`: Scalar, one-column and two-column mixed-spin intermediates.
    pub(super) fn new(
        ao: &AoData,
        aa: &SameSpinBuild<T>,
        bb: &SameSpinBuild<T>,
    ) -> Self {
        let eri = &ao.eri_coul;
        let nmo = aa.nmo;
        let (ma, mb) = (aa.m, bb.m);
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
        let columns = || {
            std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| Array2::<T>::zeros((nmo, nmo))))
            })
        };
        let mut vab: Columns<T> = columns();
        let mut vba: Columns<T> = columns();
        for (j, op) in bb.coulomb.iter().enumerate() {
            FockFactors::contract_columns(a, op, |i, k, block| vab[i][j][k] = block);
        }
        for (i, op) in aa.coulomb.iter().enumerate() {
            FockFactors::contract_columns(b, op, |j, k, block| vba[j][i][k] = block);
        }

        // Construct the different-spin two-column intermediates:
        // `{}^{\chi_\eta\chi_z,\chi_\xi\chi_y}\mathcal{II}_{\eta z,\xi y}`
        // `[C,A,D,B]^{(m_{\alpha 0},m_{\alpha z},m_{\beta 0},m_{\beta y})}`
        // ` = \sum_{pqrs}{}^x v_{pqrs}{}^{\chi_\eta x}C_{\alpha,\eta p}^{(m_{\alpha 0})}`
        // `{}^{x\chi_z}A_{\alpha,rz}^{(m_{\alpha z})}`
        // `{}^{\chi_\xi x}D_{\beta,\xi q}^{(m_{\beta 0})}`
        // `{}^{x\chi_y}B_{\beta,sy}^{(m_{\beta y})}`. There is no different-spin exchange.
        let combos: Vec<(usize, usize, usize, usize)> = (0..2)
            .flat_map(|ma0| {
                (0..2).flat_map(move |maz| {
                    (0..2).flat_map(move |mb0| {
                        (0..2).filter_map(move |mby| {
                            if ma0 + maz <= ma && mb0 + mby <= mb {
                                Some((ma0, maz, mb0, mby))
                            } else {
                                None
                            }
                        })
                    })
                })
            })
            .collect();

        // Transform the AO two-electron integrals for each allowed distribution of zero-overlap orbital pairs.
        let iiab: Vec<IIABBlock<T>> = combos
            .into_par_iter()
            .map_init(
                || ERIAO2MOScratch::new(eri, nmo, nmo, nmo),
                |scratch, (ma0, maz, mb0, mby)| {
                    let mut blk = Array4::<T>::zeros((nmo, nmo, nmo, nmo));
                    eri_ao2mo_hermitian_into(
                        eri,
                        &a[ma0].cx,
                        &a[maz].xc,
                        &b[mb0].cx,
                        &b[mby].xc,
                        blk.view_mut(),
                        scratch,
                    );
                    ((ma0, maz, mb0, mby), blk)
                },
            )
            .collect();

        Self {
            vab0,
            vab,
            vba0,
            vba,
            iiab,
        }
    }
}
