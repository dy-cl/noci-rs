// elements/nonorthogonalwicks/pairing.rs
//! Löwdin pairing and the near-zero expansion shared by the CPU and GPU builders.

// External crate imports.
use ndarray::{Array1, Array2, Axis, s};
use ndarray_linalg::{Determinant, SVD};

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::{Bits, ParentDeterminant};
use crate::elements::occ_coeffs;
use crate::input::Spin;
use crate::maths::{adjoint, real2_as};

/// `Nonzero occupied-orbital singular values {}^{xw}\tilde S_k below this value are near-zero.`
/// A near-zero pair would put `\tilde S_k^{-1}` into the fundamental contractions, and the large
/// terms it generates cancel in the matrix elements. Every matrix element is affine in
/// `t_k = \tilde S_k^{-1}`, because the rank-one contribution of pair k vanishes whenever it enters
/// two contractions, so it is evaluated exactly from the corners `t_k = 0` and `t_k = 1`:
/// `\tilde S_k F(t_k = \tilde S_k^{-1}) = (\tilde S_k - 1) F(0) + F(1)`.
/// Both corners have `O(1)` intermediates.
pub(crate) const SINGULARTOL: f64 = 1e-1;

/// Symmetry-unique distributions of zero-overlap orbital pairs over the four contractions
/// `in the same-spin \mathcal J intermediate. The symmetry`
/// `{}^{\chi_\eta\chi_z,\chi_\xi\chi_y}\mathcal J_{\eta z,\xi y}^{(m_1,m_2,m_3,m_4)}`
/// ` = {}^{\chi_\xi\chi_y,\chi_\eta\chi_z}\mathcal J_{\xi y,\eta z}^{(m_3,m_4,m_1,m_2)}`
/// `reduces the 16 possible combinations with m_i \in \{0,1\} to the ten combinations stored here.`
pub(crate) const SAMESPINJBRANCHES: [(usize, usize, usize, usize); 10] = [
    (0, 0, 0, 0),
    (0, 0, 0, 1),
    (0, 0, 1, 0),
    (0, 0, 1, 1),
    (0, 1, 0, 1),
    (0, 1, 1, 0),
    (0, 1, 1, 1),
    (1, 0, 1, 0),
    (1, 0, 1, 1),
    (1, 1, 1, 1),
];

/// Paired orbitals shared by all corners of one ordered reference pair and spin.
pub(crate) struct SpinPair<T: NOCIScalar> {
    /// Row orbitals `(V_x,O_w)` of the contraction determinant.
    pub(super) rowc: Array2<T>,
    /// Column orbitals `(O_x,V_w)` of the contraction determinant.
    pub(super) colc: Array2<T>,
    /// Singular values of the occupied orbital overlap.
    tilde_s_occ: Array1<f64>,
    /// Paired occupied ket orbitals `{}^w C V`.
    pub(super) g_tilde_c_occ: Array2<T>,
    /// Paired occupied bra orbitals `{}^x C U`.
    pub(super) l_tilde_c_occ: Array2<T>,
    /// Phase `\det(U)\det(V)^*` from rotating the two determinants.
    pub(super) phase: T,
    /// Singular values at or below this tolerance contribute to `P`.
    tol: f64,
}

/// Weights of one corner of the near-zero expansion.
pub(super) struct SpinBranch<T: NOCIScalar> {
    /// Ket coefficients weighted by the inverse overlaps entering `W`.
    pub(super) scaled: Array2<T>,
    /// Ket and bra columns of exactly zero pairs, present only when `m>0`.
    pub(super) projectors: Option<(Array2<T>, Array2<T>)>,
    /// Reduced overlap of the corner before applying the orbital phase.
    pub(super) tilde_s_prod: f64,
    /// Number of exactly zero pairs contributing to `P`.
    pub(super) m: usize,
}

impl<T: NOCIScalar> SpinPair<T> {
    /// Pair occupied orbitals once for every corner in this spin sector.
    /// # Arguments:
    /// - `s_munu`: AO overlap.
    /// - `g`, `l`: Ket and bra parents.
    /// - `spin`: One spin sector.
    /// - `tol`: Zero-overlap tolerance.
    /// # Returns
    /// - `Self`: Orbital data for the same-spin contractions.
    pub(super) fn new(
        s_munu: &Array2<f64>,
        g: &ParentDeterminant<T>,
        l: &ParentDeterminant<T>,
        spin: Spin,
        tol: f64,
    ) -> Self {
        // Extract the selected spin orbital coefficients and numbers of occupied orbitals for
        // the bra reference x and ket reference w.
        let (g_c, go, l_c, lo) = match spin {
            Spin::Alpha => (g.ca.as_ref(), g.oa, l.ca.as_ref(), l.oa),
            Spin::Beta => (g.cb.as_ref(), g.ob, l.cb.as_ref(), l.ob),
            Spin::Both => panic!("SameSpinBuild requires either alpha or beta spin, not both."),
        };

        // Construct the orbital spaces used for the rows and columns of the excitation
        // contraction determinant. The row space is `V_x \cup O_w`, corresponding to the
        // annihilation operators, while the column space is `O_x \cup V_w`, corresponding
        // to the creation operators.
        let nocc = lo.count_ones() as usize;
        let (rowc, colc) = contraction_orbitals(l_c, g_c, nocc);

        // Extract the occupied orbitals required to construct the reference-pair
        // occupied orbital overlap matrix.
        let l_c_occ = occ_coeffs(l_c, lo);
        let g_c_occ = occ_coeffs(g_c, go);

        // Singular-value decompose the occupied orbital overlap matrix and rotate the
        // occupied orbitals into the Löwdin paired basis.
        let (tilde_s_occ, g_tilde_c_occ, l_tilde_c_occ, phase) =
            Self::perform_ortho_and_svd_and_rotate(s_munu, &l_c_occ, &g_c_occ);

        Self {
            rowc,
            colc,
            tilde_s_occ,
            g_tilde_c_occ,
            l_tilde_c_occ,
            phase,
            tol,
        }
    }

    /// Select the inverse overlaps entering `W` and the scalar multiplying this corner.
    /// # Arguments:
    /// - `self`: Paired occupied orbitals.
    /// - `branch`: Bit mask selecting near-zero pairs with unit weight.
    /// # Returns
    /// - `SpinBranch`: Weights, reduced overlap and exact zero count.
    pub(super) fn branch(
        &self,
        branch: usize,
    ) -> SpinBranch<T> {
        let (zeros, removed, unit) = branch_pairs(&self.tilde_s_occ, self.tol, branch);

        // A removed pair contributes `\tilde S_k-1` to the prefactor. A unit pair
        // contributes only its projector. Exact zeros enter `P` independently of the corner.
        let mut tilde_s_prod = 1.;
        let mut scaled = self.g_tilde_c_occ.clone();
        for (k, &s) in self.tilde_s_occ.iter().enumerate() {
            let weight = if zeros.contains(&k) {
                0.
            } else if removed.contains(&k) {
                tilde_s_prod *= s - 1.;
                0.
            } else if unit.contains(&k) {
                1.
            } else {
                tilde_s_prod *= s;
                s.recip()
            };

            let w = <T as From<f64>>::from(weight);
            scaled.column_mut(k).mapv_inplace(|z| z * w);
        }

        // Both projectors use the same zero-pair ket columns.
        let projectors = (!zeros.is_empty()).then(|| {
            (
                self.g_tilde_c_occ.select(Axis(1), &zeros),
                self.l_tilde_c_occ.select(Axis(1), &zeros),
            )
        });

        SpinBranch {
            scaled,
            projectors,
            tilde_s_prod,
            m: zeros.len(),
        }
    }

    /// Count the zero-overlap and near-zero occupied orbital pairs without constructing the Löwdin
    /// paired orbitals.
    /// `The singular values of {}^{xw}\mathbf S_{\mathrm{occ}} = ({}^x\mathbf C_{\mathrm{occ}})^\dagger`
    /// `\mathbf S {}^w\mathbf C_{\mathrm{occ}} are sufficient to determine m. The singular vectors and rotated`
    /// occupied coefficients are therefore not constructed. This is used before allocating the intermediate
    /// `slab so that storage is reserved only for reachable \mathcal J and \mathcal{II} branches.`
    /// # Arguments:
    /// - `s_munu`: AO overlap matrix.
    /// - `g_c`: `Ket-reference MO coefficient matrix {}^w\mathbf C.`
    /// - `go`: Ket-reference occupation bitstring.
    /// - `l_c`: `Bra-reference MO coefficient matrix {}^x\mathbf C.`
    /// - `lo`: Bra-reference occupation bitstring.
    /// - `tol`: `Singular values satisfying |{}^{xw}\tilde S_i| \leq \mathtt{tol} are treated as zero.`
    /// # Returns
    /// - `(usize, usize)`: Number m of zero-overlap orbital pairs and number of near-zero pairs.
    pub(crate) fn count_zero_overlap_pairs(
        s_munu: &Array2<f64>,
        g_c: &Array2<T>,
        go: Bits,
        l_c: &Array2<T>,
        lo: Bits,
        tol: f64,
    ) -> (usize, usize) {
        let l_c_occ = occ_coeffs(l_c, lo);
        let g_c_occ = occ_coeffs(g_c, go);
        let xw_s = Self::occupied_overlap(s_munu, &l_c_occ, &g_c_occ);
        let (_, s, _) = xw_s.svd(false, false).unwrap();
        let (zeros, removed, _) = branch_pairs(&s, tol, 0);
        (zeros.len(), removed.len())
    }

    /// Construct the occupied orbital overlap matrix between the reference determinants.
    /// `The matrix is: {}^{xw}\mathbf S_{\mathrm{occ}} = ({}^x\mathbf C_{\mathrm{occ}})^\dagger`
    /// `\mathbf S {}^w\mathbf C_{\mathrm{occ}}.`
    /// # Arguments:
    /// - `s_munu`: `AO overlap matrix \mathbf S.`
    /// - `l_c_occ`: `Occupied coefficient matrix {}^x\mathbf C_{\mathrm{occ}} of the bra reference.`
    /// - `g_c_occ`: `Occupied coefficient matrix {}^w\mathbf C_{\mathrm{occ}} of the ket reference.`
    /// # Returns
    /// - `Array2<T>`: `Occupied orbital overlap matrix {}^{xw}\mathbf S_{\mathrm{occ}}.`
    fn occupied_overlap(
        s_munu: &Array2<f64>,
        l_c_occ: &Array2<T>,
        g_c_occ: &Array2<T>,
    ) -> Array2<T> {
        let s = real2_as::<T>(s_munu);
        adjoint(l_c_occ).dot(&s).dot(g_c_occ)
    }

    /// Singular-value decompose the occupied orbital overlap matrix and construct the Löwdin paired occupied orbitals.
    /// The occupied orbital overlap matrix is decomposed as:
    /// `{}^{xw}\mathbf S_{\mathrm{occ}} = \mathbf U {}^{xw}\tilde{\mathbf S}_{\mathrm{occ}} \mathbf V^\dagger.`
    /// The paired occupied coefficient matrices are:
    /// `{}^x\tilde{\mathbf C}_{\mathrm{occ}} = {}^x\mathbf C_{\mathrm{occ}}\mathbf U,`
    /// `{}^w\tilde{\mathbf C}_{\mathrm{occ}} = {}^w\mathbf C_{\mathrm{occ}}\mathbf V.`
    /// These satisfy:
    /// `({}^x\tilde{\mathbf C}_{\mathrm{occ}})^\dagger \mathbf S {}^w\tilde{\mathbf C}_{\mathrm{occ}}`
    /// ` = {}^{xw}\tilde{\mathbf S}_{\mathrm{occ}}`.
    /// The phase introduced into the determinant overlap by the occupied orbital rotations is:
    /// `\phi^{xw} = \det(\mathbf U)\det(\mathbf V)^*.`
    /// # Arguments:
    /// - `s_munu`: `AO overlap matrix \mathbf S.`
    /// - `l_c_occ`: `Occupied coefficient matrix {}^x\mathbf C_{\mathrm{occ}} of the bra reference.`
    /// - `g_c_occ`: `Occupied coefficient matrix {}^w\mathbf C_{\mathrm{occ}} of the ket reference.`
    /// # Returns
    /// - `(Array1<f64>, Array2<T>, Array2<T>, T)`: Singular values, paired occupied
    ///   coefficients for `w`, paired occupied coefficients for `x`, and phase `\phi^{xw}`.
    pub fn perform_ortho_and_svd_and_rotate(
        s_munu: &Array2<f64>,
        l_c_occ: &Array2<T>,
        g_c_occ: &Array2<T>,
    ) -> (Array1<f64>, Array2<T>, Array2<T>, T) {
        // Construct `{}^{xw}\mathbf S_{\mathrm{occ}}` in the original occupied orbital bases.
        let xw_s = Self::occupied_overlap(s_munu, l_c_occ, g_c_occ);
        // Singular-value decompose the occupied orbital overlap matrix.
        let (u, xw_tilde_s, v_dag) = xw_s.svd(true, true).unwrap();
        let u = u.unwrap();
        let v = adjoint(&v_dag.unwrap());

        // Rotate both occupied spaces into the Löwdin paired basis.
        let l_tilde_c = l_c_occ.dot(&u);
        let g_tilde_c = g_c_occ.dot(&v);

        // Calculate the phase required to recover the original determinant overlap
        // from the product of the paired-orbital singular values.
        let det_u = u.det().unwrap();
        let det_v = v.det().unwrap();
        let ph = det_u * det_v.conj();

        (xw_tilde_s, g_tilde_c, l_tilde_c, ph)
    }
}

/// Partition the Löwdin-paired occupied orbitals for one near-zero corner. Pairs with
/// `|\tilde S_k| \le \mathtt{tol}` are zero-overlap pairs. The `j`-th near-zero pair,
/// `\mathtt{tol} < |\tilde S_k| <` `SINGULARTOL`, enters the fundamental contractions with unit
/// weight in place of `\tilde S_k^{-1}` when bit `j` of `branch` is set, and is removed
/// otherwise.
/// # Arguments:
/// - `tilde_s`: `Singular values {}^{xw}\tilde S_k of the occupied orbital overlap matrix.`
/// - `tol`: `Singular values satisfying |\tilde S_k| \le \mathtt{tol} are treated as zero.`
/// - `branch`: Bit mask selecting the near-zero pairs with unit weight.
/// # Returns
/// - `(Vec<usize>, Vec<usize>, Vec<usize>)`: Zero-overlap pairs, removed near-zero pairs and
///   near-zero pairs with unit weight.
pub(crate) fn branch_pairs(
    tilde_s: &Array1<f64>,
    tol: f64,
    branch: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut zeros = Vec::new();
    let mut removed = Vec::new();
    let mut unit = Vec::new();
    let mut j = 0;

    // Only near-zero pairs consume bits. Exact zeros are present in every corner.
    for (k, &sk) in tilde_s.iter().enumerate() {
        if sk.abs() <= tol {
            zeros.push(k);
        } else if sk.abs() < SINGULARTOL {
            if (branch >> j) & 1 == 1 {
                unit.push(k);
            } else {
                removed.push(k);
            }

            j += 1;
        }
    }

    (zeros, removed, unit)
}

/// Construct the orbital coefficient matrices associated with contraction-determinant rows and
/// columns.
/// For a matrix element
/// `\langle{}^x\Psi_{i\cdots}^{a\cdots}|\hat O|{}^w\Psi_{j\cdots}^{b\cdots}\rangle,`
/// the rows correspond to annihilation operators `{}^x\hat b_a,\ldots` and
/// `{}^w\hat b_j,\ldots`, while columns correspond to creation operators
/// `{}^x\hat b_i^\dagger,\ldots` and `{}^w\hat b_b^\dagger,\ldots`. Thus
/// `\mathbf C_{\mathrm{row}} = ({}^x\mathbf C_{\mathrm{vir}},{}^w\mathbf C_{\mathrm{occ}})`
/// and
/// `\mathbf C_{\mathrm{col}} = ({}^x\mathbf C_{\mathrm{occ}},{}^w\mathbf C_{\mathrm{vir}})`.
/// # Arguments:
/// - `l_c`: `Bra-reference molecular-orbital coefficients {}^x\mathbf C.`
/// - `g_c`: `Ket-reference molecular-orbital coefficients {}^w\mathbf C.`
/// - `nocc`: Number of occupied orbitals in this spin space.
/// # Returns
/// - `(Array2<T>, Array2<T>)`: Orbital coefficient matrices associated with the contraction
///   determinant rows and columns.
pub(in crate::elements::nonorthogonalwicks) fn contraction_orbitals<T: NOCIScalar>(
    l_c: &Array2<T>,
    g_c: &Array2<T>,
    nocc: usize,
) -> (Array2<T>, Array2<T>) {
    let nbas = l_c.nrows();
    let nmo = l_c.ncols();
    let nvirt = nmo - nocc;

    let mut rowc = Array2::<T>::zeros((nbas, nmo));
    let mut colc = Array2::<T>::zeros((nbas, nmo));

    // Rows annihilate a bra virtual or a ket occupied orbital.
    rowc.slice_mut(s![.., 0..nvirt])
        .assign(&l_c.slice(s![.., nocc..nmo]));
    rowc.slice_mut(s![.., nvirt..nmo])
        .assign(&g_c.slice(s![.., 0..nocc]));

    // Columns create a bra occupied or a ket virtual orbital.
    colc.slice_mut(s![.., 0..nocc])
        .assign(&l_c.slice(s![.., 0..nocc]));
    colc.slice_mut(s![.., nocc..nmo])
        .assign(&g_c.slice(s![.., nocc..nmo]));

    (rowc, colc)
}
