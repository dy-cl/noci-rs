// noci/cpu/matrix.rs

#[cfg(feature = "gpu")]
#[path = "../gpu/matrix.rs"]
mod device;

// Crate-visible type re-exports.
#[cfg(feature = "gpu")]
pub(crate) use device::{DeviceNOCIRows, DeviceOverlapRows};

// Standard library imports.
use std::time::{Duration, Instant};

// External crate imports.
use ndarray::{Array1, Array2, Axis};
use rayon::prelude::*;

// Crate-root imports.
use crate::AoData;
use crate::NOCIScalar;
use crate::determinant::{DeterminantState, NOCIIndex, NOCISpace};
#[cfg(feature = "gpu")]
use crate::elements::DeviceOrthogonal;
use crate::elements::PairOperator;
#[cfg(feature = "gpu")]
use crate::elements::nonorthogonalwicks::WicksShared;
use crate::elements::nonorthogonalwicks::{WickScratchSpin, WicksView};
use crate::elements::{DetPair, HamiltonianOverlap, MOCache, NOCIData, Overlap};
use crate::elements::{calculate_pairs, calculate_pairs_dense, compare_pairs_wicks_naive};
use crate::input::Input;
use crate::maths::general_evp;
use crate::time_call;
use crate::utils::print_array2_indexed;
use crate::write::write_hs_matrices;

/// Locate row `i` in the packed upper triangle, including the diagonal.
/// Its offset is the sum of the preceding row lengths, `\sum_{j=0}^{i-1} (n-j) = i(2n-i+1)/2`.
/// # Arguments:
/// - `n`: Order of the square matrix.
/// - `row`: Row index, or `n` for the end of the packed storage.
/// # Returns
/// - `usize`: Offset in scalars.
pub(crate) fn packed_upper_row(
    n: usize,
    row: usize,
) -> usize {
    row * (2 * n - row + 1) / 2
}

/// Evaluate an arbitrary determinant-pair quantity given a closure `o`
/// which computes `U` for a batch of pairs. The closure may evaluate, for example,
/// Hamiltonian, overlap, or Fock matrix elements. Each matrix row is passed as one batch so
/// the matrix-element dispatchers can packetise its pairs for SIMD evaluation.
/// # Arguments:
/// - `data`: Shared data holding the determinant space and input options.
/// - `left`: First set of determinants.
/// - `right`: Second set of determinants.
/// - `symmetric`: Whether only the upper triangle should be evaluated.
/// - `zero`: Initial value for each row output buffer.
/// - `o`: closure for batched determinant-pair evaluation.
/// # Returns:
/// - `(Vec<(usize, usize, U)>, Duration)`: Evaluated matrix elements with
///   their indices and the wall time for the evaluation.
/// # Type Parameters:
/// - `O`: Matrix-element callback over determinant pairs, Wick scratch, and row outputs.
/// - `U`: Required to be `Send` and `Copy`.
fn calculate_matrix_elements<T, U, O>(
    data: &NOCIData<'_, T>,
    left: &[NOCIIndex],
    right: &[NOCIIndex],
    symmetric: bool,
    zero: U,
    o: O,
) -> (Vec<(usize, usize, U)>, Duration)
where
    T: NOCIScalar,
    U: Send + Sync + Copy,
    O: Fn(&[DetPair], Option<&mut WickScratchSpin<T>>, &mut [U]) + Sync,
{
    let nl = left.len();
    let nr = right.len();

    let t0 = Instant::now();

    // Requests name determinants by identity, so convert the handles once.
    let left: Vec<DeterminantState> = left.iter().map(|&i| data.space.determinant(i)).collect();
    let right: Vec<DeterminantState> = right.iter().map(|&i| data.space.determinant(i)).collect();

    // Evaluate each row's upper-triangle and diagonal, or full, columns as one batch.
    let use_wicks_scratch = data.input.wicks.enabled;
    let rows: Vec<Vec<(usize, usize, U)>> = (0..nl)
        .into_par_iter()
        .map_init(
            || {
                (
                    use_wicks_scratch.then(WickScratchSpin::<T>::new),
                    Vec::new(),
                    Vec::new(),
                )
            },
            |(scratch, pairs, values), i| {
                let start = if symmetric { i } else { 0 };
                pairs.clear();
                pairs.extend(
                    right[start..]
                        .iter()
                        .map(|&gdet| DetPair::new(left[i], gdet)),
                );
                values.clear();
                values.resize(pairs.len(), zero);
                o(pairs, scratch.as_mut(), values);
                (start..nr)
                    .zip(values.iter())
                    .map(|(j, &value)| (i, j, value))
                    .collect()
            },
        )
        .collect();
    let vals = rows.into_iter().flatten().collect();

    let dt = t0.elapsed();

    (vals, dt)
}

/// Scatter matrix elements into 2D Array.
/// # Arguments:
/// - `vals`: Usize, U)>, matrix elements and indices.
/// - `nl`: Length of determinant set 1.
/// - `nr`: Length of determinant set 2.
/// - `symmetric`: Whether symmetry should be used to fill the lower triangle.
/// # Returns:
/// - `U::Output`: Scattered dense matrix or matrix pair.
/// # Type Parameters:
/// - `U`: Type implementing `ScatterValue`.
fn scatter_matrix_elements<U>(
    vals: Vec<(usize, usize, U)>,
    nl: usize,
    nr: usize,
    symmetric: bool,
) -> U::Output
where
    U: ScatterValue + Copy,
{
    let mut out = U::zeros(nl, nr);
    for (i, j, val) in vals {
        U::write(&mut out, i, j, val);
        if symmetric && i != j {
            U::write(&mut out, j, i, val.mirror());
        }
    }
    out
}

/// Dense counterpart of `calculate_matrix_elements` for Hamiltonian and overlap matrices. The
/// ket determinants are sorted into runs sharing a parent once, and each row is evaluated with
/// `calculate_pairs_dense` directly into its row of H and S.
/// # Arguments:
/// - `data`: Shared data required for NOCI matrix-element evaluation.
/// - `left`: First set of determinants.
/// - `right`: Second set of determinants.
/// - `symmetric`: Whether only the upper triangle should be evaluated.
/// # Returns:
/// - `(Array2<T>, Array2<T>, Duration)`: Hamiltonian and overlap matrices, with only the upper
///   triangle filled if `symmetric`, and the wall time for the evaluation.
fn calculate_matrix_elements_dense<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    left: &[NOCIIndex],
    right: &[NOCIIndex],
    symmetric: bool,
) -> (Array2<T>, Array2<T>, Duration) {
    let nl = left.len();
    let nr = right.len();
    let zero = (T::from_real(0.0), T::from_real(0.0));

    let t0 = Instant::now();

    // Requests name determinants by identity, so convert the handles once.
    let left: Vec<DeterminantState> = left.iter().map(|&i| data.space.determinant(i)).collect();
    let right: Vec<DeterminantState> = right.iter().map(|&i| data.space.determinant(i)).collect();

    // Sort the columns into runs of ket determinants sharing a parent.
    let mut runs: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut run_of = vec![usize::MAX; data.space.parents.len()];
    for (j, &gdet) in right.iter().enumerate() {
        let gp = gdet.parent;
        if run_of[gp] == usize::MAX {
            run_of[gp] = runs.len();
            runs.push((gp, Vec::new()));
        }
        runs[run_of[gp]].1.push(j);
    }

    // Evaluate each row's upper-triangle and diagonal, or full, columns into a reused row buffer
    // and copy them into H and S. Every requested column belongs to one run, so the buffer needs
    // no clearing between rows.
    let use_wicks_scratch = data.input.wicks.enabled;
    let mut h = Array2::<T>::zeros((nl, nr));
    let mut s = Array2::<T>::zeros((nl, nr));
    h.axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(s.axis_iter_mut(Axis(0)).into_par_iter())
        .enumerate()
        .for_each_init(
            || {
                (
                    use_wicks_scratch.then(WickScratchSpin::<T>::new),
                    vec![zero; nr],
                )
            },
            |(scratch, row), (i, (mut hrow, mut srow))| {
                let first = if symmetric { i } else { 0 };
                calculate_pairs_dense(
                    data,
                    &HamiltonianOverlap,
                    left[i],
                    (&right, &runs),
                    first,
                    scratch.as_mut(),
                    row,
                );
                for j in first..nr {
                    hrow[j] = row[j].0;
                    srow[j] = row[j].1;
                }
            },
        );

    let dt = t0.elapsed();

    (h, s, dt)
}

/// Contract the rows of a NOCI operator block with a coefficient vector without storing the block,
/// `y_l = \sum_r O_{lr} c_r`. Each row is evaluated into a reused buffer by the dense pair kernels
/// and reduced at once, so the memory is one row per thread rather than the whole
/// `N_{\text{left}} \times N_{\text{right}}` block.
/// # Arguments:
/// - `data`: Shared data required for NOCI matrix-element evaluation.
/// - `op`: Pair operator `O`.
/// - `left`: Row determinants.
/// - `right`: Column determinants, the order of `c`.
/// - `c`: Coefficients of the column determinants.
/// - `accumulate`: Adds one element `O_{lr}` weighted by `c_r` to a row's sum.
/// # Returns:
/// - `Vec<Op::Out>`: Contracted rows `y_l` in the order of `left`.
pub(crate) fn contract_noci_rows<T, Op>(
    data: &NOCIData<'_, T>,
    op: &Op,
    left: &[NOCIIndex],
    right: &[NOCIIndex],
    c: &Array1<T>,
    accumulate: impl Fn(&mut Op::Out, Op::Out, T) + Sync,
) -> Vec<Op::Out>
where
    T: NOCIScalar,
    Op: PairOperator<T> + Sync,
    Op::Out: Send,
{
    let nr = right.len();

    // Requests name determinants by identity, so convert the handles once.
    let left: Vec<DeterminantState> = left.iter().map(|&i| data.space.determinant(i)).collect();
    let right: Vec<DeterminantState> = right.iter().map(|&i| data.space.determinant(i)).collect();

    // Sort the columns into runs of ket determinants sharing a parent.
    let mut runs: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut run_of = vec![usize::MAX; data.space.parents.len()];
    for (j, &gdet) in right.iter().enumerate() {
        let gp = gdet.parent;
        if run_of[gp] == usize::MAX {
            run_of[gp] = runs.len();
            runs.push((gp, Vec::new()));
        }
        runs[run_of[gp]].1.push(j);
    }

    // Every column belongs to one run, so the row buffer needs no clearing between rows.
    let use_wicks_scratch = data.input.wicks.enabled;
    left.par_iter()
        .map_init(
            || {
                (
                    use_wicks_scratch.then(WickScratchSpin::<T>::new),
                    vec![Op::zero(); nr],
                )
            },
            |(scratch, row), &ldet| {
                calculate_pairs_dense(data, op, ldet, (&right, &runs), 0, scratch.as_mut(), row);

                // `y_l = \sum_r O_{lr} c_r` over the evaluated row.
                let mut y = Op::zero();
                for (&element, &cr) in row.iter().zip(c.iter()) {
                    accumulate(&mut y, element, cr);
                }

                y
            },
        )
        .collect()
}

/// Dense counterpart of `scatter_matrix_elements`. The elements are already in place, so only
/// the lower triangle of a symmetric matrix is filled from the upper triangle.
/// # Arguments:
/// - `h`: Hamiltonian matrix with the upper triangle filled.
/// - `s`: Overlap matrix with the upper triangle filled.
/// - `symmetric`: Whether symmetry should be used to fill the lower triangle.
/// # Returns:
/// - `()`: Fills the lower triangles of `h` and `s` in place.
fn scatter_matrix_elements_dense<T: NOCIScalar>(
    h: &mut Array2<T>,
    s: &mut Array2<T>,
    symmetric: bool,
) {
    if !symmetric {
        return;
    }
    for i in 0..h.nrows() {
        for j in 0..i {
            h[(i, j)] = h[(j, i)].mirror();
            s[(i, j)] = s[(j, i)].mirror();
        }
    }
}

/// Form the full overlap matrix using either the generalised Slater-Condon
/// rules or extended non-orthogonal Wick's theorem.
/// # Arguments:
/// - `data`: Shared data required for NOCI matrix-element evaluation.
/// - `left`: First set of determinants.
/// - `right`: Second set of determinants.
/// - `symmetric`: Whether the matrix is symmetric.
/// # Returns:
/// - `(Array2<T>, Duration)`: The overlap matrix and the matrix-build time.
pub(crate) fn build_noci_s<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    left: &[NOCIIndex],
    right: &[NOCIIndex],
    symmetric: bool,
) -> (Array2<T>, Duration) {
    time_call!(crate::timers::noci::add_build_full_overlap, {
        let nl = left.len();
        let nr = right.len();

        let zero = T::from_real(0.0);
        let (vals, dt) =
            calculate_matrix_elements(data, left, right, symmetric, zero, |pairs, scratch, out| {
                calculate_pairs(data, &Overlap, pairs, scratch, out)
            });

        let s = scatter_matrix_elements(vals, nl, nr, symmetric);
        (s, dt)
    })
}

/// Form the full Hamiltonian and overlap matrices using either the
/// generalised Slater-Condon rules or extended non-orthogonal Wick's theorem.
/// # Arguments:
/// - `data`: Shared data required for NOCI matrix-element evaluation.
/// - `left`: First set of determinants.
/// - `right`: Second set of determinants.
/// - `symmetric`: Whether the matrices are symmetric.
/// # Returns:
/// - `(Array2<T>, Array2<T>, Duration)`: The Hamiltonian matrix, overlap matrix,
///   and matrix-build time.
pub fn build_noci_hs<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    left: &[NOCIIndex],
    right: &[NOCIIndex],
    symmetric: bool,
) -> (Array2<T>, Array2<T>, Duration) {
    time_call!(crate::timers::noci::add_build_full_hs, {
        let nl = left.len();
        let nr = right.len();

        // Compare both H and S pair elements before scattering the Wick values.
        if data.input.wicks.enabled && data.input.wicks.compare {
            let zero = ((T::from_real(0.0), T::from_real(0.0)), (0.0, 0.0));
            let (vals, dt) = calculate_matrix_elements(
                data,
                left,
                right,
                symmetric,
                zero,
                |pairs, scratch, out| {
                    let scratch = scratch.unwrap();
                    for (&pair, value) in pairs.iter().zip(out) {
                        *value =
                            compare_pairs_wicks_naive(data, &HamiltonianOverlap, pair, scratch);
                    }
                },
            );

            let mut td = 0.0;
            let mut md = 0.0;
            let mut hsvals = Vec::with_capacity(vals.len());
            for (i, j, (hs, (d, m))) in vals {
                hsvals.push((i, j, hs));
                td += d;
                md = f64::max(md, m);
            }
            println!(
                "Total naive–wicks discrepancy (Hamiltonian and overlap): {:.6e}; max element: {:.6e}",
                td, md
            );
            let (h, s) = scatter_matrix_elements(hsvals, nl, nr, symmetric);
            return (h, s, dt);
        }

        // Assemble ordinary H and S elements directly into the dense matrices, on the GPU when it
        // holds the Wick intermediates.
        #[cfg(feature = "gpu")]
        let device = match DeviceNOCIRows::new(data, None) {
            Some(Ok(device)) => Some(device),
            Some(Err(e)) => {
                println!(
                    "  GPU unavailable for the Hamiltonian and overlap ({e}); using the host."
                );
                None
            }
            None => None,
        };

        // `H` and `S` with the time taken, on the GPU when it is available.
        #[cfg(feature = "gpu")]
        let elements = device.map(|device| {
            let t0 = Instant::now();
            let (h, s) = device
                .build_noci_hs(data, left, right, symmetric)
                .expect("GPU Hamiltonian and overlap failed");

            (h, s, t0.elapsed())
        });

        // Otherwise, or without the `gpu` feature, on the host.
        #[cfg(feature = "gpu")]
        let (mut h, mut s, dt) = elements
            .unwrap_or_else(|| calculate_matrix_elements_dense(data, left, right, symmetric));
        #[cfg(not(feature = "gpu"))]
        let (mut h, mut s, dt) = calculate_matrix_elements_dense(data, left, right, symmetric);

        scatter_matrix_elements_dense(&mut h, &mut s, symmetric);

        if data.input.write.write_matrices {
            let write = &data.input.write;
            write_hs_matrices(&write.write_dir, &h, &s, &write.matrix_format);
        }
        (h, s, dt)
    })
}

/// Evaluate a Hamiltonian and overlap block on the GPU using resident Wick intermediates.
/// Unlike the automatic selection in `build_noci_hs`, this entry point propagates device errors.
/// # Arguments:
/// - `data`: Matrix-element data with the host MO cache.
/// - `wicks`: Wick intermediates of the same parents.
/// - `left`: Bra determinant indices.
/// - `right`: Ket determinant indices.
/// - `symmetric`: Whether to evaluate only the upper triangle and mirror it.
/// # Returns
/// - `(Array2<T>, Array2<T>, Duration)`: Hamiltonian, overlap and evaluation time.
/// # Errors
/// - If the intermediates or MO cache are missing, or a device operation fails.
#[cfg(feature = "gpu")]
pub fn build_noci_hs_device<T: NOCIScalar>(
    data: &NOCIData<'_, T>,
    wicks: &WicksShared<T>,
    left: &[NOCIIndex],
    right: &[NOCIIndex],
    symmetric: bool,
) -> Result<(Array2<T>, Array2<T>, Duration), String> {
    // Borrow the Wick copy already built for this geometry and upload its MO integrals.
    let device = wicks
        .device()
        .ok_or("Wick intermediates unavailable on the GPU")?;
    let cache = data.mocache.ok_or("missing MO integrals")?;
    let integrals = DeviceOrthogonal::build_mo_cache_device(cache).map_err(|e| e.to_string())?;
    let data = NOCIData::new(
        data.ao,
        data.space,
        data.input,
        data.tol,
        Some(wicks.view()),
    )
    .withmocache(cache)
    .withdevice(Some(device), Some(&integrals));

    // As in `build_noci_hs`, scatter the symmetric block only after downloading it.
    let rows = DeviceNOCIRows::new(&data, None)
        .ok_or("missing device matrix data")?
        .map_err(|e| e.to_string())?;
    let start = Instant::now();
    let (mut h, mut s) = rows
        .build_noci_hs(&data, left, right, symmetric)
        .map_err(|e| e.to_string())?;
    let elapsed = start.elapsed();
    scatter_matrix_elements_dense(&mut h, &mut s, symmetric);

    Ok((h, s, elapsed))
}

/// Calculate the NOCI ground-state energy by solving the generalised
/// eigenvalue problem for the NOCI Hamiltonian and overlap matrices.
/// # Arguments:
/// - `ao`: Contains AO integrals and other system data.
/// - `input`: User input specifications.
/// - `space`: Authoritative retained determinant topology and parent orbital frames.
/// - `tol`: Tolerance up to which a number is considered zero.
/// - `mocache`: MO-basis one and two-electron integral caches.
/// - `wicks`: Optional precomputed Wick's intermediates.
/// # Returns:
/// - `(f64, Array1<T>, Duration)`: The lowest NOCI eigenvalue, its coefficient
///   vector in the NOCI basis, and the time spent building the Hamiltonian/overlap matrices.
pub fn calculate_noci_energy<T: NOCIScalar>(
    ao: &AoData,
    input: &Input,
    space: &NOCISpace<T>,
    tol: f64,
    mocache: &[MOCache<T>],
    wicks: Option<&WicksView<T>>,
) -> (f64, Array1<T>, Duration) {
    let data = NOCIData::new(ao, space, input, tol, wicks).withmocache(mocache);
    let indices = (0..space.len()).map(NOCIIndex).collect::<Vec<_>>();
    let (h, s, d_hs) = build_noci_hs(&data, &indices, &indices, true);

    // The shifted matrix is diagnostic; the physical energy comes from
    // solving the unshifted generalised eigenproblem `Hc = ESc`.
    let h_shift = &h - &s.mapv(|x| space.parents[0].e * x);
    if input.write.verbose >= 2 {
        println!("{}", "=".repeat(100));
        println!("NOCI-reference Hamiltonian:");
        print_array2_indexed(&h);
        println!("NOCI-reference Overlap:");
        print_array2_indexed(&s);
        println!("Shifted NOCI-reference Hamiltonian");
        print_array2_indexed(&h_shift);
    }

    let (evals, c) = general_evp(&h, &s, true, tol);
    if input.write.verbose >= 1 {
        println!("GEVP eigenvalues in NOCI-reference basis: {}", evals);
    }

    let c0 = c.column(0).to_owned();
    (evals[0], c0, d_hs)
}

/// Trait which defines how returned determinant-pair quantities should be scattered into matrices.
pub(in crate::noci) trait ScatterValue: Sized + Copy {
    type Output;

    /// Construct zero initialised output.
    /// # Arguments:
    /// - `nl`: Length of determinant set 1.
    /// - `nr`: Length of determinant set 2.
    /// # Returns:
    /// - `Self::Output`: Zero initialised output container.
    fn zeros(
        nl: usize,
        nr: usize,
    ) -> Self::Output;

    /// Write a value into the output at indices i, j.
    /// # Arguments:
    /// - `out`: Output container to write into.
    /// - `i`: Row index.
    /// - `j`: Column index.
    /// - `val`: Matrix element value.
    /// # Returns
    /// - `()`: Writes the matrix element into `out`.
    fn write(
        out: &mut Self::Output,
        i: usize,
        j: usize,
        val: Self,
    );

    /// Value to write into the mirrored Hermitian position.
    /// # Arguments:
    /// - `self`: Matrix element value.
    /// # Returns:
    /// - `Self`: Complex-conjugated mirrored value.
    fn mirror(self) -> Self;
}

impl<T: NOCIScalar> ScatterValue for T {
    type Output = Array2<T>;

    /// Construct zero initialised matrix.
    /// # Arguments:
    /// - `nl`: Number of rows.
    /// - `nr`: Number of columns.
    /// # Returns:
    /// - `Array2<T>`: Zero initialised matrix.
    fn zeros(
        nl: usize,
        nr: usize,
    ) -> Self::Output {
        Array2::<T>::zeros((nl, nr))
    }

    /// Write scalar value into matrix at row `i` and column `j`.
    /// # Arguments:
    /// - `out`: Matrix to write into.
    /// - `i`: Row index.
    /// - `j`: Column index.
    /// - `val`: Value to write.
    /// # Returns
    /// - `()`: Writes the scalar into the matrix.
    fn write(
        out: &mut Self::Output,
        i: usize,
        j: usize,
        val: Self,
    ) {
        out[(i, j)] = val;
    }

    /// Return Hermitian mirrored value for the lower triangle.
    /// # Arguments:
    /// - `self`: Matrix element value.
    /// # Returns:
    /// - `Self`: Complex conjugated matrix element value.
    fn mirror(self) -> Self {
        self.conj()
    }
}

impl<T: NOCIScalar> ScatterValue for (T, T) {
    type Output = (Array2<T>, Array2<T>);

    /// Construct pair of zero initialised matrices.
    /// # Arguments:
    /// - `nl`: Number of rows.
    /// - `nr`: Number of columns.
    /// # Returns:
    /// - `(Array2<T>, Array2<T>)`: Pair of zero initialised matrices.
    fn zeros(
        nl: usize,
        nr: usize,
    ) -> Self::Output {
        (Array2::<T>::zeros((nl, nr)), Array2::<T>::zeros((nl, nr)))
    }

    /// Write pair of scalar values into pair of matrices at row `i` and column `j`.
    /// # Arguments:
    /// - `out`: Pair of matrices to write into.
    /// - `i`: Row index.
    /// - `j`: Column index.
    /// - `val`: Pair of values to write.
    /// # Returns
    /// - `()`: Writes both scalars into their matrices.
    fn write(
        out: &mut Self::Output,
        i: usize,
        j: usize,
        val: Self,
    ) {
        out.0[(i, j)] = val.0;
        out.1[(i, j)] = val.1;
    }

    /// Return Hermitian mirrored values for the lower triangle.
    /// # Arguments:
    /// - `self`: Pair of matrix element values.
    /// # Returns:
    /// - `Self`: Pair of complex conjugated matrix element values.
    fn mirror(self) -> Self {
        (self.0.conj(), self.1.conj())
    }
}
