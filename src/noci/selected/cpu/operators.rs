// noci/selected/cpu/operators.rs
//! Candidate couplings, projected NOCI-PT2 products and preconditioning.

#[cfg(feature = "gpu")]
#[path = "../gpu/operators.rs"]
mod device;
#[cfg(feature = "gpu")]
#[path = "../gpu/packed.rs"]
mod packed;

// Restricted function re-exports.
#[cfg(feature = "gpu")]
pub(in crate::noci::selected) use device::{
    apply_factorised_shifted_omega_m_device, apply_factorised_shifted_omega_m_mpi_device,
};

// Standard library imports.
use std::fs::OpenOptions;
use std::path::Path;

// External crate imports.
#[cfg(feature = "gpu")]
use cudarc::driver::CudaSlice;
use memmap2::{MmapMut, MmapOptions};
use mpi::topology::Communicator;
use ndarray::{Array1, Array2};
use num_complex::Complex64;
use rayon::prelude::*;

// Crate-root imports.
use crate::NOCIScalar;
#[cfg(feature = "gpu")]
use crate::determinant::DeviceNOCISpace;
use crate::determinant::{NOCIIndex, SpinStringState};
use crate::elements::calculate_pairs;
use crate::elements::nonorthogonalwicks::WickScratchSpin;
use crate::elements::{
    DetPair, Fock, FockData, HamiltonianOverlap, NOCIData, Overlap, PairOperator,
};
use crate::maths::gmres::HostKrylov;
use crate::mpiutils::{DistributedRows, all_reduce_array1};
#[cfg(feature = "gpu")]
use crate::noci::DeviceNOCIRows;
use crate::noci::contract_noci_rows;
use crate::noci::factorise::factorised_couplings;
use crate::noci::matrix::packed_upper_row;
use crate::noci::{OneBodyFactorisation, OneBodyScratch};
use crate::time_call;

// Parent/sibling imports.
use super::{PT2ProjectedOperator, PT2Projection, Preconditioner};

/// Number of diagonal candidate pairs evaluated per batched dispatch.
const DIAGCHUNK: usize = 256;

/// Relative score difference below which candidates are tied and selected together.
const TIETOL: f64 = 1e-4;

/// Host storage and any complete matrix retained by the CUDA builder.
pub(in crate::noci::selected) struct CandidateM<T: NOCIScalar> {
    /// Packed upper triangle in RAM or on disk.
    host: PackedStorage<T>,
    /// Complete device triangle retained when a single rank built the matrix.
    #[cfg(feature = "gpu")]
    resident: Option<CudaSlice<T::Device>>,
}

/// Backing store for the packed upper triangle of `M = F - E_0 S`.
enum PackedStorage<T: NOCIScalar> {
    /// Packed candidate-candidate matrix stored in process memory.
    Ram(Vec<T>),
    /// Packed candidate-candidate matrix stored in a writable memory map.
    Disk(MmapMut),
}

impl<T: NOCIScalar> CandidateM<T> {
    /// Borrow the packed upper-triangular candidate matrix as scalar values.
    /// Disk storage is reinterpreted using the scalar type and byte length fixed at creation.
    /// # Arguments:
    /// - `self`: Candidate matrix stored in RAM or a memory map.
    /// # Returns
    /// - `&[T]`: Immutable packed upper triangle in row-major packed order.
    pub(in crate::noci::selected) fn as_slice(&self) -> &[T] {
        match &self.host {
            PackedStorage::Ram(m) => m.as_slice(),
            PackedStorage::Disk(m) => unsafe {
                // Mmap length is set from `len * size_of::<T>()` when the packed matrix is built.
                std::slice::from_raw_parts(
                    m.as_ptr() as *const T,
                    m.len() / std::mem::size_of::<T>(),
                )
            },
        }
    }

    /// Mutably borrow the packed upper-triangular candidate matrix as scalar values.
    /// Disk storage is reinterpreted using the scalar type and byte length fixed at creation.
    /// # Arguments:
    /// - `self`: Candidate matrix stored in RAM or a writable memory map.
    /// # Returns
    /// - `&mut [T]`: Mutable packed upper triangle in row-major packed order.
    pub(in crate::noci::selected) fn as_mut_slice(&mut self) -> &mut [T] {
        match &mut self.host {
            PackedStorage::Ram(m) => m.as_mut_slice(),
            PackedStorage::Disk(m) => unsafe {
                // Mmap length is set from `len * size_of::<T>()` when the packed matrix is built.
                std::slice::from_raw_parts_mut(
                    m.as_mut_ptr() as *mut T,
                    m.len() / std::mem::size_of::<T>(),
                )
            },
        }
    }
}

/// Build the projection contractions and the projected coupling vector of the NOCI-PT2 problem
/// from the current NOCI state `|\Psi_0\rangle = \sum_i c_i |i\rangle` without storing the
/// candidate-current block:
/// `E_0 = \langle \Psi_0|\hat F|\Psi_0\rangle`, `V_a = \sum_i H_{ai} c_i`,
/// `S_{a0} = \sum_i S_{ai} c_i` and `F_{a0} = \sum_i F_{ai} c_i`. A projected candidate
/// `|\Omega_a\rangle = |\Phi_a\rangle - |\Psi_0\rangle\langle\Psi_0|\Phi_a\rangle` then has
/// `V_a^\Omega = V_a - E_{\text{NOCI}} S_{a0}`, and since `S` and `F` are Hermitian,
/// `S_{0a} = S_{a0}^*` and `F_{0a} = F_{a0}^*`.
/// # Arguments:
/// - `data`: Shared NOCI matrix-element data over the selected and candidate determinants.
/// - `fock`: Fock-specific matrix-element data.
/// - `selected_space`: Current selected nonorthogonal determinant space.
/// - `candidates`: Local candidate bras and their MPI row distribution, if shared.
/// - `coeffs`: Current-space NOCI eigenvector.
/// - `e_noci`: Current selected-space NOCI energy.
/// - `spaces`: Sorted selected and candidate subsets reused on the GPU across roots.
/// # Returns:
/// - `(PT2Projection<T>, Array1<T>)`: Projection contractions used to form `M^\Omega`, and the
///   projected coupling vector `V^\Omega`.
pub(in crate::noci::selected) fn build_snoci_couplings<T: NOCIScalar + Into<Complex64>>(
    data: &NOCIData<'_, T>,
    fock: &FockData<'_, T>,
    selected_space: &[NOCIIndex],
    candidates: (&[NOCIIndex], Option<&DistributedRows>),
    coeffs: &Array1<T>,
    e_noci: f64,
    #[cfg(feature = "gpu")] spaces: Option<&(DeviceNOCISpace, DeviceNOCISpace)>,
) -> (PT2Projection<T>, Array1<T>) {
    time_call!(crate::timers::selected::add_build_snoci_couplings, {
        let (candidates, distribution) = candidates;
        let op = Fock { fock, shift: 0.0 };

        let rows = factorised_couplings(data, fock, selected_space, candidates, coeffs);

        // Retain the direct row contraction for small products and incomplete source spaces.
        let host = || {
            let fock_rows = |left: &[NOCIIndex]| {
                contract_noci_rows(
                    data,
                    &op,
                    left,
                    selected_space,
                    coeffs,
                    |y: &mut T, f, c| *y += f * c,
                )
            };

            // The selected rows give the reference expectation and the candidate
            // rows give the projection vector `F_{a0}`.
            let f_i0 = fock_rows(selected_space);
            let f_a0 = fock_rows(candidates);

            // Accumulate `H_{a0}` and `S_{a0}` from the same determinant pairs.
            let (v_a, s_a0): (Vec<T>, Vec<T>) = contract_noci_rows(
                data,
                &HamiltonianOverlap,
                candidates,
                selected_space,
                coeffs,
                |y: &mut (T, T), (h, s), c| {
                    y.0 += h * c;
                    y.1 += s * c;
                },
            )
            .into_iter()
            .unzip();

            [f_i0, f_a0, v_a, s_a0]
        };

        #[cfg(feature = "gpu")]
        let rows = rows.or_else(|| {
            let (selected, pool) = spaces?;
            let device = DeviceNOCIRows::new(data, Some(fock))?
                .inspect_err(|e| {
                    println!("  GPU unavailable for the couplings ({e}), using the host.")
                })
                .ok()?;

            // Both subsets use the selected determinants as the ket space.
            let fock_rows = |left| {
                device
                    .contract_noci_rows_fock(
                        data,
                        left,
                        (selected_space, selected),
                        coeffs,
                        op.shift,
                    )
                    .expect("GPU Fock rows failed")
            };

            // The selected rows give the reference expectation and the candidate
            // rows give the projection vector `F_{a0}`.
            let f_i0 = fock_rows(selected);
            let f_a0 = fock_rows(pool);

            // Keep the original candidate order for the projection below.
            let (v_a, s_a0) = device
                .contract_noci_rows_hamiltonian_overlap(data, pool, selected, coeffs)
                .expect("GPU Hamiltonian rows failed");

            Some([f_i0, f_a0, v_a, s_a0])
        });

        // All paths give the selected and candidate Fock rows, then the candidate
        // Hamiltonian and overlap rows. Fall back to direct host evaluation for all four.
        let [f_i0, f_a0, v_a, s_a0] = rows.unwrap_or_else(host);

        // `E_0 = \sum_{ij} c_i^* F_{ij} c_j` and `F_{a0}` from the Fock rows.
        let e0 = coeffs
            .iter()
            .zip(&f_i0)
            .fold(T::from_real(0.0), |acc, (&c, &f)| acc + c.conj() * f);
        let e0 = e0.into().re;

        // Each rank finishes whole rows. Gather in candidate order before forming
        // the projected coupling and the two conjugate vectors on every rank.
        let gather = |values: Vec<T>| {
            let local = Array1::from_vec(values);
            match distribution {
                Some(rows) => rows.gather_array1(&local),
                None => local,
            }
        };
        let f_a0 = gather(f_a0);
        let v_a = gather(v_a);
        let s_a0 = gather(s_a0);

        // `V^\Omega_a = V_a - E_{\text{NOCI}} S_{a0}`, and the projection with
        // `S_{0a} = S_{a0}^*` and `F_{0a} = F_{a0}^*`.
        let v_omega = &v_a - &s_a0.mapv(|x| T::from_real(e_noci) * x);
        let projection = PT2Projection {
            e0,
            s_0a: s_a0.mapv(|x| x.conj()),
            s_a0,
            f_0a: f_a0.mapv(|x| x.conj()),
            f_a0,
        };

        (projection, v_omega)
    })
}

/// Store the upper triangle of `M = F - E_0 S` in RAM or a memory map.
/// A single rank can also reuse the builder's device allocation in the solver.
/// # Arguments:
/// - `op`: Candidates, Fock operator and reference expectation value `E_0`.
/// - `path`: Backing file for the packed matrix, or `None` to keep it in memory.
/// - `_single_rank`: Whether one MPI rank owns the entire matrix.
/// # Returns:
/// - `CandidateM<T>`: Upper triangle of `M = F - E_0 S` and any resident device copy.
/// # Panics
/// - If the packed size overflows or the requested storage cannot be allocated or mapped.
pub(in crate::noci::selected) fn build_candidate_m<T: NOCIScalar>(
    op: &PT2ProjectedOperator<'_, '_, '_, T>,
    path: Option<&Path>,
    _single_rank: bool,
) -> CandidateM<T> {
    time_call!(crate::timers::selected::add_build_candidate_m, {
        let n = op.candidates.len();
        let len = n
            .checked_mul(n + 1)
            .and_then(|x| x.checked_div(2))
            .expect("packed candidate matrix length overflow");

        // Each rank needs a complete host triangle for the diagonal and for
        // products that cannot use the device copy.
        let host = if let Some(path) = path {
            let nbytes = len
                .checked_mul(size_of::<T>())
                .expect("packed candidate matrix byte size overflow");

            // Each rank has its own file. Size it before mapping so a packed
            // row addresses the same scalar range as in the RAM allocation.
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(path)
                .unwrap();
            file.set_len(nbytes as u64).unwrap();

            // SAFETY: the rank owns this file for the lifetime of the mapping.
            PackedStorage::Disk(unsafe { MmapOptions::new().len(nbytes).map_mut(&file).unwrap() })
        } else {
            let mut m = Vec::new();
            m.try_reserve_exact(len)
                .expect("failed to allocate packed candidate matrix in RAM");
            m.resize(len, T::zero());
            PackedStorage::Ram(m)
        };

        let mut matrix = CandidateM {
            host,
            #[cfg(feature = "gpu")]
            resident: None,
        };

        // Build directly into the packed layout. With several ranks the solver
        // later uploads only the cyclic rows assigned to each rank.
        #[cfg(feature = "gpu")]
        if let Some(rows) = DeviceNOCIRows::new(op.data, Some(op.fock)) {
            match rows.and_then(|rows| {
                rows.fill_packed_fock(
                    op.data,
                    op.candidates,
                    op.projection.e0,
                    matrix.as_mut_slice(),
                    _single_rank,
                )
            }) {
                Ok(resident) => {
                    matrix.resident = resident;
                    return matrix;
                }
                Err(e) => println!(
                    "  GPU unavailable for the packed candidate Fock matrix ({e}); using the host."
                ),
            }
        }

        // Rebuild every row on the host even if the GPU filled part of the matrix.
        fill_candidate_m(op, matrix.as_mut_slice());
        matrix
    })
}

/// Fill the packed upper triangle of `M = F - E_0 S` on the CPU.
/// # Arguments:
/// - `op`: Candidate determinants and shifted Fock operator.
/// - `m`: Storage for `n(n+1)/2` entries in row order.
/// # Returns:
/// - `()`: Each worker writes disjoint rows of `m`.
fn fill_candidate_m<T: NOCIScalar>(
    op: &PT2ProjectedOperator<'_, '_, '_, T>,
    m: &mut [T],
) {
    // Share the destination address because each parallel task owns one disjoint packed row.
    let n = op.candidates.len();
    let m_addr = m.as_mut_ptr() as usize;

    (0..n).into_par_iter().for_each_init(
        || (WickScratchSpin::new(), Vec::new()),
        |(scratch, pairs), a| {
            let ldet = op.candidates[a];
            let row = packed_upper_row(n, a);
            let row_len = n - a;

            // SAFETY: row `a` occupies a disjoint interval of `n - a` entries.
            // Rayon visits each row once, and the allocation lives through the loop.
            let row =
                unsafe { std::slice::from_raw_parts_mut((m_addr as *mut T).add(row), row_len) };

            // Evaluate the packed row as one batch of `(a, b)` pairs.
            pairs.clear();
            pairs.extend(
                op.candidates[a..]
                    .iter()
                    .map(|&gdet| DetPair::from_space(op.data.space, ldet, gdet)),
            );

            // Write the shifted elements directly into this worker's row.
            calculate_pairs(
                op.data,
                &Fock {
                    fock: op.fock,
                    shift: op.projection.e0,
                },
                pairs,
                Some(scratch),
                row,
            );
        },
    );
}

/// Build the diagonal of the unprojected candidate-candidate shifted Fock matrix `M`.
/// Uses a cached packed matrix if provided, otherwise evaluates diagonal matrix elements on the fly.
/// # Arguments:
/// - `op`: Matrix-free projected NOCI-PT2 operator data.
/// - `m`: Optional packed candidate-candidate shifted Fock matrix.
/// # Returns:
/// - `Array1<T>`: Diagonal entries of `M`.
pub(in crate::noci::selected) fn build_candidate_m_diag<T: NOCIScalar>(
    op: &PT2ProjectedOperator<'_, '_, '_, T>,
    m: Option<&[T]>,
) -> Array1<T> {
    time_call!(crate::timers::selected::add_build_candidate_m_diag, {
        let n = op.candidates.len();

        // In packed upper-triangle storage, diagonal `i` begins at
        // `i (2n - i + 1) / 2`; otherwise evaluate each pair `(i,i)`.
        if let Some(m) = m {
            let mut diag = Array1::from_elem(n, T::from_real(0.0));

            for i in 0..n {
                let k = packed_upper_row(n, i);
                diag[i] = m[k];
            }

            return diag;
        }

        // Evaluate diagonal pairs `(a, a)` in batched chunks.
        let mut diag = vec![T::from_real(0.0); n];
        diag.par_chunks_mut(DIAGCHUNK)
            .zip(op.candidates.par_chunks(DIAGCHUNK))
            .for_each_init(
                || (WickScratchSpin::new(), Vec::new()),
                |(scratch, pairs), (diag, dets)| {
                    pairs.clear();
                    pairs.extend(
                        dets.iter()
                            .map(|&det| DetPair::from_space(op.data.space, det, det)),
                    );

                    calculate_pairs(
                        op.data,
                        &Fock {
                            fock: op.fock,
                            shift: op.projection.e0,
                        },
                        pairs,
                        Some(scratch),
                        diag,
                    );
                },
            );

        Array1::from_vec(diag)
    })
}

/// Build the diagonal of the unprojected candidate-candidate overlap matrix `S`.
/// # Arguments:
/// - `op`: Matrix-free projected NOCI-PT2 operator data.
/// # Returns:
/// - `Array1<T>`: Diagonal entries of `S`.
pub(in crate::noci::selected) fn build_candidate_s_diag<T: NOCIScalar>(
    op: &PT2ProjectedOperator<'_, '_, '_, T>
) -> Array1<T> {
    // Evaluate diagonal pairs `(a, a)` in batched chunks.
    let mut diag = vec![T::from_real(0.0); op.candidates.len()];
    diag.par_chunks_mut(DIAGCHUNK)
        .zip(op.candidates.par_chunks(DIAGCHUNK))
        .for_each_init(
            || (WickScratchSpin::new(), Vec::new()),
            |(scratch, pairs), (diag, dets)| {
                pairs.clear();
                pairs.extend(
                    dets.iter()
                        .map(|&det| DetPair::from_space(op.data.space, det, det)),
                );

                calculate_pairs(op.data, &Overlap, pairs, Some(scratch), diag);
            },
        );

    Array1::from_vec(diag)
}

/// Apply the rows of a Hermitian candidate-candidate matrix `A_{ab} = \langle a|\hat O|b\rangle`
/// owned by this process to `x`, where row `a` is owned when `a = a_0 + k s` for offset `a_0`
/// and stride `s`.
/// Each owned row adds its upper-triangle pairs `b \ge a` as `y_a \mathrel{+}= A_{ab} x_b` and,
/// for `b \ne a`, the Hermitian partner `y_b \mathrel{+}= A_{ab}^* x_a`, so the partial products
/// of the offsets `0, \ldots, s - 1` sum to `y = A x`. Elements are read from the packed upper
/// triangle when it is given and are otherwise evaluated on demand, skipping pairs with
/// `x_a = x_b = 0`. `A_{ab}` uses chemistry scalar `T` and `x` uses Krylov scalar `R`.
/// # Arguments:
/// - `op`: Matrix-free projected NOCI-PT2 operator data.
/// - `pair_op`: Pair operator `\hat O` evaluating `A_{ab}` on demand.
/// - `packed`: Optional packed upper triangle of `A`, used in place of `pair_op`.
/// - `x`: Krylov vector to apply `A` to.
/// - `offset`: First owned row `a_0`.
/// - `stride`: Row stride `s`.
/// # Returns:
/// - `Vec<R>`: Partial product of the owned rows.
fn apply_owned_rows<T, R, Op>(
    op: &PT2ProjectedOperator<'_, '_, '_, T>,
    pair_op: &Op,
    packed: Option<&[T]>,
    x: &Array1<R>,
    offset: usize,
    stride: usize,
) -> Vec<R>
where
    T: NOCIScalar,
    R: NOCIScalar + From<T>,
    Op: PairOperator<T, Out = T> + Sync,
{
    let n = op.candidates.len();
    let zero = R::from_real(0.0);

    if offset >= n {
        return vec![zero; n];
    }

    let xs = x.as_slice_memory_order().unwrap();
    let nrows = (n - offset).div_ceil(stride);
    let min_len = (nrows / (rayon::current_num_threads() * 8)).max(1);

    // Rayon splits the owned rows; each worker accumulates into its own output vector.
    (0..nrows)
        .into_par_iter()
        .with_min_len(min_len)
        .fold(
            || {
                (
                    WickScratchSpin::new(),
                    Vec::new(),
                    Vec::new(),
                    vec![zero; n],
                )
            },
            |(mut scratch, mut pairs, mut values, mut y), k| {
                let a = offset + k * stride;
                let xa = xs[a];

                // Read the row `A_{ab}, b \ge a` from the packed upper triangle, or evaluate
                // its contributing pairs as one batch.
                let row: &[T] = match packed {
                    Some(packed) => {
                        let start = packed_upper_row(n, a);
                        &packed[start..start + n - a]
                    }
                    None => {
                        let ldet = op.candidates[a];
                        pairs.clear();
                        for (&xb, &gdet) in xs[a..].iter().zip(&op.candidates[a..]) {
                            if xa == zero && xb == zero {
                                continue;
                            }
                            pairs.push(DetPair::from_space(op.data.space, ldet, gdet));
                        }

                        // The scatter below uses the same filter to recover the
                        // column label of each surviving pair.
                        values.clear();
                        values.resize(pairs.len(), T::from_real(0.0));
                        calculate_pairs(op.data, pair_op, &pairs, Some(&mut scratch), &mut values);
                        &values
                    }
                };

                // Scatter `A_{ab} x_b` to row `a` and `A_{ab}^* x_a` to row `b`.
                let cols = (a..n).filter(|&b| packed.is_some() || xa != zero || xs[b] != zero);
                for (b, &a_ab) in cols.zip(row) {
                    let xb = xs[b];
                    let a_ab = <R as From<T>>::from(a_ab);

                    if xb != zero {
                        y[a] += a_ab * xb;
                    }

                    if b != a && xa != zero {
                        y[b] += a_ab.conj() * xa;
                    }
                }

                (scratch, pairs, values, y)
            },
        )
        .map(|(_, _, _, y)| y)
        .reduce(
            || vec![zero; n],
            |mut lhs, rhs| {
                for i in 0..n {
                    lhs[i] += rhs[i];
                }
                lhs
            },
        )
}

/// Prepare the explicit PT2 product `M^\Omega x` from the shifted Fock rows of `F - E_0 S`.
/// Sum the rank-local products before applying the reference projection once per vector.
/// # Arguments:
/// - `op`: Candidate determinants and Fock data.
/// - `p`: Projection contractions in the Krylov scalar.
/// - `matrix`: Packed upper triangle in RAM or its memory map, when stored.
/// - `world`: Communicator defining the owned rows.
/// # Returns:
/// - A closure that applies the projected matrix to a replicated Krylov vector.
pub(in crate::noci::selected) fn projected_fock<T, R>(
    op: &PT2ProjectedOperator<'_, '_, '_, T>,
    p: &PT2Projection<R>,
    matrix: Option<&mut CandidateM<T>>,
    world: &impl Communicator,
) -> impl FnMut(&Array1<R>) -> Array1<R>
where
    T: NOCIScalar,
    R: NOCIScalar + From<T> + Into<Complex64>,
{
    let first = world.rank() as usize;
    let stride = world.size() as usize;

    // If no matrix was stored, the host evaluates the same shifted entries on demand.
    let fock = Fock {
        fock: op.fock,
        shift: op.projection.e0,
    };

    // Transfer ownership of the resident triangle to the closure. An MPI rank
    // with no rows contributes a zero vector without allocating a workspace.
    #[cfg(feature = "gpu")]
    let mut matrix = matrix;
    #[cfg(feature = "gpu")]
    let mut device = matrix
        .as_deref_mut()
        .filter(|_| first < op.candidates.len())
        .and_then(|matrix| {
            let resident = matrix.resident.take();

            match packed::DevicePackedFock::new(
                matrix.as_slice(),
                resident,
                op.candidates.len(),
                first,
                stride,
            ) {
                Ok(rows) => Some(rows),
                Err(e) => {
                    println!("  GPU unavailable for packed Fock products ({e}); using the host.");
                    None
                }
            }
        });

    let m = matrix.map(|m| m.as_slice());

    move |x| {
        time_call!(crate::timers::selected::add_apply_omega_m, {
            let mut y = time_call!(crate::timers::selected::add_apply_candidate_m, {
                let host = || apply_owned_rows(op, &fock, m, x, first, stride);

                // A failed product invalidates this rank's device workspace for
                // the rest of the solve. Other ranks can continue using theirs.
                #[cfg(feature = "gpu")]
                let local = match device.as_mut().map(|rows| rows.apply(x)) {
                    Some(Ok(y)) => y,
                    Some(Err(e)) => {
                        println!("  GPU packed Fock product failed ({e}); using the host.");
                        device = None;
                        host()
                    }
                    None => host(),
                };
                #[cfg(not(feature = "gpu"))]
                let local = host();

                all_reduce_array1(world, Array1::from_vec(local))
            });

            // Each rank now has the full product, so the reference terms enter
            // exactly once, independent of the communicator size.
            apply_projection_correction(&mut y, p, p.s_0a.dot(x), p.f_0a.dot(x), R::from_real(0.0));
            y
        })
    }
}

/// Apply the factorised projected operator `(M^\Omega + i \epsilon Q)x`.
/// # Arguments:
/// - `op`: Matrix-free projected NOCI-PT2 operator data.
/// - `p`: Projection contractions represented in Krylov scalar `R`.
/// - `one_body`: Cached spin-factorised one-body operator.
/// - `scratch`: Reusable one-body contraction buffers in scalar `R`.
/// - `x`: Krylov vector to apply shifted operator to.
/// - `imag_shift`: Imaginary shift strength `\epsilon`.
/// # Returns:
/// - `Array1<R>`: Matrix-vector product `(M^\Omega + i \epsilon Q)x`.
pub(in crate::noci::selected) fn apply_factorised_shifted_omega_m<T, R>(
    op: &PT2ProjectedOperator<'_, '_, '_, T>,
    p: &PT2Projection<R>,
    one_body: &OneBodyFactorisation<T>,
    scratch: &mut OneBodyScratch<T, R>,
    x: &Array1<R>,
    imag_shift: f64,
) -> Array1<R>
where
    T: NOCIScalar,
    R: NOCIScalar + From<T>,
{
    if x.iter().all(|&xi| xi == R::from_real(0.0)) {
        return Array1::from_elem(x.len(), R::from_real(0.0));
    }

    // `M^\Omega(\epsilon) = F - E_0 S + i \epsilon S
    //                     - F_{a0} S_{0b} - S_{a0} F_{0b}
    //                     + (2 E_0 - i \epsilon) S_{a0} S_{0b}`.
    let sx = p.s_0a.dot(x);
    let fx = p.f_0a.dot(x);

    // Form the unprojected action with `\lambda = -E_0 + i \epsilon`.
    let lambda = R::from_real(-p.e0) + R::from_imag(imag_shift);
    let mut y = one_body.apply_one_body(x, op.data, lambda, scratch, (0, 1));
    apply_projection_correction(&mut y, p, sx, fx, R::from_imag(imag_shift));
    y
}

/// Apply the factorised projected operator `(M^\Omega + i \epsilon Q)x` across MPI ranks.
/// # Arguments:
/// - `op`: Matrix-free projected NOCI-PT2 operator data.
/// - `p`: Projection contractions represented in Krylov scalar `R`.
/// - `one_body`: Cached spin-factorised one-body operator.
/// - `scratch`: Reusable one-body contraction buffers in scalar `R`.
/// - `x`: Replicated Krylov vector to apply shifted operator to.
/// - `mpi`: Host vector space and MPI communicator.
/// - `imag_shift`: Imaginary shift strength `\epsilon`.
/// # Returns:
/// - `Array1<R>`: Globally reduced matrix-vector product `(M^\Omega + i \epsilon Q)x`.
/// # Panics
/// - If the one-body product is not contiguous.
pub(in crate::noci::selected) fn apply_factorised_shifted_omega_m_mpi<T, R>(
    op: &PT2ProjectedOperator<'_, '_, '_, T>,
    p: &PT2Projection<R>,
    one_body: &OneBodyFactorisation<T>,
    scratch: &mut OneBodyScratch<T, R>,
    x: &Array1<R>,
    mpi: (&HostKrylov, &impl Communicator),
    imag_shift: f64,
) -> Array1<R>
where
    T: NOCIScalar,
    R: NOCIScalar + From<T> + Into<Complex64>,
{
    if x.iter().all(|&xi| xi == R::from_real(0.0)) {
        return Array1::from_elem(x.len(), R::from_real(0.0));
    }

    // `M^\Omega(\epsilon) = F - E_0 S + i \epsilon S
    //                     - F_{a0} S_{0b} - S_{a0} F_{0b}
    //                     + (2 E_0 - i \epsilon) S_{a0} S_{0b}`.
    let sx = p.s_0a.dot(x);
    let fx = p.f_0a.dot(x);

    // Form the unprojected action with `\lambda = -E_0 + i \epsilon`.
    let lambda = R::from_real(-p.e0) + R::from_imag(imag_shift);
    let (space, world) = mpi;
    let mut y = one_body.apply_one_body(
        x,
        op.data,
        lambda,
        scratch,
        (world.rank() as usize, world.size() as usize),
    );

    // The projection uses the complete product and the replicated input.
    if !space.sum_product(y.as_slice_mut().expect("one-body product is contiguous")) {
        y = all_reduce_array1(world, y);
    }
    apply_projection_correction(&mut y, p, sx, fx, R::from_imag(imag_shift));
    y
}

/// Prepare the explicit projected overlap product `Qx = Sx - S_{a0} (S_{0a} x)`.
/// Each MPI rank evaluates both Hermitian contributions from its owned rows and retains its
/// device workspace across products. A GPU error switches only the affected rank to host rows.
/// # Arguments:
/// - `op`: Candidate determinants and their matrix-element data.
/// - `p`: Projection vectors in the Krylov scalar.
/// - `world`: Communicator defining the row partition and vector reduction.
/// # Returns:
/// - A closure that applies the projected overlap to a replicated Krylov vector.
pub(in crate::noci::selected) fn projected_overlap<T, R>(
    op: &PT2ProjectedOperator<'_, '_, '_, T>,
    p: &PT2Projection<R>,
    world: &impl Communicator,
) -> impl FnMut(&Array1<R>) -> Array1<R>
where
    T: NOCIScalar,
    R: NOCIScalar + From<T> + Into<Complex64>,
{
    let first = world.rank() as usize;
    let stride = world.size() as usize;

    // Reuse the Wick data and the same cyclic row partition as the Fock product.
    #[cfg(feature = "gpu")]
    let mut device = op
        .data
        .device
        .filter(|_| first < op.candidates.len())
        .and_then(|wicks| {
            match crate::noci::matrix::DeviceOverlapRows::new(
                op.data,
                op.candidates,
                wicks,
                first,
                stride,
            ) {
                Ok(rows) => Some(rows),
                Err(e) => {
                    println!("  GPU unavailable for candidate overlaps ({e}); using the host.");
                    None
                }
            }
        });

    move |x| {
        let host = || apply_owned_rows(op, &Overlap, None, x, first, stride);

        // As for the Fock product, retry failed rows on the host before the reduction.
        #[cfg(feature = "gpu")]
        let local = match device.as_mut().map(|rows| rows.apply(x)) {
            Some(Ok(y)) => y,
            Some(Err(e)) => {
                println!("  GPU candidate overlap failed ({e}); using the host.");
                device = None;
                host()
            }
            None => host(),
        };
        #[cfg(not(feature = "gpu"))]
        let local = host();

        // Remove the reference component from the full product `S x`.
        let mut y = all_reduce_array1(world, Array1::from_vec(local));
        let sx = p.s_0a.dot(x);
        for a in 0..y.len() {
            y[a] -= p.s_a0[a] * sx;
        }
        y
    }
}

/// Apply the projected first-order-space overlap matrix `Q` with the factorised one-body tables.
/// The tables apply `(F + \lambda S)x` for any scalar `\lambda`, so
/// `S x = (F + S)x - F x`, and then `Q_{ab} = S_{ab} - S_{a0} S_{0b}`. Each rank applies its
/// share of the target rows and the partial products are summed over ranks.
/// # Arguments:
/// - `op`: Matrix-free projected NOCI-PT2 operator data.
/// - `p`: Projection contractions represented in Krylov scalar `R`.
/// - `one_body`: Cached spin-factorised one-body operator.
/// - `scratch`: Reusable one-body contraction buffers in scalar `R`.
/// - `x`: Replicated Krylov vector to apply `Q` to.
/// - `world`: MPI communicator.
/// # Returns:
/// - `Array1<R>`: Globally reduced matrix-vector product `Q x`.
pub(in crate::noci::selected) fn apply_factorised_omega_s<T, R>(
    op: &PT2ProjectedOperator<'_, '_, '_, T>,
    p: &PT2Projection<R>,
    one_body: &OneBodyFactorisation<T>,
    scratch: &mut OneBodyScratch<T, R>,
    x: &Array1<R>,
    world: &impl Communicator,
) -> Array1<R>
where
    T: NOCIScalar,
    R: NOCIScalar + From<T> + Into<Complex64>,
{
    let partition = (world.rank() as usize, world.size() as usize);

    // `S x` as the difference of the one-body products at `\lambda = 1` and `\lambda = 0`.
    let fsx = one_body.apply_one_body(x, op.data, R::from_real(1.0), scratch, partition);
    let fx = one_body.apply_one_body(x, op.data, R::from_real(0.0), scratch, partition);
    let mut y = all_reduce_array1(world, fsx - fx);

    // Remove the component along the zeroth-order state.
    let sx = p.s_0a.dot(x);
    for a in 0..y.len() {
        y[a] -= p.s_a0[a] * sx;
    }

    y
}

/// Apply the explicit imaginary-shifted NOCI-PT2 matrix `M^\Omega + i \epsilon Q`.
/// # Arguments:
/// - `x`: Replicated Krylov vector.
/// - `imag_shift`: Imaginary shift strength.
/// - `fock`, `overlap`: Reusable projected Fock and overlap applications.
/// # Returns:
/// - `Array1<R>`: The shifted matrix-vector product.
pub(in crate::noci::selected) fn apply_shifted_omega_m<R: NOCIScalar>(
    x: &Array1<R>,
    imag_shift: f64,
    fock: &mut impl FnMut(&Array1<R>) -> Array1<R>,
    overlap: &mut impl FnMut(&Array1<R>) -> Array1<R>,
) -> Array1<R> {
    let mut y = fock(x);

    // For an unshifted solve the overlap workspace can remain uninitialised.
    if imag_shift != 0.0 {
        let iq = R::from_imag(imag_shift);
        let qx = overlap(x);

        for a in 0..y.len() {
            y[a] += iq * qx[a];
        }
    }

    y
}

/// Apply shared NOCI-PT2 projection correction to an unprojected one-body action.
/// # Arguments:
/// - `y`: Unprojected candidate-space action to correct in place.
/// - `p`: Projection contractions used to form `M^\Omega`.
/// - `sx`: Contraction `s_x = \sum_b S_{0b}x_b`.
/// - `fx`: Contraction `f_x = \sum_b F_{0b}x_b`.
/// - `imag_shift`: Imaginary scalar `i \epsilon`.
/// # Returns:
/// - `()`: Applies projection terms in place.
fn apply_projection_correction<R: NOCIScalar>(
    y: &mut Array1<R>,
    p: &PT2Projection<R>,
    sx: R,
    fx: R,
    imag_shift: R,
) {
    let scalar = R::from_real(2.0 * p.e0) - imag_shift;
    for a in 0..y.len() {
        y[a] += -p.f_a0[a] * sx - p.s_a0[a] * fx + scalar * p.s_a0[a] * sx;
    }
}

/// Fock variance `v_d = \sum_{\sigma i a} |f^\sigma_{ai}|^2` in each candidate's own frame.
/// A spin string contributes once for every occupied-to-virtual substitution, including
/// substitutions outside the candidate set. Reuse it wherever that spin string occurs.
/// # Arguments:
/// - `op`: Candidate space and generalised Fock matrices in the original parent frames.
/// # Returns:
/// - `Array1<f64>`: Variances in candidate order, independent of the imaginary shift.
pub(in crate::noci::selected) fn fock_variance<T: NOCIScalar>(
    op: &PT2ProjectedOperator<'_, '_, '_, T>
) -> Array1<f64> {
    let variance = |strings: &[SpinStringState], f: &Array2<T>| {
        strings
            .par_iter()
            .map(|string| {
                let mut v = 0.;
                for &a in &string.virtuals {
                    for &i in &string.occupied {
                        v += f[(a as usize, i as usize)].abs().powi(2);
                    }
                }
                v
            })
            .collect::<Vec<_>>()
    };
    let frames = op
        .fock
        .fock_mocache
        .iter()
        .enumerate()
        .map(|(parent, f)| {
            let strings = op.data.space.parent_spin_strings(parent);
            (
                variance(&strings.alpha, &f.fa),
                variance(&strings.beta, &f.fb),
            )
        })
        .collect::<Vec<_>>();
    Array1::from_iter(op.candidates.iter().map(|&index| {
        let d = op.data.space.spin_string_pair(index);
        let (alpha, beta) = &frames[d.parent];
        alpha[d.aid.0] + beta[d.bid.0]
    }))
}

/// Build a preconditioner for the projected NOCI-PT2 shifted Fock matrix.
/// # Arguments:
/// - `m_diag`: Diagonal of the unprojected candidate-candidate matrix `M`.
/// - `s_diag`: Optional diagonal of the unprojected candidate-candidate overlap matrix `S`.
/// - `variance`: Candidate Fock variances for the Fock-scaled Woodbury diagonal, if requested.
/// - `p`: Projection contractions used to form `M^\Omega`.
/// - `kind`: Requested SNOCI preconditioner type.
/// - `imag_shift`: Imaginary shift strength `\epsilon`.
/// # Returns:
/// - `Preconditioner<R>`: Preconditioner for applying an approximate inverse of `M^\Omega`.
/// # Panics
/// - If a nonzero shift is requested without the overlap diagonal.
pub(in crate::noci::selected) fn build_preconditioner<T, R>(
    m_diag: &Array1<T>,
    s_diag: Option<&Array1<T>>,
    variance: Option<&Array1<f64>>,
    p: &PT2Projection<R>,
    kind: crate::input::SNOCIPreconditioner,
    imag_shift: f64,
) -> Preconditioner<R>
where
    T: NOCIScalar,
    R: NOCIScalar + From<T>,
{
    let projected = matches!(kind, crate::input::SNOCIPreconditioner::Diag);
    let mut diag = if projected {
        build_omega_m_diag(m_diag, p)
    } else {
        m_diag.mapv(<R as From<T>>::from)
    };
    if imag_shift != 0.0 {
        // A projected diagonal uses Q for the imaginary shift. The Woodbury
        // correction includes the reference terms separately, so it uses S here.
        let s_diag = s_diag.expect("shifted preconditioner requires S diagonal");
        let iq = R::from_imag(imag_shift);
        if projected {
            diag.zip_mut_with(&build_omega_s_diag(s_diag, p), |d, &q| *d += iq * q);
        } else {
            diag.zip_mut_with(s_diag, |d, &s| *d += iq * <R as From<T>>::from(s));
        }
    }
    if let Some(variance) = variance {
        // Replace only `|D_d|` by `\sqrt{|D_d|^2 + v_d}`. The phase of a zero denominator
        // is undefined, so choose the positive real axis. Keep the rank-two update intact.
        diag.zip_mut_with(variance, |d, &v| {
            let magnitude = d.abs();
            let phase = if magnitude == 0. {
                R::from_real(1.)
            } else {
                *d / R::from_real(magnitude)
            };
            *d = phase * R::from_real(magnitude.hypot(v.sqrt()));
        });
    }
    Preconditioner::new(&diag, p, kind, imag_shift)
}

/// Build the diagonal of the projected candidate-candidate shifted Fock matrix `M^\Omega`.
///
/// # Arguments:
/// - `m_diag`: Diagonal of the unprojected candidate-candidate matrix `M`.
/// - `p`: Projection contractions used to form `M^\Omega`.
///
/// # Returns:
/// - `Array1<R>`: Diagonal entries of `M^\Omega`.
pub(in crate::noci::selected) fn build_omega_m_diag<T, R>(
    m_diag: &Array1<T>,
    p: &PT2Projection<R>,
) -> Array1<R>
where
    T: NOCIScalar,
    R: NOCIScalar + From<T>,
{
    let two_e0 = R::from_real(2.0 * p.e0);

    Array1::from_iter((0..m_diag.len()).map(|a| {
        <R as From<T>>::from(m_diag[a]) - p.f_a0[a] * p.s_0a[a] - p.s_a0[a] * p.f_0a[a]
            + two_e0 * p.s_a0[a] * p.s_0a[a]
    }))
}

/// Build the diagonal of the projected first-order-space overlap matrix `Q`.
/// # Arguments:
/// - `s_diag`: Diagonal of the unprojected candidate-candidate overlap matrix `S`.
/// - `p`: Projection contractions used to form `Q`.
/// # Returns:
/// - `Array1<R>`: Diagonal entries of `Q`.
pub(in crate::noci::selected) fn build_omega_s_diag<T, R>(
    s_diag: &Array1<T>,
    p: &PT2Projection<R>,
) -> Array1<R>
where
    T: NOCIScalar,
    R: NOCIScalar + From<T>,
{
    Array1::from_iter(
        (0..s_diag.len()).map(|a| <R as From<T>>::from(s_diag[a]) - p.s_a0[a] * p.s_0a[a]),
    )
}

/// Select the highest-scoring candidates above the selection threshold.
/// Symmetry-equivalent determinants have equal scores up to the GMRES tolerance, so a cut at
/// `max_add` that falls within such a group would choose between them by solver noise. The cut is
/// instead extended through every candidate whose score lies within a relative `TIETOL` of the last
/// one taken, so tied candidates are selected together and `max_add` may be exceeded.
/// # Arguments:
/// - `candidates`: Candidate determinants currently present in the pool.
/// - `candidate_scores`: Candidate importance scores.
/// - `sigma`: Selection threshold.
/// - `max_add`: Number of candidates to add before completing the last tied group.
/// # Returns:
/// - `Vec<NOCIIndex>`: Selected candidates sorted by decreasing score.
pub(in crate::noci::selected) fn select_candidates(
    candidates: &[NOCIIndex],
    candidate_scores: &[f64],
    sigma: f64,
    max_add: usize,
) -> Vec<NOCIIndex> {
    let mut ranked: Vec<(NOCIIndex, f64)> = candidates
        .iter()
        .copied()
        .zip(candidate_scores.iter().copied())
        .filter(|(_, score)| *score > sigma)
        .collect();

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Extend the cut through candidates tied with the last one taken.
    let mut n = max_add.min(ranked.len());
    if n > 0 {
        let last = ranked[n - 1].1;
        while n < ranked.len() && ranked[n].1 >= last * (1.0 - TIETOL) {
            n += 1;
        }
    }

    ranked.into_iter().take(n).map(|(state, _)| state).collect()
}
