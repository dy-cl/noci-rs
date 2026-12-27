// maths/cpu/gmres.rs
//! Host Arnoldi basis and GMRES vector operations. Fixed chunks keep the summation
//! order independent of the number of Rayon threads.

// Standard library imports.
use std::ops::Range;

// External crate imports.
use ndarray::{Array1, Array2, Axis, s};
use rayon::prelude::*;

// Crate-root imports.
use crate::NOCIScalar;

// Parent/sibling imports.
use super::{ArnoldiRows, CHUNK, KrylovSpace, RestartSpace, from_lanes};

/// Vectors on the host, replicated by default.
#[derive(Default)]
pub struct HostKrylov {
    /// Row ownership agreed by all ranks, absent for a replicated basis.
    rows: Option<ArnoldiRows>,
}

/// Arnoldi basis of one restart cycle on the host.
pub struct HostBasis<T: NOCIScalar> {
    /// Local part of each basis column, allocated as the basis grows.
    q: Vec<Array1<T>>,
    /// Number of rows held on this rank.
    n: usize,
}

impl HostKrylov {
    /// Create a host vector space for a GMRES solve.
    /// # Arguments:
    /// - `rows`: Local rows and communicator of a distributed solve, if any.
    /// # Returns:
    /// - `Self`: Host vector space.
    pub(crate) fn new(rows: Option<ArnoldiRows>) -> Self {
        Self { rows }
    }

    /// Reconstruct a full direction `q_k` or solution update `Q y` before preconditioning.
    /// # Arguments:
    /// - `self`: Host vector space.
    /// - `rows`: Ranks and row intervals sharing the basis.
    /// - `part`: Local entries of the vector.
    /// # Returns:
    /// - `Array1<T>`: Replicated vector on this rank.
    fn gather<T: NOCIScalar>(
        &self,
        rows: &ArnoldiRows,
        part: &Array1<T>,
    ) -> Array1<T> {
        rows.gather(
            |send| read_lanes(part, send),
            |full| Array1::from_iter(full.chunks_exact(T::LANES).map(from_lanes::<T>)),
        )
    }

    /// Sum partial products `y = \sum_p y_p` using the basis communicator if distributed.
    /// # Arguments:
    /// - `self`: Host vector space.
    /// - `v`: Local partial product.
    /// # Returns:
    /// - `bool`: Whether the sum replaced `v`. A replicated basis leaves `v` unchanged.
    pub(crate) fn sum_product<T: NOCIScalar>(
        &self,
        v: &mut [T],
    ) -> bool {
        let Some(rows) = &self.rows else {
            return false;
        };

        // Use the same storage for full operator products and small Hessenberg columns.
        rows.sum_product(
            v,
            v.len() * T::LANES,
            |v, send| read_lanes(v, send),
            |v, recv| {
                for (x, lanes) in v.iter_mut().zip(recv.chunks_exact(T::LANES)) {
                    *x = from_lanes(lanes);
                }
            },
        );

        true
    }
}

impl<T: NOCIScalar> RestartSpace<T> for HostKrylov {
    /// Rotate the local basis in place by `Q P` and retain the leading columns.
    /// # Arguments:
    /// - `self`: Vector space holding the basis.
    /// - `q`: Basis to rotate.
    /// - `change`: Columns of `P` in the old basis.
    /// # Returns:
    /// - `()`: The new basis replaces the first columns of `q`.
    fn rotate(
        &self,
        q: &mut Self::Basis,
        change: &Array2<T>,
    ) {
        // Rotate one strip of candidate rows at a time. The old columns can be overwritten
        // immediately after their strip has been read.
        let n = q.n;
        for start in (0..n).step_by(CHUNK) {
            let end = (start + CHUNK).min(n);
            let mut strip = Array2::zeros((change.nrows(), end - start));
            for (mut row, v) in strip.rows_mut().into_iter().zip(q.q.iter()) {
                row.assign(&v.slice(s![start..end]));
            }
            let rotated = change.t().dot(&strip);
            for (v, row) in q.q.iter_mut().zip(rotated.rows()) {
                v.slice_mut(s![start..end]).assign(&row);
            }
        }
        q.q.truncate(change.ncols());
    }

    /// Identify the global rows of a basis vector resident on this rank.
    /// # Arguments:
    /// - `self`: Vector space with the current row distribution.
    /// - `n`: Global length of the vector.
    /// # Returns:
    /// - `Range<usize>`: Rows of the local part of a column.
    fn rows(
        &self,
        n: usize,
    ) -> Range<usize> {
        self.rows.as_ref().map_or(0..n, |rows| rows.local.clone())
    }

    /// Copy the assigned part of column `k` to the host for a restart.
    /// # Arguments:
    /// - `self`: Vector space holding the basis.
    /// - `q`: Basis to read.
    /// - `k`: Zero-based column index.
    /// - `rows`: Global rows assigned to this rank.
    /// # Returns:
    /// - Coefficients in global row order.
    fn column(
        &self,
        q: &Self::Basis,
        k: usize,
        rows: Range<usize>,
    ) -> Vec<T> {
        // Checkpoint ranges are global even when the column starts on a later rank.
        let start = self.rows.as_ref().map_or(0, |layout| layout.local.start);
        q.q[k]
            .slice(s![rows.start - start..rows.end - start])
            .to_vec()
    }

    /// Restore the local part of column `k` from a checkpoint.
    /// # Arguments:
    /// - `self`: Vector space holding the basis.
    /// - `q`: Basis to restore.
    /// - `k`: Zero-based column index.
    /// - `entries`: Local coefficients in global row order.
    /// # Returns:
    /// - `()`: The basis now contains columns zero through `k`.
    fn restore(
        &self,
        q: &mut Self::Basis,
        k: usize,
        entries: Vec<T>,
    ) {
        if k == 0 {
            q.q.clear();
        }
        q.q.push(Array1::from(entries));
    }
}

impl<T: NOCIScalar> KrylovSpace<T> for HostKrylov {
    type Vector = Array1<T>;
    type Basis = HostBasis<T>;

    /// Zero vector.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `n`: Vector length.
    /// # Returns:
    /// - `Array1<T>`: Zero vector of length `n`.
    fn zeros(
        &self,
        n: usize,
    ) -> Array1<T> {
        Array1::from_elem(n, T::from_real(0.0))
    }

    /// Length of a vector.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Vector.
    /// # Returns:
    /// - `usize`: Number of entries of `v`.
    fn length(
        &self,
        v: &Array1<T>,
    ) -> usize {
        v.len()
    }

    /// Copy of a vector.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Vector to copy.
    /// # Returns:
    /// - `Array1<T>`: Independent copy of `v`.
    fn copy(
        &self,
        v: &Array1<T>,
    ) -> Array1<T> {
        v.clone()
    }

    /// Conjugated inner product `x^\dagger y`, summing fixed chunks in parallel and the chunk
    /// sums in order.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `x`: Left vector.
    /// - `y`: Right vector.
    /// # Returns:
    /// - `T`: Inner product `x^\dagger y`.
    /// # Panics
    /// - If either vector is not contiguous, which no GMRES vector is.
    fn inner_product(
        &self,
        x: &Array1<T>,
        y: &Array1<T>,
    ) -> T {
        let zero = T::from_real(0.0);

        // `\sum_c \sum_{i \in c} x_i^* y_i`, one partial sum per fixed chunk `c`.
        let parts = x
            .as_slice()
            .unwrap()
            .par_chunks(CHUNK)
            .zip(y.as_slice().unwrap().par_chunks(CHUNK))
            .map(|(xc, yc)| {
                xc.iter()
                    .zip(yc)
                    .fold(zero, |acc, (&xi, &yi)| acc + xi.conj() * yi)
            })
            .collect::<Vec<_>>();

        parts.into_iter().fold(zero, |acc, part| acc + part)
    }

    /// Euclidean norm, summing fixed chunks in parallel and the chunk sums in order.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Vector to norm.
    /// # Returns:
    /// - `f64`: Euclidean norm of `v`.
    /// # Panics
    /// - If `v` is not contiguous, which no GMRES vector is.
    fn vector_norm(
        &self,
        v: &Array1<T>,
    ) -> f64 {
        // `\lVert v\rVert^2 = \sum_c \sum_{i \in c} |v_i|^2`, one partial sum per fixed chunk `c`.
        let parts = v
            .as_slice()
            .unwrap()
            .par_chunks(CHUNK)
            .map(|c| c.iter().map(|&x| x.abs() * x.abs()).sum::<f64>())
            .collect::<Vec<_>>();

        parts.into_iter().sum::<f64>().sqrt()
    }

    /// Combine the local norms of the orthogonalised direction,
    /// `\lVert w\rVert = (\sum_p \lVert w_p\rVert^2)^{1/2}`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Rows of the direction held on this rank.
    /// # Returns:
    /// - `f64`: Norm of the full direction.
    fn direction_norm(
        &self,
        v: &Array1<T>,
    ) -> f64 {
        let norm = self.vector_norm(v);
        self.rows.as_ref().map_or(norm, |rows| rows.norm(norm))
    }

    /// Agree on the true residual norm before testing convergence or starting a cycle.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `v`: Replicated residual on this rank.
    /// # Returns:
    /// - `f64`: The same norm for every rank of a distributed solve.
    fn residual_norm(
        &self,
        v: &Array1<T>,
    ) -> f64 {
        let norm = self.vector_norm(v);
        self.rows
            .as_ref()
            .map_or(norm, |rows| rows.residual_norm(norm))
    }

    /// Scale a vector in place, `v \leftarrow a v`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `a`: Scale factor.
    /// - `v`: Vector to scale.
    /// # Returns:
    /// - `()`: Scales `v` in place.
    fn scale(
        &self,
        a: T,
        v: &mut Array1<T>,
    ) {
        v.par_mapv_inplace(|vi| a * vi);
    }

    /// Add a scaled vector in place, `y \leftarrow y + a x`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `a`: Scale factor.
    /// - `x`: Vector to add.
    /// - `y`: Vector to update.
    /// # Returns:
    /// - `()`: Updates `y` in place.
    fn scaled_add(
        &self,
        a: T,
        x: &Array1<T>,
        y: &mut Array1<T>,
    ) {
        y.scaled_add(a, x);
    }

    /// Start the Arnoldi basis of a restart cycle with `q_0 = r / \beta`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `r`: Residual at the start of the cycle.
    /// - `beta`: Norm of `r`.
    /// - `capacity`: Largest number of basis vectors the cycle can hold.
    /// # Returns:
    /// - `HostBasis<T>`: Basis holding `q_0`.
    fn basis(
        &self,
        r: &Array1<T>,
        beta: f64,
        capacity: usize,
    ) -> HostBasis<T> {
        // Store only the owned rows of `q_0 = r / \beta`.
        let local = self
            .rows
            .as_ref()
            .map_or(0..r.len(), |rows| rows.local.clone());
        let n = local.len();
        let mut q = Vec::with_capacity(capacity);
        q.push(r.slice(s![local]).mapv(|ri| ri / T::from_real(beta)));

        HostBasis { q, n }
    }

    /// Normalise an orthogonalised Arnoldi vector and append it to the basis,
    /// `q_{k+1} = w / \lVert w\rVert`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `q`: Arnoldi basis.
    /// - `w`: Orthogonalised Arnoldi vector.
    /// - `norm`: Norm of `w`.
    /// # Returns:
    /// - `()`: Appends `q_{k+1}` to `q`.
    fn extend(
        &self,
        q: &mut HostBasis<T>,
        mut w: Array1<T>,
        norm: f64,
    ) {
        w.par_mapv_inplace(|wi| wi / T::from_real(norm));
        q.q.push(w);
    }

    /// Apply the right preconditioner to one basis vector, `z_k = M^{-1} q_k`.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `q`: Arnoldi basis.
    /// - `k`: Index of the basis vector.
    /// - `precondition`: Right preconditioner `M^{-1}`.
    /// # Returns:
    /// - `Array1<T>`: Preconditioned vector `z_k`.
    fn precondition<P>(
        &self,
        q: &HostBasis<T>,
        k: usize,
        precondition: &P,
    ) -> Array1<T>
    where
        P: Fn(&Array1<T>) -> Array1<T>,
    {
        // The right preconditioner acts on a complete column.
        if let Some(rows) = &self.rows {
            return precondition(&self.gather(rows, &q.q[k]));
        }

        precondition(&q.q[k])
    }

    /// Orthogonalise an Arnoldi vector against the first `k + 1` basis vectors by classical
    /// Gram-Schmidt applied twice, `h = Q^\dagger w`, `w \leftarrow w - Q h`. Each pass is one
    /// sweep for every product and one for the update.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `q`: Arnoldi basis.
    /// - `w`: Full Arnoldi vector on entry, orthogonalised local rows on return.
    /// - `k`: Current Arnoldi iteration in the restart cycle.
    /// # Returns:
    /// - `Vec<T>`: Hessenberg column `h_{jk}`, `j \le k`, the sum of both passes.
    fn orthogonalise(
        &self,
        q: &HostBasis<T>,
        w: &mut Array1<T>,
        k: usize,
    ) -> Vec<T> {
        // Copy the local rows so the basis does not retain a full vector per column.
        if let Some(rows) = &self.rows {
            *w = w.slice(s![rows.local.clone()]).to_owned();
        }

        let mut h = vec![T::from_real(0.0); k + 1];

        for _ in 0..2 {
            // `h = Q^\dagger w` in one sweep over fixed chunks of `w`, each read once against the
            // same chunk of every basis vector, `p_{cj} = (\sum_{i \in c} q_{ji} w_i^*)^*`.
            let parts = w
                .axis_chunks_iter(Axis(0), CHUNK)
                .into_par_iter()
                .enumerate()
                .map(|(c, wc)| {
                    let start = c * CHUNK;
                    let wc = wc.mapv(|wi| wi.conj());
                    q.q[..=k]
                        .iter()
                        .map(|qj| qj.slice(s![start..start + wc.len()]).dot(&wc).conj())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();

            // `h_j = \sum_c p_{cj}`, summed in chunk order whatever the thread count.
            let mut hk = vec![T::from_real(0.0); k + 1];
            for part in parts {
                for (hj, pj) in hk.iter_mut().zip(part) {
                    *hj += pj;
                }
            }

            // Each block contributes to every coefficient of the projection.
            self.sum_product(&mut hk);

            // `w \leftarrow w - Q h` in a second sweep, each chunk of `w` updated in place by the
            // same chunk of every basis vector.
            w.axis_chunks_iter_mut(Axis(0), CHUNK)
                .into_par_iter()
                .enumerate()
                .for_each(|(c, mut wc)| {
                    let start = c * CHUNK;
                    for (qj, &hj) in q.q[..=k].iter().zip(&hk) {
                        wc.scaled_add(-hj, &qj.slice(s![start..start + wc.len()]));
                    }
                });

            // Accumulate this pass into the Hessenberg column, `h \leftarrow h + h^{\text{pass}}`.
            for (hj, &pass) in h.iter_mut().zip(&hk) {
                *hj += pass;
            }
        }

        h
    }

    /// Combine basis vectors, `u = \sum_j y_j q_j`. Each fixed chunk of `u` accumulates the same
    /// chunk of every basis vector.
    /// # Arguments:
    /// - `self`: Vector space.
    /// - `q`: Arnoldi basis.
    /// - `y`: Expansion coefficients, one per leading basis vector.
    /// - `_n`: Global vector length. The local length is stored in `q`.
    /// # Returns:
    /// - `Array1<T>`: Combination `u`.
    fn combine(
        &self,
        q: &HostBasis<T>,
        y: &[T],
        _n: usize,
    ) -> Array1<T> {
        // `u_c = \sum_j y_j q_{j,c}` for every fixed chunk `c`, chunks in parallel.
        let mut u = Array1::from_elem(q.n, T::from_real(0.0));
        u.axis_chunks_iter_mut(Axis(0), CHUNK)
            .into_par_iter()
            .enumerate()
            .for_each(|(c, mut uc)| {
                let start = c * CHUNK;
                for (qj, &yj) in q.q.iter().zip(y) {
                    uc.scaled_add(yj, &qj.slice(s![start..start + uc.len()]));
                }
            });

        // Gather the correction once, after combining all local columns.
        if let Some(rows) = &self.rows {
            return self.gather(rows, &u);
        }

        u
    }
}

/// Pack host entries into the real or interleaved complex MPI buffer.
/// # Arguments:
/// - `v`: Scalar entries in candidate order.
/// - `send`: Send buffer of one or two doubles per scalar.
/// # Returns:
/// - `()`: Fills the send buffer.
fn read_lanes<'a, T: NOCIScalar + 'a>(
    v: impl IntoIterator<Item = &'a T>,
    send: &mut [f64],
) {
    for (x, lanes) in v.into_iter().zip(send.chunks_exact_mut(T::LANES)) {
        lanes.copy_from_slice(&[x.re(), x.im()][..T::LANES]);
    }
}
