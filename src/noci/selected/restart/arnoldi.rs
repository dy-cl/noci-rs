// noci/selected/restart/arnoldi.rs
//! An interrupted Arnoldi cycle. Store the rotated least-squares problem once and stream
//! disjoint rows of the basis from each rank, even if the basis is replicated.

// Standard library imports.
use std::path::Path;

// External crate imports.
use hdf5::File;
use ndarray::{Array2, Array3, s};
use num_complex::Complex64;

// Crate-root imports.
use crate::NOCIScalar;
use crate::input::{SNOCIOptions, SNOCIPreconditioner};
use crate::maths::gmres::{ArnoldiCycle, RestartSpace, interval};

/// A live cycle is read only after its operator, preconditioner and Krylov space exist.
pub(super) struct Pending {
    /// Columns of the reduced problem already built.
    pub(super) k: usize,
    /// Columns carried over from the previous cycle. They cost no fresh operator applications.
    pub(super) retained: usize,
    /// Rank groups in the saved file.
    ranks: usize,
    /// True residual RMS at the start of the interrupted cycle.
    rms: f64,
    /// Phase relating the reconstructed root to the saved root.
    pub(super) phase: Complex64,
}

/// Real and imaginary parts of a scalar.
fn pair<T: Into<Complex64>>(z: T) -> [f64; 2] {
    let z = z.into();
    [z.re, z.im]
}

/// Store this rank's part of the Arnoldi basis after the most recent Givens rotation.
/// # Arguments:
/// - `path`: Unpublished file with the amplitudes at the start of the cycle.
/// - `opts`: SNOCI options defining the preconditioner.
/// - `layout`: Global candidate count, rank and number of ranks.
/// - `space`: Vector storage of the solve.
/// - `cycle`: Active Krylov basis and least-squares problem.
/// # Returns:
/// - `hdf5::Result<()>`: Error of a failed write.
pub(super) fn write<R, S>(
    path: &Path,
    opts: &SNOCIOptions,
    layout: (usize, usize, usize),
    space: &S,
    cycle: &ArnoldiCycle<R, S>,
) -> hdf5::Result<()>
where
    R: NOCIScalar + Into<Complex64>,
    S: RestartSpace<R>,
{
    let (n, rank, ranks) = layout;
    let k = cycle.kfinal;
    let file = File::open_rw(path)?;
    {
        let group = file
            .group(&format!("rank_{rank}"))?
            .create_group("arnoldi")?;
        if rank == 0 {
            let h = Array3::from_shape_fn((k + 1, k, 2), |(i, j, l)| pair(cycle.h[[i, j]])[l]);
            let g = Array2::from_shape_fn((k + 1, 2), |(i, l)| pair(cycle.g[i])[l]);
            let sn = Array2::from_shape_fn((k, 2), |(i, l)| pair(cycle.sn[i])[l]);
            group
                .new_dataset_builder()
                .with_data(opts.preconditioner.as_str().as_bytes())
                .create("preconditioner")?;
            if matches!(opts.preconditioner, SNOCIPreconditioner::WallChebyshev) {
                group
                    .new_dataset_builder()
                    .with_data(&[opts.chebyshev_order as u64])
                    .create("chebyshev_order")?;
            }
            group
                .new_dataset_builder()
                .with_data(&h)
                .create("hessenberg")?;
            group.new_dataset_builder().with_data(&g).create("rhs")?;
            group
                .new_dataset_builder()
                .with_data(&cycle.cs[..k])
                .create("cosines")?;
            group.new_dataset_builder().with_data(&sn).create("sines")?;
            if cycle.retained() != 0 {
                let n = cycle.leading.nrows();
                let leading =
                    Array3::from_shape_fn((n, n, 2), |(i, j, l)| pair(cycle.leading[[i, j]])[l]);
                group
                    .new_dataset_builder()
                    .with_data(&leading)
                    .create("leading")?;
            }
        }

        let rows = interval(n, rank, ranks);
        let q = group
            .new_dataset::<f64>()
            .shape((k + 1, rows.len(), 2))
            .create("vectors")?;
        if !rows.is_empty() {
            let mut pairs = Array2::zeros((rows.len(), 2));
            for j in 0..=k {
                let column = space.column(&cycle.q, j, rows.clone());
                for (mut row, z) in pairs.rows_mut().into_iter().zip(column) {
                    [row[0], row[1]] = pair(z);
                }
                if !pairs.iter().all(|v| v.is_finite()) {
                    return Err("Nonfinite Arnoldi column".into());
                }
                q.write_slice(&pairs, s![j, .., ..])?;
            }
        }
    }
    file.flush()?;
    file.close()
}

impl Pending {
    /// Check the compatibility and size of the saved subspace before allocating the basis.
    /// # Arguments:
    /// - `file`: Restart being loaded.
    /// - `opts`: Options of the resumed solve.
    /// - `ranks`: Number of saved rank groups.
    /// - `progress`: Total completed steps and true RMS residual at the cycle start.
    /// # Returns:
    /// - `hdf5::Result<Option<Self>>`: Saved cycle when the solve was stopped mid-cycle.
    pub(super) fn read(
        file: &File,
        opts: &SNOCIOptions,
        ranks: usize,
        progress: (usize, f64),
    ) -> hdf5::Result<Option<Self>> {
        if !file.group("rank_0")?.link_exists("arnoldi") {
            return Ok(None);
        }
        let group = file.group("rank_0/arnoldi")?;
        let k = group.dataset("cosines")?.size();
        let (total, rms) = progress;
        let retained = if group.link_exists("leading") {
            let dims = group.dataset("leading")?.shape();
            if dims.len() != 3
                || dims[0] < 2
                || dims[0] != dims[1]
                || dims[2] != 2
                || dims[0] - 1 > k
            {
                return Err("Invalid saved GMRES-DR leading block".into());
            }
            dims[0] - 1
        } else {
            0
        };
        let same = group.dataset("preconditioner")?.read_raw::<u8>()?
            == opts.preconditioner.as_str().as_bytes()
            && (!matches!(opts.preconditioner, SNOCIPreconditioner::WallChebyshev)
                || group.dataset("chebyshev_order")?.read_raw::<u64>()?
                    == [opts.chebyshev_order as u64]);
        if !same {
            // At a cycle boundary only the deflation directions depend on the old right
            // preconditioner. Discard them and start from the saved amplitudes.
            if k > 0 && k == retained && total < opts.gmres.max_iter {
                return Ok(None);
            }
            return Err(
                "An interrupted GMRES cycle requires the same preconditioner and Chebyshev order"
                    .into(),
            );
        }
        if k == 0
            || k - retained > total
            || k > opts.gmres.restart
            || retained >= opts.gmres.restart
            || total >= opts.gmres.max_iter
        {
            return Err(format!("Saved {k} Arnoldi steps at iteration {total}. Set gmres.restart >= {k} and gmres.max_iter > {total}").into());
        }
        Ok(Some(Self {
            k,
            retained,
            ranks,
            rms,
            phase: Complex64::new(1., 0.),
        }))
    }

    /// Resume from the saved Givens rotations and columns, redistributing on the new ranks.
    /// # Arguments:
    /// - `path`: Restart file shared by all ranks.
    /// - `space`: Vector storage of the new solve.
    /// - `cycle`: Freshly allocated basis and small problem.
    /// - `n`: Full length of one Arnoldi vector.
    /// - `rms`: True residual RMS recomputed from the saved amplitudes.
    /// # Returns:
    /// - `hdf5::Result<()>`: Error if the cycle cannot be continued.
    pub(super) fn restore<R, S>(
        &self,
        path: &str,
        space: &S,
        cycle: &mut ArnoldiCycle<R, S>,
        n: usize,
        rms: f64,
    ) -> hdf5::Result<()>
    where
        R: NOCIScalar + Into<Complex64>,
        S: RestartSpace<R>,
    {
        let k = self.k;
        if (self.rms - rms).abs() > 1e-12 + self.rms * 1e-7
            || !rms.is_finite()
            || k > cycle.cs.len()
        {
            return Err("SNOCI restart residual or Arnoldi capacity mismatch".into());
        }
        let file = File::open(path)?;
        let group = file.group("rank_0/arnoldi")?;
        let h = group.dataset("hessenberg")?.read::<f64, ndarray::Ix3>()?;
        let g = group.dataset("rhs")?.read_2d::<f64>()?;
        let cs = group.dataset("cosines")?.read_1d::<f64>()?;
        let sn = group.dataset("sines")?.read_2d::<f64>()?;
        if h.dim() != (k + 1, k, 2)
            || g.dim() != (k + 1, 2)
            || cs.len() != k
            || sn.dim() != (k, 2)
            || !h
                .iter()
                .chain(&g)
                .chain(&cs)
                .chain(&sn)
                .all(|v| v.is_finite())
        {
            return Err("Invalid saved Arnoldi least-squares problem".into());
        }
        if self.retained > 0 {
            let left = group.dataset("leading")?.read::<f64, ndarray::Ix3>()?;
            if !left.iter().all(|x| x.is_finite()) {
                return Err("Nonfinite GMRES-DR rotation".into());
            }
            let n = self.retained + 1;
            cycle.leading = Array2::from_shape_fn((n, n), |(i, j)| {
                R::from_complex(Complex64::new(left[[i, j, 0]], left[[i, j, 1]]))
            });
        }
        for i in 0..=k {
            cycle.g[i] = R::from_complex(Complex64::new(g[[i, 0]], g[[i, 1]]));
            for j in 0..k {
                cycle.h[[i, j]] = R::from_complex(Complex64::new(h[[i, j, 0]], h[[i, j, 1]]));
            }
            if i < k {
                cycle.cs[i] = cs[i];
                cycle.sn[i] = R::from_complex(Complex64::new(sn[[i, 0]], sn[[i, 1]]));
            }
        }

        // The current basis may be replicated or distributed over a different number of GPUs.
        // Intersect the new rows with the saved rows once, then transfer one column at a time.
        let local = space.rows(n);
        let mut blocks = Vec::new();
        for rank in 0..self.ranks {
            let rows = interval(n, rank, self.ranks);
            let range = rows.start.max(local.start)..rows.end.min(local.end);
            if !range.is_empty() {
                let data = file.dataset(&format!("rank_{rank}/arnoldi/vectors"))?;
                if data.shape() != [k + 1, rows.len(), 2] {
                    return Err("Invalid Arnoldi basis dimensions".into());
                }
                blocks.push((data, range.start - rows.start..range.end - rows.start));
            }
        }
        for j in 0..=k {
            let mut column = Vec::with_capacity(local.len());
            for (data, rows) in &blocks {
                let entries = data.read_slice_2d::<f64, _>(s![j, rows.clone(), ..])?;
                if !entries.iter().all(|v| v.is_finite()) {
                    return Err("Nonfinite saved Arnoldi column".into());
                }
                column.extend(
                    entries
                        .rows()
                        .into_iter()
                        .map(|z| R::from_complex(self.phase * Complex64::new(z[0], z[1]))),
                );
            }
            space.restore(&mut cycle.q, j, column);
        }
        cycle.kfinal = k;
        Ok(())
    }
}
