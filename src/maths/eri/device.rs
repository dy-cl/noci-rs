// maths/eri/device.rs
//! `DeviceERIs`, the GPU counterpart of the host `ERITransform` on `Array4<f64>` in `eri.rs`: the
//! AO two-electron integrals resident on a GPU in the chemistry scalar `T`, with the AO-to-MO
//! transformation and the Coulomb and exchange contractions of the Wick build as cuBLAS products.
//! The transformation follows the host's three stages, each into a buffer of the same layout, and
//! the result returns to the host array the build writes into the slab. One transformation runs at
//! a time: the build's parallel loops take the buffers in turn.

// Standard library imports.
use std::sync::Mutex;

// External crate imports.
use cudarc::driver::{CudaSlice, DriverError};
use ndarray::{Array2, Array4, ArrayViewMut4};

// Crate-root imports.
use crate::NOCIScalar;
use crate::gpu::{Blas, Device, download, upload};

// Parent/sibling imports.
use super::ERITransform;

/// AO two-electron integrals on a GPU.
pub(crate) struct DeviceERIs<T: NOCIScalar> {
    /// GPU holding the integrals.
    device: Device,
    /// Integrals `(\mu\nu|\lambda\sigma)` in the chemistry scalar, row-major
    /// `[\mu, \nu, \lambda, \sigma]` as on the host.
    eri: CudaSlice<T::Device>,
    /// Number of basis functions.
    nbas: usize,
    /// cuBLAS handle and transformation buffers, held by one transformation or contraction at a
    /// time.
    scratch: Mutex<DeviceERIAO2MOScratch<T>>,
}

/// cuBLAS handle and reusable buffers for AO-to-MO ERI transformations on a GPU, the counterpart
/// of `ERIAO2MOScratch`, sized for transformations to `nmo` orbitals on every index.
struct DeviceERIAO2MOScratch<T: NOCIScalar> {
    /// cuBLAS handle bound to the stream of the integrals.
    blas: Blas,
    /// `Quarter-transformed (\mu\nu\lambda|s) block of one \mu.`
    quarter: CudaSlice<T::Device>,
    /// `Half-transformed (\mu\nu|rs) buffer.`
    worka: CudaSlice<T::Device>,
    /// `Three-quarter-transformed (\mu q|rs) buffer.`
    workb: CudaSlice<T::Device>,
    /// `Transformed (pq|rs) buffer.`
    out: CudaSlice<T::Device>,
}

impl<T: NOCIScalar> DeviceERIs<T> {
    /// Copy the AO integrals to the GPU in the chemistry scalar and reserve the transformation
    /// buffers, so a GPU without room for them is found before any intermediate is built.
    /// # Arguments:
    /// - `eri`: AO basis ERIs in `[\mu, \nu, \lambda, \sigma]` order.
    /// - `nmo`: Number of MOs on each index of the transformations.
    /// # Returns:
    /// - `Result<DeviceERIs<T>, DriverError>`: The integrals on the GPU.
    /// # Errors
    /// - If the GPU cannot be opened or cannot hold the integrals and buffers.
    /// # Panics
    /// - If `eri` is not in standard contiguous layout.
    pub(crate) fn new(
        eri: &Array4<f64>,
        nmo: usize,
    ) -> Result<Self, DriverError> {
        let device = Device::new()?;
        let stream = &device.stream;

        let nbas = eri.shape()[0];
        let block = nbas * nbas * nbas;

        // Copy the integrals one `\mu` block of `n^3` at a time, so the host holds a single block
        // in the GPU layout of the chemistry scalar.
        let values = eri.as_slice().expect("contiguous AO integrals");

        // SAFETY: every block is written below before any product reads it.
        let mut device_eri = unsafe { stream.alloc::<T::Device>(nbas * block) }?;
        for (mu, values) in values.chunks(block).enumerate() {
            let values = values
                .iter()
                .map(|&x| T::from_real(x).to_device())
                .collect::<Vec<_>>();
            let mut target = device_eri.slice_mut(mu * block..(mu + 1) * block);

            stream.memcpy_htod(&values, &mut target)?;
        }

        // SAFETY: every buffer is written in full by a product with `\beta = 0` before it is read.
        let scratch = unsafe {
            DeviceERIAO2MOScratch {
                blas: Blas::new(stream),
                quarter: stream.alloc::<T::Device>(nbas * nbas * nmo)?,
                worka: stream.alloc::<T::Device>(nbas * nbas * nmo * nmo)?,
                workb: stream.alloc::<T::Device>(nbas * nmo * nmo * nmo)?,
                out: stream.alloc::<T::Device>(nmo * nmo * nmo * nmo)?,
            }
        };

        Ok(Self {
            device,
            eri: device_eri,
            nbas,
            scratch: Mutex::new(scratch),
        })
    }
}

impl<T: NOCIScalar> ERITransform<T> for DeviceERIs<T> {
    /// Transform the AO integrals on the GPU in the host's three stages: the first
    /// half-transformation of every AO pair, then `\nu \to q` for each `\mu`, then `\mu \to p`
    /// in one product whose rows follow the `[p, q, r, s]` output order.
    /// # Arguments:
    /// - `self`: Integrals on the GPU.
    /// - `c_mu_p`: `MO coefficients C_{\mu,p}, conjugated in the transform.`
    /// - `c_nu_q`: `MO coefficients C_{\nu,q}.`
    /// - `c_lam_r`: `MO coefficients C_{\lambda,r}, conjugated in the transform.`
    /// - `c_sig_s`: `MO coefficients C_{\sigma,s}.`
    /// - `out`: Output ERIs in `[p, q, r, s]` order.
    /// # Returns
    /// - `()`: Writes the `[p, q, r, s]` tensor into `out`.
    /// # Panics
    /// - If `out` is not in standard contiguous layout, a coefficient has more columns than the
    ///   buffers were sized for, or a copy fails.
    fn eri_ao2mo_hermitian_into(
        &self,
        c_mu_p: &Array2<T>,
        c_nu_q: &Array2<T>,
        c_lam_r: &Array2<T>,
        c_sig_s: &Array2<T>,
        mut out: ArrayViewMut4<'_, T>,
    ) {
        let nbas = self.nbas;
        let (nmop, nmoq, nmor, nmos) = (
            c_mu_p.ncols(),
            c_nu_q.ncols(),
            c_lam_r.ncols(),
            c_sig_s.ncols(),
        );

        let nrs = nmor * nmos;
        let nqrs = nmoq * nrs;

        // Unbatched products and the scalars `0` and `1`.
        let single = (1, [0, 0, 0]);
        let (zero, one) = (T::zero(), T::one());

        // Hermitian MO integrals conjugate the bra-side coefficients `C^*_{\mu p}` and
        // `C^*_{\lambda r}`; the transposes are the left factors of the products below, each
        // copied to the GPU in row-major order.
        let coefficients = |c: &Array2<T>| {
            let c = c.as_standard_layout();
            upload(&self.device.stream, c.as_slice().expect("standard layout"))
                .expect("failed to copy MO coefficients to the GPU")
        };

        let c_mu_t = coefficients(&c_mu_p.t().mapv(|z| z.conj()));
        let c_nu_t = coefficients(&c_nu_q.t().to_owned());
        let c_lam_t = coefficients(&c_lam_r.t().mapv(|z| z.conj()));
        let c_sig_s = coefficients(c_sig_s);

        let mut scratch = self.scratch.lock().expect("GPU ERI buffers poisoned");
        let DeviceERIAO2MOScratch {
            blas,
            quarter,
            worka,
            workb,
            out: transformed,
        } = &mut *scratch;

        // First half-transformation of each AO pair,
        // `(\mu\nu|rs) = [C_\lambda^\dagger (\mu\nu|\cdot\cdot) C_\sigma]_{rs}`, stored as
        // `[\mu, \nu, r, s]`, one `\mu` at a time.
        let block = nbas * nbas * nbas;
        for mu in 0..nbas {
            // `(\mu\nu\lambda|s) = \sum_\sigma (\mu\nu|\lambda\sigma) C_{\sigma s}`, every
            // `(\nu\lambda)` row in one product.
            let eri = self.eri.slice(mu * block..(mu + 1) * block);
            blas.gemm(
                (false, false),
                (nbas * nbas, nmos, nbas),
                (nbas, nmos, nmos),
                (&eri, &c_sig_s),
                (one, zero),
                single,
                quarter,
            );

            // `(\mu\nu|rs) = \sum_\lambda C^*_{\lambda r} (\mu\nu\lambda|s)`, one product per
            // `\nu`.
            let mut dst = worka.slice_mut(mu * nbas * nrs..(mu + 1) * nbas * nrs);
            blas.gemm(
                (false, false),
                (nmor, nmos, nbas),
                (nbas, nmos, nmos),
                (&c_lam_t, &*quarter),
                (one, zero),
                (nbas, [0, nbas * nmos, nrs]),
                &mut dst,
            );
        }

        // Contract `\nu \to q` for each `\mu`, `(\mu q|rs) = \sum_\nu C_{\nu q} (\mu\nu|rs)`,
        // stored as `[\mu, q, r, s]`.
        blas.gemm(
            (false, false),
            (nmoq, nrs, nbas),
            (nbas, nrs, nrs),
            (&c_nu_t, &*worka),
            (one, zero),
            (nbas, [0, nbas * nrs, nqrs]),
            workb,
        );

        // Contract `\mu \to p`, `(pq|rs) = \sum_\mu C^*_{\mu p} (\mu q|rs)`, with the output as
        // `[p, (q, r, s)]`.
        blas.gemm(
            (false, false),
            (nmop, nqrs, nbas),
            (nbas, nqrs, nqrs),
            (&c_mu_t, &*workb),
            (one, zero),
            single,
            transformed,
        );

        // Return the transformed integrals to the host array.
        let values = download::<T>(&self.device.stream, transformed)
            .expect("failed to copy transformed integrals from the GPU");
        out.as_slice_mut()
            .expect("contiguous transformed integrals")
            .copy_from_slice(&values[..nmop * nqrs]);
    }

    /// Construct the Coulomb contraction on the GPU as one matrix-vector product.
    /// # Arguments:
    /// - `self`: Integrals on the GPU.
    /// - `m`: `AO matrix M.`
    /// # Returns
    /// - `Array2<T>`: `Coulomb contraction J.`
    /// # Panics
    /// - If a copy fails.
    fn build_j_coulomb(
        &self,
        m: &Array2<T>,
    ) -> Array2<T> {
        let n = self.nbas;
        let stream = &self.device.stream;

        // Copy `M` to the GPU in row-major order and take the cuBLAS handle.
        let m = upload(
            stream,
            m.as_standard_layout().as_slice().expect("standard layout"),
        )
        .expect("failed to copy an AO matrix to the GPU");
        let scratch = self.scratch.lock().expect("GPU ERI buffers poisoned");

        let mut j = stream
            .alloc_zeros::<T::Device>(n * n)
            .expect("failed to allocate a GPU Coulomb contraction");

        // `J_{st} = \sum_{\mu\nu} (st|\mu\nu) M_{\mu\nu}`, the row-major `n^2 x n^2` integrals
        // applied to `M` read as a vector. cuBLAS reads them column-major as their transpose, so
        // the adjoint restores them; the real integrals are unchanged by its conjugation.
        scratch.blas.gemv(
            true,
            (n * n, n * n),
            (T::one(), T::zero()),
            &self.eri,
            &m,
            &mut j,
        );

        // Return `J` to the host.
        let j = download::<T>(stream, &j).expect("failed to copy a Coulomb contraction");

        Array2::from_shape_vec((n, n), j).expect("Coulomb contraction shape")
    }

    /// Construct the exchange contraction on the GPU as one batch of products.
    /// # Arguments:
    /// - `self`: Integrals on the GPU.
    /// - `m`: `AO matrix M.`
    /// # Returns
    /// - `Array2<T>`: `Exchange contraction K.`
    /// # Panics
    /// - If a copy fails.
    fn build_k_exchange(
        &self,
        m: &Array2<T>,
    ) -> Array2<T> {
        let n = self.nbas;
        let stream = &self.device.stream;

        // Copy `M` to the GPU in row-major order and take the cuBLAS handle.
        let m = upload(
            stream,
            m.as_standard_layout().as_slice().expect("standard layout"),
        )
        .expect("failed to copy an AO matrix to the GPU");
        let scratch = self.scratch.lock().expect("GPU ERI buffers poisoned");

        let mut k = stream
            .alloc_zeros::<T::Device>(n * n)
            .expect("failed to allocate a GPU exchange contraction");

        // `K_{st} = \sum_{\mu\nu} (s\mu|\nu t) M_{\mu\nu}`: for each `s`, `M` read as a `1 x n^2`
        // row times the integrals `(s\cdot|\cdot t)` read as an `n^2 x n` matrix.
        scratch.blas.gemm(
            (false, false),
            (1, n, n * n),
            (n * n, n, n),
            (&m, &self.eri),
            (T::one(), T::zero()),
            (n, [0, n * n * n, n]),
            &mut k,
        );

        // Return `K` to the host.
        let k = download::<T>(stream, &k).expect("failed to copy an exchange contraction");

        Array2::from_shape_vec((n, n), k).expect("exchange contraction shape")
    }
}
