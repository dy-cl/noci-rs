// maths/gpu/eri.rs
//! GPU AO integrals, Coulomb and exchange contractions and four-index transformations.
//! The Wick builder supplies the bra and ket coefficients in the order used by cuBLAS.
//! All three operations write into device arrays.

// External crate imports.
use cudarc::driver::sys::CUresult;
use cudarc::driver::{CudaSlice, DevicePtrMut, DriverError};
use ndarray::Array4;

// Crate-root imports.
use crate::NOCIScalar;
use crate::gpu::{Blas, Device};

/// AO two-electron integrals on a GPU.
pub(crate) struct DeviceERIs<T: NOCIScalar> {
    /// GPU holding the integrals.
    pub(crate) device: Device,
    /// Integrals `(\mu\nu|\lambda\sigma)` in the chemistry scalar, row-major
    /// `[\mu, \nu, \lambda, \sigma]` as on the host.
    eri: CudaSlice<T::Device>,
    /// Number of basis functions.
    nbas: usize,
    /// Largest orbital dimension supported by the temporary buffers.
    nmo: usize,
    /// Workspace shared by successive transformations on the same stream.
    scratch: DeviceERIAO2MOScratch<T>,
}

/// cuBLAS handle and reusable buffers for AO-to-MO ERI transformations on a GPU, the counterpart
/// of `ERIAO2MOScratch`, sized for transformations to `nmo` orbitals on every index.
struct DeviceERIAO2MOScratch<T: NOCIScalar> {
    /// cuBLAS handle bound to the stream of the integrals.
    blas: Blas,
    /// Quarter-transformed block for one `\mu` in `[\nu, \lambda, s]` order.
    quarter: CudaSlice<T::Device>,
    /// Half-transformed integrals in `[\mu, \nu, r, s]` order.
    worka: CudaSlice<T::Device>,
    /// Three-quarter-transformed integrals in `[\mu, q, r, s]` order.
    workb: CudaSlice<T::Device>,
}

impl<T: NOCIScalar> DeviceERIs<T> {
    /// Copy the AO integrals to the GPU in the chemistry scalar and reserve the transformation
    /// buffers, so a GPU without room for them is found before any intermediate is built.
    /// # Arguments:
    /// - `eri`: AO basis ERIs in `[\mu, \nu, \lambda, \sigma]` order.
    /// - `nmo`: Number of MOs on each index of the transformations.
    /// # Returns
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

        let values = eri.as_slice().expect("contiguous AO integrals");

        // SAFETY: every block is written below before any product reads it.
        let mut device_eri = unsafe { stream.alloc::<T::Device>(nbas * block) }?;

        // Stage one `[\nu, \lambda, \sigma]` block at a time to bound host memory
        // when converting the real integrals to the device scalar.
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
            }
        };

        Ok(Self {
            device,
            eri: device_eri,
            nbas,
            nmo,
            scratch,
        })
    }

    /// Transform the AO integrals into the Hermitian MO matrix elements
    /// `(pq|rs) = \sum_{\mu\nu\lambda\sigma} C^*_{\mu p} C_{\nu q} C^*_{\lambda r} C_{\sigma s} (\mu\nu|\lambda\sigma)`.
    /// The caller supplies conjugated bra coefficients. Both ket matrices use a plain
    /// transpose so the same factors can be used for the direct and exchange terms.
    /// # Arguments:
    /// - `self`: Integrals on the GPU.
    /// - `coefficients`: `C_p^\dagger,C_q^T,C_r^\dagger,C_s^T` in row-major order.
    /// - `transformed`: Device destination, either scratch or a final slab slice.
    /// # Returns
    /// - `()`: Writes `(pq|rs)` in the same order as `eri_ao2mo_hermitian_into`.
    /// # Errors
    /// - A coefficient matrix or the destination has the wrong dimensions.
    pub(crate) fn eri_ao2mo_hermitian_into_device(
        &mut self,
        coefficients: [&CudaSlice<T::Device>; 4],
        transformed: &mut impl DevicePtrMut<T::Device>,
    ) -> Result<(), DriverError> {
        let [c_mu_t, c_nu_t, c_lam_t, c_sig_t] = coefficients;
        let nbas = self.nbas;
        let [nmop, nmoq, nmor, nmos] = [self.nmo; 4];
        let nrs = nmor * nmos;
        let nqrs = nmoq * nrs;

        // Check the flattened buffers before issuing any products with explicit strides.
        if transformed.len() != nmop * nqrs
            || coefficients.iter().any(|c| c.len() != nbas * self.nmo)
        {
            return Err(DriverError(CUresult::CUDA_ERROR_INVALID_VALUE));
        }

        let single = (1, [0, 0, 0]);
        let (zero, one) = (T::zero(), T::one());
        let DeviceERIAO2MOScratch {
            blas,
            quarter,
            worka,
            workb,
        } = &mut self.scratch;

        // Complete the first half-transformation one `\mu` at a time. Each block
        // of `(\mu\nu|rs)` is contiguous in `[\nu, r, s]` order.
        let block = nbas * nbas * nbas;
        for mu in 0..nbas {
            // `(\mu\nu\lambda|s) = \sum_\sigma (\mu\nu|\lambda\sigma) C_{\sigma s}`, every
            // `(\nu\lambda)` row in one product. A plain transpose lets both ket indices
            // use the same coefficients without conjugating them or storing a second copy.
            let eri = self.eri.slice(mu * block..(mu + 1) * block);
            blas.gemm(
                (false, true),
                ((nbas * nbas, nmos, nbas), (nbas, nbas, nmos)),
                (&eri, c_sig_t),
                (one, zero),
                single,
                quarter,
            );

            // `(\mu\nu|rs) = \sum_\lambda C^*_{\lambda r} (\mu\nu\lambda|s)`, one product per
            // `\nu`.
            let mut dst = worka.slice_mut(mu * nbas * nrs..(mu + 1) * nbas * nrs);
            blas.gemm(
                (false, false),
                ((nmor, nmos, nbas), (nbas, nmos, nmos)),
                (c_lam_t, &*quarter),
                (one, zero),
                (nbas, [0, nbas * nmos, nrs]),
                &mut dst,
            );
        }

        // Contract `\nu \to q` for each `\mu`, `(\mu q|rs) = \sum_\nu C_{\nu q} (\mu\nu|rs)`,
        // stored as `[\mu, q, r, s]`.
        blas.gemm(
            (false, false),
            ((nmoq, nrs, nbas), (nbas, nrs, nrs)),
            (c_nu_t, &*worka),
            (one, zero),
            (nbas, [0, nbas * nrs, nqrs]),
            workb,
        );

        // Contract `\mu \to p`, `(pq|rs) = \sum_\mu C^*_{\mu p} (\mu q|rs)`, with the output as
        // `[p, (q, r, s)]`.
        blas.gemm(
            (false, false),
            ((nmop, nqrs, nbas), (nbas, nqrs, nqrs)),
            (c_mu_t, &*workb),
            (one, zero),
            single,
            transformed,
        );

        Ok(())
    }

    /// Form the Coulomb matrix `J_{st} = \sum_{\mu\nu} (st|\mu\nu) M_{\mu\nu}`.
    /// # Arguments:
    /// - `self`: Integrals on the GPU.
    /// - `m`: AO matrix `M` in row-major `[\mu, \nu]` order.
    /// # Returns
    /// - `CudaSlice`: The Coulomb contraction in AO order.
    /// # Errors
    /// - If the contraction cannot be allocated.
    pub(crate) fn build_j_coulomb_device(
        &self,
        m: &CudaSlice<T::Device>,
    ) -> Result<CudaSlice<T::Device>, DriverError> {
        let n = self.nbas;
        let mut j = self.device.stream.alloc_zeros::<T::Device>(n * n)?;

        // Flatten each AO pair into one index. cuBLAS reads the row-major integrals
        // as their transpose. The adjoint restores the order because the ERIs are real.
        self.scratch.blas.gemv(
            true,
            (n * n, n * n),
            (T::one(), T::zero()),
            &self.eri,
            m,
            &mut j,
        );

        Ok(j)
    }

    /// Form the exchange matrix `K_{st} = \sum_{\mu\nu} (s\mu|\nu t) M_{\mu\nu}`.
    /// # Arguments:
    /// - `self`: Integrals on the GPU.
    /// - `m`: AO matrix `M` in row-major `[\mu, \nu]` order.
    /// # Returns
    /// - `CudaSlice`: The exchange contraction in AO order.
    /// # Errors
    /// - If the contraction cannot be allocated.
    pub(crate) fn build_k_exchange_device(
        &self,
        m: &CudaSlice<T::Device>,
    ) -> Result<CudaSlice<T::Device>, DriverError> {
        let n = self.nbas;
        let mut k = self.device.stream.alloc_zeros::<T::Device>(n * n)?;

        // Each batch fixes `s` and views the remaining indices as `[(\mu, \nu), t]`.
        // A zero stride on `M` reuses the same row vector across every batch.
        self.scratch.blas.gemm(
            (false, false),
            ((1, n, n * n), (n * n, n, n)),
            (m, &self.eri),
            (T::one(), T::zero()),
            (n, [0, n * n * n, n]),
            &mut k,
        );

        Ok(k)
    }
}
