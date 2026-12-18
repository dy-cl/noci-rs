// noci/selected/types/device.rs
//! GPU counterparts of `PT2Projection` and `Preconditioner` in `types.rs`, in the Krylov scalar
//! `R`.

// External crate imports.
use cudarc::driver::CudaSlice;
use ndarray::Array1;

// Crate-root imports.
use crate::NOCIScalar;
use crate::maths::gmres::{DeviceKrylov, KrylovSpace};

// Parent/sibling imports.
use super::{PT2Projection, Preconditioner};

/// Projection contractions on a GPU, the counterpart of `PT2Projection`.
pub(in crate::noci::selected) struct DevicePT2Projection<R: NOCIScalar> {
    /// Zeroth-order NOCI generalised-Fock energy.
    pub(in crate::noci::selected) e0: f64,
    /// Candidate-reference overlap `S_{a0}`.
    pub(in crate::noci::selected) s_a0: CudaSlice<R::Device>,
    /// Reference-candidate overlap `S_{0a}`.
    pub(in crate::noci::selected) s_0a: CudaSlice<R::Device>,
    /// Candidate-reference Fock contraction `F_{a0}`.
    pub(in crate::noci::selected) f_a0: CudaSlice<R::Device>,
    /// Reference-candidate Fock contraction `F_{0a}`.
    pub(in crate::noci::selected) f_0a: CudaSlice<R::Device>,
}

/// Rank-2 Woodbury preconditioner on a GPU, the counterpart of `Preconditioner`.
pub(in crate::noci::selected) struct DevicePreconditioner<R: NOCIScalar> {
    /// Inverse diagonal of the unprojected candidate-candidate matrix.
    dinv: CudaSlice<R::Device>,
    /// First diagonal-scaled left update vector `D^{-1} u_0`.
    z0: CudaSlice<R::Device>,
    /// Second diagonal-scaled left update vector `D^{-1} u_1`.
    z1: CudaSlice<R::Device>,
    /// First right update vector.
    v0: CudaSlice<R::Device>,
    /// Second right update vector.
    v1: CudaSlice<R::Device>,
    /// `(0,0)` element of the inverse Woodbury core.
    w00: R,
    /// `(0,1)` element of the inverse Woodbury core.
    w01: R,
    /// `(1,0)` element of the inverse Woodbury core.
    w10: R,
    /// `(1,1)` element of the inverse Woodbury core.
    w11: R,
    /// Whether the rank-2 Woodbury correction is numerically safe to apply.
    active: bool,
}

impl<R: NOCIScalar> DevicePT2Projection<R> {
    /// Upload the projection contractions.
    /// # Arguments:
    /// - `space`: GPU vector space.
    /// - `p`: Projection contractions in the Krylov scalar.
    /// # Returns:
    /// - `DevicePT2Projection<R>`: The contractions on the GPU.
    /// # Panics
    /// - If a contraction is not contiguous or the copy to the GPU fails.
    pub(in crate::noci::selected) fn new(
        space: &DeviceKrylov<R>,
        p: &PT2Projection<R>,
    ) -> Self {
        Self {
            e0: p.e0,
            s_a0: space.upload(p.s_a0.as_slice().expect("contiguous projection")),
            s_0a: space.upload(p.s_0a.as_slice().expect("contiguous projection")),
            f_a0: space.upload(p.f_a0.as_slice().expect("contiguous projection")),
            f_0a: space.upload(p.f_0a.as_slice().expect("contiguous projection")),
        }
    }
}

impl<R: NOCIScalar> DevicePreconditioner<R> {
    /// Upload a host preconditioner.
    /// # Arguments:
    /// - `space`: GPU vector space.
    /// - `p`: Preconditioner in the Krylov scalar.
    /// # Returns:
    /// - `DevicePreconditioner<R>`: The preconditioner on the GPU.
    /// # Panics
    /// - If a vector is not contiguous or the copy to the GPU fails.
    pub(in crate::noci::selected) fn new(
        space: &DeviceKrylov<R>,
        p: &Preconditioner<R>,
    ) -> Self {
        // Copy each vector to the GPU; the core elements stay on the host.
        let upload = |v: &Array1<R>| space.upload(v.as_slice().expect("contiguous preconditioner"));

        Self {
            dinv: upload(&p.dinv),
            z0: upload(&p.z0),
            z1: upload(&p.z1),
            v0: upload(&p.v0),
            v1: upload(&p.v1),
            w00: p.w00,
            w01: p.w01,
            w10: p.w10,
            w11: p.w11,
            active: p.active,
        }
    }

    /// Apply the rank-2 Woodbury preconditioner to a vector, the counterpart of
    /// `Preconditioner::apply`.
    /// # Arguments:
    /// - `self`: Preconditioner on the GPU.
    /// - `space`: GPU vector space.
    /// - `v`: Vector to precondition.
    /// # Returns:
    /// - `CudaSlice<R::Device>`: Approximate action of `(M^\Omega)^{-1} v`.
    pub(in crate::noci::selected) fn apply(
        &self,
        space: &DeviceKrylov<R>,
        v: &CudaSlice<R::Device>,
    ) -> CudaSlice<R::Device> {
        // Diagonal part `y = D^{-1} v`, all of it when the correction is unsafe.
        let mut y = space.multiply(&self.dinv, v);

        if !self.active {
            return y;
        }

        // `(D + U V^T)^{-1}v = D^{-1}v - D^{-1}U C^{-1}V^T D^{-1}v`.
        // `t = V^T y` with `y = D^{-1} v`.
        let t0 = space.dot(&self.v0, &y);
        let t1 = space.dot(&self.v1, &y);

        // `c = C^{-1} t` with the inverse Woodbury core `W = C^{-1}`.
        let c0 = self.w00 * t0 + self.w01 * t1;
        let c1 = self.w10 * t0 + self.w11 * t1;

        // `y \leftarrow y - Z c` with `Z = D^{-1} U`.
        space.scaled_add(-c0, &self.z0, &mut y);
        space.scaled_add(-c1, &self.z1, &mut y);

        y
    }
}
