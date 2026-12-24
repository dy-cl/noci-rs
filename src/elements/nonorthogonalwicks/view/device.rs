// elements/nonorthogonalwicks/view/device.rs
//! `DeviceWicks`, the GPU counterpart of `WicksView` in `view.rs` and the device copy that
//! `WicksShared` keeps: the intermediates of every ordered reference pair, for the GPU Wick kernels
//! in `eval/device.cuh`. Each pair holds one combination of intermediates per near-zero branch
//! combination `(i_\alpha, i_\beta)`, each with its own number `m_\sigma` of zero-overlap orbital
//! pairs, exactly as `WicksView::combination` returns them. Every stored matrix and tensor of a
//! combination is copied into one device slab, except the reduced density contractions, which no
//! overlap, Fock or Hamiltonian element reads. `update_wicks_fock` rewrites the generalised-Fock
//! intermediates in place, as its host counterpart of the same name does. The intermediates keep
//! the chemistry scalar `T` of the view, and the scalar fields of the records its GPU layout `S`,
//! so the records match the CUDA structs of `eval/device.cuh` compiled for that scalar.

// Standard library imports.
use std::sync::Arc;

// External crate imports.
use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, DriverError};
use ndarray::Array2;

// Crate-root imports.
use crate::NOCIScalar;
use crate::determinant::ParentDeterminant;
use crate::gpu::Device;

// Parent/sibling imports.
use super::super::build::SAMESPINJBRANCHES;
use super::super::eval::extend_rdm_d;
use super::WicksView;

/// Same-spin intermediates of one combination: offsets into the device slab, stored blocks only,
/// and scalars in their GPU layout `S`, matching the CUDA struct of the same name.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceWicksSpin<S> {
    /// Number `m` of zero-overlap orbital pairs.
    m: u64,
    /// Number of molecular orbitals.
    nmo: u64,
    /// Number of occupied orbitals.
    nocc: u64,
    /// Reduced reference overlap with its orbital-pairing phase, `{}^{xw}\tilde S`.
    pref: S,
    /// `X^{(m_i)}`, row-major `nmo x nmo`.
    x: [u64; 2],
    /// `Y^{(m_i)}`, row-major `nmo x nmo`.
    y: [u64; 2],
    /// Generalised-Fock columns `\mathcal F^{(m_i,m_j)}`, stored transposed.
    ff: [[u64; 2]; 2],
    /// One-electron columns `\mathcal F^{h(m_i,m_j)}`, stored transposed.
    fh: [[u64; 2]; 2],
    /// Same-spin one-column `\mathcal V^{(m_i,m_j,m_k)}`, stored transposed.
    v: [[[u64; 2]; 2]; 2],
    /// Same-spin two-column `\mathcal J` slots, `nmo^4` entries each.
    j: [u64; 10],
    /// Combined one-column `\mathcal H`, stored transposed, only when both spins have `m = 0`.
    hcol0: u64,
    /// Generalised-Fock reference elements `F_0^{(m_1)}`.
    f0f: [S; 2],
    /// One-electron reference elements `F_0^{h,(m_1)}`.
    f0h: [S; 2],
    /// Same-spin two-electron reference elements `V_0^{(m_1+m_2)}`.
    v0: [S; 3],
}

/// Mixed-spin intermediates of one combination, as offsets into the device slab and scalars in
/// their GPU layout `S`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceWicksMixed<S> {
    /// Orbital dimension of the mixed-spin intermediates.
    nab: u64,
    /// Alpha one-column `\mathcal V^{\alpha(m_{\alpha 0},m_{\beta 0},m_{\alpha z})}`, transposed.
    vab: [[[u64; 2]; 2]; 2],
    /// Beta one-column `\mathcal V^{\beta(m_{\beta 0},m_{\alpha 0},m_{\beta y})}`, transposed.
    vba: [[[u64; 2]; 2]; 2],
    /// Two-column `\mathcal{II}^{(m_{\alpha 0},m_{\alpha z},m_{\beta 0},m_{\beta y})}`, `nab^4`
    /// entries each, stored blocks only.
    ii: [[[[u64; 2]; 2]; 2]; 2],
    /// Reference elements `V_{\alpha\beta,0}^{(m_{\alpha 0},m_{\beta 0})}`.
    vab0: [[S; 2]; 2],
    /// Reference elements `V_{\beta\alpha,0}^{(m_{\beta 0},m_{\alpha 0})}`.
    vba0: [[S; 2]; 2],
}

/// Intermediates of one near-zero branch combination of a reference pair. `S` is
/// `T::Device`, the GPU representation of the chemistry scalar `T`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceWicksCombination<S> {
    /// Alpha and beta same-spin intermediates.
    spin: [DeviceWicksSpin<S>; 2],
    /// Mixed-spin intermediates.
    mixed: DeviceWicksMixed<S>,
}

/// Location of one ordered reference pair's combinations.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceWicksPair {
    /// Position of combination `(0, 0)`; combination `(i_\alpha, i_\beta)` is at
    /// `start + i_\alpha n_\beta + i_\beta`.
    start: u64,
    /// Number of alpha branches.
    na: u64,
    /// Number of beta branches.
    nb: u64,
}

/// Extended contractions of one combination and spin in the external RDM basis, as offsets into
/// the slab of `DeviceRdmFundamentals`, matching the CUDA struct of the same name.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceRdmFundamental {
    /// Extended `X^{(m_i)}`, row-major `n x n`.
    x: [u64; 2],
    /// Extended `Y^{(m_i)}`, row-major `n x n`.
    y: [u64; 2],
    /// Dimension `n_{\text{mo}} + n_{\text{RDM}}`.
    n: u64,
}

/// Wick intermediates of every ordered reference pair on a GPU.
pub(crate) struct DeviceWicks<T: NOCIScalar> {
    /// GPU and the stream every transfer is issued on.
    device: Device,
    /// Number of references.
    pub(crate) nref: usize,
    /// Host copy of every combination record, which `update_wicks_fock` rewrites.
    records: Vec<DeviceWicksCombination<T::Device>>,
    /// Location of each ordered reference pair's combinations.
    pub(crate) pairs: CudaSlice<DeviceWicksPair>,
    /// Intermediates of every combination.
    pub(crate) combinations: CudaSlice<DeviceWicksCombination<T::Device>>,
    /// Every copied block, located by the combinations.
    pub(crate) slab: CudaSlice<T::Device>,
}

/// The extended contractions of every combination on a GPU, the counterpart of the
/// `RdmFundamental` that `xw_rdmk_same_prepared_batched` forms for each determinant pair: the
/// contractions `extend_rdm_d` gives in the AO basis, formed here once per combination and spin.
/// Records stand in the order of the combinations of `DeviceWicks`, alpha then beta.
pub(crate) struct DeviceRdmFundamentals<T: NOCIScalar> {
    /// Record of each combination and spin.
    pub(crate) records: CudaSlice<DeviceRdmFundamental>,
    /// Every extended contraction, located by the records.
    pub(crate) slab: CudaSlice<T::Device>,
}

// Plain data with a C layout, so the driver may copy them byte for byte.
unsafe impl DeviceRepr for DeviceRdmFundamental {}
unsafe impl<S: DeviceRepr> DeviceRepr for DeviceWicksSpin<S> {}
unsafe impl<S: DeviceRepr> DeviceRepr for DeviceWicksMixed<S> {}
unsafe impl<S: DeviceRepr> DeviceRepr for DeviceWicksCombination<S> {}
unsafe impl DeviceRepr for DeviceWicksPair {}

impl<T: NOCIScalar> DeviceWicks<T> {
    /// Copy the intermediates of every ordered reference pair to this rank's GPU.
    /// # Arguments:
    /// - `view`: Wick intermediates with the current generalised Fock.
    /// # Returns:
    /// - `Result<DeviceWicks, DriverError>`: The intermediates on the GPU.
    /// # Errors
    /// - If the GPU cannot be opened or a copy to it fails.
    pub(crate) fn new(view: &WicksView<T>) -> Result<Self, DriverError> {
        let device = Device::new()?;
        let nref = view.nref;

        // Host staging of the slab, the pair locations and the combination records.
        let mut slab: Vec<T::Device> = Vec::new();
        let mut pairs = Vec::with_capacity(nref * nref);
        let mut combinations = Vec::new();

        // Append one block and return where it starts.
        let mut push = |values: &[T]| {
            let offset = slab.len() as u64;
            slab.extend(values.iter().map(|v| v.to_device()));

            offset
        };

        for x in 0..nref {
            for w in 0..nref {
                // Pair `(x, w)` holds its `n_\alpha n_\beta` combinations from here on.
                let idx = x * nref + w;
                let branches = &view.branches[idx];
                pairs.push(DeviceWicksPair {
                    start: combinations.len() as u64,
                    na: branches.na as u64,
                    nb: branches.nb as u64,
                });

                // Each same-spin tensor depends only on its own branch. Reuse the
                // offsets across combinations, as in `assign_same_spin` in `layout.rs`.
                let mut spins = [
                    vec![DeviceWicksSpin::default(); branches.na],
                    vec![DeviceWicksSpin::default(); branches.nb],
                ];
                for (s, records) in spins.iter_mut().enumerate() {
                    for (k, record) in records.iter_mut().enumerate() {
                        let spin = if s == 0 {
                            view.combination(idx, k, 0, false).aa
                        } else {
                            view.combination(idx, 0, k, false).bb
                        };

                        // Dimensions and the phased reduced overlap `{}^{xw}\tilde S`.
                        record.m = spin.m as u64;
                        record.nmo = spin.nmo as u64;
                        record.nocc = spin.nocc as u64;
                        record.pref = (spin.phase * T::from_real(spin.tilde_s_prod)).to_device();

                        // `X^{(m_i)}`, `Y^{(m_i)}`, `F_0^{(m_i)}`, `\mathcal F^{(m_i,m_j)}`
                        // and `\mathcal V^{(m_i,m_j,m_k)}` for every endpoint.
                        for mi in 0..2 {
                            record.x[mi] = push(spin.x_slice(mi));
                            record.y[mi] = push(spin.y_slice(mi));
                            record.f0f[mi] = spin.f0f[mi].to_device();
                            record.f0h[mi] = spin.f0h[mi].to_device();
                            for mj in 0..2 {
                                record.ff[mi][mj] = push(spin.ff_t_slice(mi, mj));
                                record.fh[mi][mj] = push(spin.fh_t_slice(mi, mj));
                                for mk in 0..2 {
                                    record.v[mi][mj][mk] = push(spin.v_t_slice(mi, mj, mk));
                                }
                            }
                        }

                        // Only the `\mathcal J` slots whose assignments sum to at most `m`.
                        for (slot, &(a, b, c, d)) in SAMESPINJBRANCHES.iter().enumerate() {
                            if a + b + c + d <= spin.m {
                                record.j[slot] = push(spin.j_slice(slot));
                            }
                        }

                        for (v0, value) in record.v0.iter_mut().zip(&spin.v0) {
                            *v0 = value.to_device();
                        }
                    }
                }

                // The mixed-spin tensors and the combined one-column terms depend on both spins.
                for (ia, &alpha) in spins[0].iter().enumerate() {
                    for (ib, &beta) in spins[1].iter().enumerate() {
                        let pair = view.combination(idx, ia, ib, false);
                        let (ma, mb) = (pair.aa.m, pair.bb.m);
                        let mut combination = DeviceWicksCombination {
                            spin: [alpha, beta],
                            mixed: DeviceWicksMixed::default(),
                        };
                        if ma == 0 && mb == 0 {
                            combination.spin[0].hcol0 = push(pair.aa.hcol0_t_slice());
                            combination.spin[1].hcol0 = push(pair.bb.hcol0_t_slice());
                        }

                        // Mixed-spin reference elements and one-column `\mathcal V` blocks.
                        let (ab, mixed) = (&pair.ab, &mut combination.mixed);
                        mixed.nab = ab.n() as u64;

                        for m0 in 0..2 {
                            for m1 in 0..2 {
                                mixed.vab0[m0][m1] = ab.vab0[m0][m1].to_device();
                                mixed.vba0[m0][m1] = ab.vba0[m0][m1].to_device();
                                for m2 in 0..2 {
                                    mixed.vab[m0][m1][m2] = push(ab.vab_t_slice(m0, m1, m2));
                                    mixed.vba[m0][m1][m2] = push(ab.vba_t_slice(m0, m1, m2));
                                }
                            }
                        }

                        // Only the `\mathcal{II}` blocks with `m_{\alpha 0} + m_{\alpha z} \le
                        // m_\alpha` and `m_{\beta 0} + m_{\beta y} \le m_\beta`.
                        for ma0 in 0..2 {
                            for maz in 0..2 {
                                for mb0 in 0..2 {
                                    for mby in 0..2 {
                                        if ma0 + maz <= ma && mb0 + mby <= mb {
                                            mixed.ii[ma0][maz][mb0][mby] =
                                                push(ab.iiab_slice(ma0, maz, mb0, mby));
                                        }
                                    }
                                }
                            }
                        }

                        combinations.push(combination);
                    }
                }
            }
        }

        // Copy the staged buffers to the GPU, keeping the records on the host for updates.
        let stream = &device.stream;

        Ok(Self {
            nref,
            pairs: stream.clone_htod(&pairs)?,
            combinations: stream.clone_htod(&combinations)?,
            slab: stream.clone_htod(&slab)?,
            records: combinations,
            device,
        })
    }

    /// Rewrite the generalised-Fock intermediates after the host's `update_wicks_fock`, the device
    /// counterpart of that function: the columns `\mathcal F^{(m_i,m_j)}` and the reference
    /// elements `F_0^{(m_1)}` of every combination, at the places `new` gave them.
    /// # Arguments:
    /// - `self`: Intermediates on the GPU.
    /// - `view`: Host intermediates with the new generalised Fock.
    /// # Returns:
    /// - `Result<(), DriverError>`: Rewrites the device copy in place.
    /// # Errors
    /// - If a copy to the GPU fails.
    pub(crate) fn update_wicks_fock(
        &mut self,
        view: &WicksView<T>,
    ) -> Result<(), DriverError> {
        let stream = &self.device.stream;
        let nref = self.nref;

        // The combinations in the order `new` laid them out.
        let mut k = 0;

        for idx in 0..nref * nref {
            let branches = &view.branches[idx];

            for ia in 0..branches.na {
                for ib in 0..branches.nb {
                    let pair = view.combination(idx, ia, ib, false);
                    let record = &mut self.records[k];

                    for (s, spin) in [&pair.aa, &pair.bb].into_iter().enumerate() {
                        for mi in 0..2 {
                            // `F_0^{(m_i)}` in the host record, `\mathcal F^{(m_i,m_j)}` over its
                            // block of the slab.
                            record.spin[s].f0f[mi] = spin.f0f[mi].to_device();
                            // Refresh a shared spin block only on its first occurrence.
                            if (s == 0 && ib != 0) || (s == 1 && ia != 0) {
                                continue;
                            }

                            for mj in 0..2 {
                                let block = spin.ff_t_slice(mi, mj);
                                let values =
                                    block.iter().map(|v| v.to_device()).collect::<Vec<_>>();
                                let at = record.spin[s].ff[mi][mj] as usize;
                                let mut target = self.slab.slice_mut(at..at + values.len());
                                stream.memcpy_htod(&values, &mut target)?;
                            }
                        }
                    }

                    k += 1;
                }
            }
        }

        // Copy the updated reference elements back with every record.
        stream.memcpy_htod(&self.records, &mut self.combinations)
    }
}

impl<T: NOCIScalar> DeviceRdmFundamentals<T> {
    /// Extend the contractions of every combination and spin into the AO basis of the reference
    /// orbitals and copy them to a GPU.
    /// # Arguments:
    /// - `stream`: Stream of the GPU.
    /// - `view`: Wick intermediates.
    /// - `parents`: Reference determinants, whose orbitals span the AO basis.
    /// # Returns:
    /// - `Result<DeviceRdmFundamentals<T>, DriverError>`: The contractions on the GPU.
    /// # Errors
    /// - If a copy to the GPU fails.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        view: &WicksView<T>,
        parents: &[ParentDeterminant<T>],
    ) -> Result<Self, DriverError> {
        let nref = view.nref;

        // Host staging of the slab and the records.
        let mut slab: Vec<T::Device> = Vec::new();
        let mut records = Vec::new();

        // Append one matrix and return where it starts.
        let mut push = |values: Array2<T>| {
            let offset = slab.len() as u64;
            slab.extend(values.iter().map(|v| v.to_device()));

            offset
        };

        for x in 0..nref {
            for w in 0..nref {
                let idx = x * nref + w;
                let branches = &view.branches[idx];

                for ia in 0..branches.na {
                    for ib in 0..branches.nb {
                        // Each spin's contractions with that spin's bra and ket coefficients.
                        let pair = view.combination(idx, ia, ib, false);
                        let coefficients = [
                            (&pair.aa, &parents[x].ca, &parents[w].ca),
                            (&pair.bb, &parents[x].cb, &parents[w].cb),
                        ];

                        for (spin, bra, ket) in coefficients {
                            // Record of dimension `n_{\text{mo}} + n_{\text{AO}}`.
                            let nao = bra.nrows();
                            let mut record = DeviceRdmFundamental {
                                n: (spin.nmo + nao) as u64,
                                ..Default::default()
                            };

                            // The `m_i = 1` endpoint is needed only when `m > 0`.
                            for mi in 0..1 + usize::from(spin.m > 0) {
                                record.x[mi] = push(extend_rdm_d(
                                    spin,
                                    &spin.x(mi),
                                    &spin.xrdm(mi, nao),
                                    bra,
                                    ket,
                                ));
                                record.y[mi] = push(extend_rdm_d(
                                    spin,
                                    &spin.y(mi),
                                    &spin.yrdm(mi, nao),
                                    bra,
                                    ket,
                                ));
                            }

                            records.push(record);
                        }
                    }
                }
            }
        }

        // Copy the staged buffers to the GPU.
        Ok(Self {
            records: stream.clone_htod(&records)?,
            slab: stream.clone_htod(&slab)?,
        })
    }
}
