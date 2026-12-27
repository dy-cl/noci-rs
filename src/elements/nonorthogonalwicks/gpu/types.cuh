// elements/nonorthogonalwicks/gpu/types.cuh

#pragma once

#include "gpu/scalar.cuh"

/// @brief Same-spin intermediates of one combination, laid out as `DeviceWicksSpin`.
struct DeviceWicksSpin {
    /// Number `m` of zero-overlap orbital pairs.
    unsigned long long m;
    /// Number of molecular orbitals.
    unsigned long long nmo;
    /// Number of occupied orbitals.
    unsigned long long nocc;
    /// Reduced reference overlap with its orbital-pairing phase, `{}^{xw}\tilde S`.
    T pref;
    /// `X^{(m_i)}`, row-major `nmo x nmo`.
    unsigned long long x[2];
    /// `Y^{(m_i)}`, row-major `nmo x nmo`.
    unsigned long long y[2];
    /// Generalised-Fock columns `\mathcal F^{(m_i,m_j)}`, stored transposed.
    unsigned long long ff[2][2];
    /// One-electron columns `\mathcal F^{h(m_i,m_j)}`, stored transposed.
    unsigned long long fh[2][2];
    /// Same-spin one-column `\mathcal V^{(m_i,m_j,m_k)}`, stored transposed.
    unsigned long long v[2][2][2];
    /// Same-spin two-column `\mathcal J` slots, `nmo^4` entries each.
    unsigned long long j[10];
    /// Combined one-column `\mathcal H`, stored transposed, only when both spins have `m = 0`.
    unsigned long long hcol0;
    /// Generalised-Fock reference elements `F_0^{(m_1)}`.
    T f0f[2];
    /// One-electron reference elements `F_0^{h,(m_1)}`.
    T f0h[2];
    /// Same-spin two-electron reference elements `V_0^{(m_1+m_2)}`.
    T v0[3];
};

/// @brief Mixed-spin intermediates of one combination, laid out as `DeviceWicksMixed`.
struct DeviceWicksMixed {
    /// Orbital dimension of the mixed-spin intermediates.
    unsigned long long nab;
    /// Alpha one-column `\mathcal V^{\alpha(m_{\alpha 0},m_{\beta 0},m_{\alpha z})}`, transposed.
    unsigned long long vab[2][2][2];
    /// Beta one-column `\mathcal V^{\beta(m_{\beta 0},m_{\alpha 0},m_{\beta y})}`, transposed.
    unsigned long long vba[2][2][2];
    /// Two-column `\mathcal{II}^{(m_{\alpha 0},m_{\alpha z},m_{\beta 0},m_{\beta y})}`.
    unsigned long long ii[2][2][2][2];
    /// Reference elements `V_{\alpha\beta,0}^{(m_{\alpha 0},m_{\beta 0})}`.
    T vab0[2][2];
    /// Reference elements `V_{\beta\alpha,0}^{(m_{\beta 0},m_{\alpha 0})}`.
    T vba0[2][2];
};

/// @brief Intermediates of one near-zero branch combination, laid out as `DeviceWicksCombination`.
struct DeviceWicksCombination {
    /// Alpha and beta same-spin intermediates.
    DeviceWicksSpin spin[2];
    /// Mixed-spin intermediates.
    DeviceWicksMixed mixed;
};

/// @brief Location of one ordered reference pair's combinations, laid out as `DeviceWicksPair`.
struct DeviceWicksPair {
    /// Position of combination `(0, 0)`; `(i_\alpha, i_\beta)` is at
    /// `start + i_\alpha n_\beta + i_\beta`.
    unsigned long long start;
    /// Number of alpha branches.
    unsigned long long na;
    /// Number of beta branches.
    unsigned long long nb;
};

/// @brief Extended contractions of one combination and spin in the external RDM basis, laid out
/// as `DeviceRdmFundamental` in `gpu/view.rs`: the counterpart of `RdmFundamental`, each matrix
/// `extend_rdm_d` of the `m_i` endpoint.
struct DeviceRdmFundamental {
    /// Extended `X^{(m_i)}`, row-major `n x n`.
    unsigned long long x[2];
    /// Extended `Y^{(m_i)}`, row-major `n x n`.
    unsigned long long y[2];
    /// Dimension `n_{\text{mo}} + n_{\text{RDM}}`.
    unsigned long long n;
};
