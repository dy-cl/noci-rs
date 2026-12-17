# Selected NOCI and NOCI-PT2

Reference NOCI captures static correlation but misses most dynamic correlation. NOCI-PT2
{cite}`burton2020` recovers it by second-order perturbation theory in the excited space of the
references, and selected NOCI (SNOCI) uses the same perturbative amplitudes to decide which
excited determinants to add to the variational space.

## NOCI-PT2

Start from a NOCI state in a space $\mathcal V_N^{(k)}$ of nonorthogonal determinants,

$$
|\Psi^{(k)}\rangle = \sum_{x\in\mathcal V_N^{(k)}}|{}^x\Psi\rangle c_x^{(k)},
\qquad
\hat P^{(k)} = \sum_{w,x\in\mathcal V_N^{(k)}}|{}^w\Psi\rangle\,{}_{wx}S^{(k)}\langle{}^x\Psi|,
\qquad
\hat Q^{(k)}_\text{space} = \hat I - \hat P^{(k)},
$$

where $\hat P^{(k)}$ projects onto the current space through its inverse metric ${}_{wx}S^{(k)}$.
Every determinant may overlap the current space, so the first-order interacting space cannot be
partitioned off as in the orthogonal case. Instead the candidate excitations
$|{}^{xI}\Psi\rangle = \hat O_I|{}^x\Psi\rangle$ of the space $\mathcal A_N^{(k)}$, generated from
the orders in `excit`, are projected against it, giving states
$|{}^{xI}\Omega^{(k)}\rangle = \hat Q^{(k)}_\text{space}|{}^{xI}\Psi\rangle$ of the projected space
$\mathcal S_N^{(k)}$. Candidates with negligible projected norm are discarded. The first-order
wavefunction is

$$
|\Psi^{(k,1)}\rangle = \sum_{xI\in\mathcal S_N^{(k)}}a_{xI}^{(k)}|{}^{xI}\Omega^{(k)}\rangle,
$$

and with the state projectors $\hat M^{(k)} = |\Psi^{(k)}\rangle\langle\Psi^{(k)}|$ and
$\hat Q^{(k)}_\text{state} = \hat I - \hat M^{(k)}$ its amplitudes solve

$$
\sum_{wI\in\mathcal S_N^{(k)}}\big({}^{xJ,wI}F^{(k)} - E_0^{(k)}\,{}^{xJ,wI}S^{(k)}\big)a_{wI}^{(k)}
= -{}^{xJ}V^{(k)},
$$

$$
{}^{xJ,wI}F^{(k)} = \langle{}^{xJ}\Omega^{(k)}|\hat Q^{(k)}_\text{state}\hat H_0^{(k)}\hat Q^{(k)}_\text{state}|{}^{wI}\Omega^{(k)}\rangle,
\qquad
{}^{xJ,wI}S^{(k)} = \langle{}^{xJ}\Omega^{(k)}|\hat Q^{(k)}_\text{state}|{}^{wI}\Omega^{(k)}\rangle,
\qquad
{}^{xJ}V^{(k)} = \langle{}^{xJ}\Omega^{(k)}|\hat H - E^{(k)}|\Psi^{(k)}\rangle.
$$

The NOCI determinants have no common orbitals, so the zeroth-order Hamiltonian
$\hat H_0^{(k)} = \hat M^{(k)}\hat F\hat M^{(k)} + \hat Q^{(k)}_\text{state}\hat F\hat Q^{(k)}_\text{state}$
is built from a generalised Fock operator of the multireference density of $|\Psi^{(k)}\rangle$,

$$
F[{}^{(k)}P_\Psi]_{\mu\nu} = h_{\mu\nu}
+ \sum_{\sigma\tau}\big[(\mu\nu|\sigma\tau) - (\mu\sigma|\nu\tau)\big]{}^{(k)}P_\Psi^{\tau\sigma},
\qquad
{}^{(k)}P_\Psi^{\mu\nu} = \sum_{w,x\in\mathcal V_N^{(k)}}c_w^{(k)*}\,{}^{wx}\rho^{\mu\nu}c_x^{(k)},
$$

with co-densities ${}^{wx}\rho^{\mu\nu}$ from the generalised Slater–Condon rules, ${}^{wx}\tilde S\,{}^{wx}W^{\mu\nu}$
or ${}^{wx}\tilde S\,{}^{wx}P_i^{\mu\nu}$ ([Matrix elements](elements.md)). This makes
$|\Psi^{(k)}\rangle$ an eigenfunction of $\hat H_0^{(k)}$, and the second-order energy is

$$
E_\text{PT2}^{(k)} = \sum_{xI\in\mathcal S_N^{(k)}}a_{xI}^{(k)*}\,{}^{xI}V^{(k)}.
$$

The zeroth-order operator is not diagonal in a nonorthogonal candidate space, so the amplitude
equation is solved iteratively by restarted GMRES {cite}`saad1986`. The right preconditioner is fixed throughout each solve. The choices are

- `none` leaves the system unchanged.
- `diag` uses the inverse diagonal of the projected operator including the imaginary shift.
- `woodbury` adds a low-rank correction to the diagonal through the Woodbury identity
  {cite}`woodbury1950`, capturing the projection against $|\Psi^{(k)}\rangle$ that the diagonal
  misses.
- `wall-chebyshev` combines a Fock-scaled Woodbury inverse with a polynomial approximation
  to the inverse of the projected overlap.

When all $P$ MPI ranks use the GPU operator and there are $N\geq P$ candidates,
each rank stores at most $\lceil N/P\rceil$ rows of each Arnoldi vector. With one
rank per GPU and restart dimension $m$, the complex double precision basis
therefore needs at most $16(m+1)\lceil N/P\rceil$ bytes per GPU. Real vectors
use half that space. The operator, preconditioner and full working vectors need
additional memory. CPU and mixed CPU/GPU solves keep a full basis on each rank.

Both Gram–Schmidt passes sum the projection coefficients across ranks. MPI
gathers each direction before preconditioning and the combined correction
once per restart. These transfers use host memory and work without CUDA-aware MPI.

In a geometry scan, GMRES starts from the converged amplitudes of the previous geometry. The
candidates are matched by parent reference and occupation, which the orbital alignment after the
SCF ([SCF](scf.md)) keeps comparable, and candidates new to this geometry start from zero. The NOCI
state is fixed only up to a phase, which carries into both $\mathbf V^{(k)}$ and
$\mathbf a^{(k)}$, so the previous amplitudes are rescaled by the phase of
$\langle \mathbf V^{(k)}_{\text{prev}}, \mathbf V^{(k)}\rangle$. The solution is unchanged to
within the GMRES tolerance.

### Wall-Chebyshev preconditioning

Let $S$ be the candidate overlap, $s_d=\langle d|\Psi^{(k)}\rangle$ for the normalised
reference state and $Q=S-ss^\dagger$. For a candidate $d$ in its parent frame, define

$$
D_d=F_{dd}-E_0 S_{dd}+i\epsilon S_{dd},\qquad
v_d=\sum_{\sigma}\sum_{i\in\mathrm{occ}_\sigma(d)}
    \sum_{a\in\mathrm{virt}_\sigma(d)} |f^\sigma_{ai}|^2 .
$$

Acting on $d$ with the one-body Fock operator gives the diagonal term and all singles
from $d$. These determinants are mutually orthogonal within the parent frame. Consequently
$v_d$ is the Fock variance, including substitutions outside the candidate space. Replace
$D_d$ by a number of the same phase with magnitude $\sqrt{|D_d|^2+v_d}$, using positive
real phase at zero. Combining this diagonal with the original rank-two projection
correction gives the Fock-scaled Woodbury inverse $B_F$.

If there are $L$ parent frames, each frame contributes a projector onto an orthonormal
subset of determinants. The sum of those projectors is bounded by $L I$ and has the same
nonzero eigenvalues as $S$. Projection can only reduce the norm, so $0\le Q\le L I$.
The right preconditioner is $B=p_{m-1}(Q)B_F$, where

$$
1-q p_{m-1}(q)=g_m(q)=\frac{W_m(1-2q/L)}{2m+1}.
$$

Here $W_m$ is the Chebyshev polynomial of the fourth kind. The wall-Chebyshev
projector used in projector CI and quantum Monte Carlo {cite}`zhang2016pci,zhao2024wall`
is the **residual polynomial** $g_m$ of the auxiliary problem $Qy=b$. For
$b=B_F x$, the update $y=p_{m-1}(Q)b$ leaves residual $g_m(Q)b$. At $q=0$ the
inverse polynomial has the finite value $p_{m-1}(0)=2m(m+1)/(3L)$.

Starting with $y_0=z_0=0$, the fourth-kind recurrence {cite}`lottes2023` gives

$$
z_j=\frac{2j-3}{2j+1}z_{j-1}
    +\frac{8j-4}{(2j+1)L}(b-Qy_{j-1}),\qquad
y_j=y_{j-1}+z_j,\qquad j=1,\ldots,m.
$$

The first update only scales $b$, leaving $m-1$ projected overlap products. CPU and GPU
use the same recurrence. The spectral bound applies to $Q$ alone. The shifted amplitude
equation, true residual test and energy expression are unchanged. Whether fewer GMRES
steps offset the extra products depends on the system.

### One-body products

Products of ${}^{xJ,wI}M^{(k)}$ with the amplitudes can use a packed copy (`full_m`).
For on-demand products the one-body operator factorises over spins as
$F = F^\alpha \otimes S^\beta + S^\alpha \otimes F^\beta$. Consider one spin of a
pair of references, with bra $x$, ket $w$ and orbital overlaps
${}^{xw}S_{pq}=\langle{}^x\psi_p|{}^w\psi_q\rangle$. Tildes denote paired occupied
orbitals from the singular value decomposition. Bars denote the biorthogonal orbitals
satisfying $\langle{}^x\bar\psi_p|{}^w\bar\psi_q\rangle=\delta_{pq}$ for both
occupied and virtual indices.

For nonsingular occupied overlap, keep the bra occupied orbitals fixed and set

$$
G = ({}^{xw}S_{oo})^{-1}, \qquad
|{}^w\bar\psi_k\rangle = \sum_j |{}^w\psi_j\rangle G_{jk}, \qquad
\alpha_{ib} = {}^{xw}S_{ib}, \qquad
\beta_{ai} = \sum_j {}^{xw}S_{aj}G_{ji}.
$$

Remove the occupied components from each set of virtual orbitals,

$$
|{}^w q_b\rangle = |{}^w\psi_b\rangle - \sum_i |{}^w\bar\psi_i\rangle\alpha_{ib},
\qquad
\langle{}^x\bar\psi_a| = \langle{}^x\psi_a| - \sum_i\beta_{ai}\langle{}^x\psi_i|,
$$

and use the overlap of the remainders to transform the ket virtuals,

$$
Q_{ab} = \langle{}^x\bar\psi_a|{}^w q_b\rangle
       = {}^{xw}S_{ab} - \sum_i\beta_{ai}\alpha_{ib}, \qquad
|{}^w\bar\psi_c\rangle = \sum_b |{}^w q_b\rangle (Q^{-1})_{bc}.
$$

For singles and doubles, transforming the occupied indices with $G$ gives
$(C')_k^a=\sum_i G_{ik} C_i^a$ and
$(C')_{kl}^{ab}=\sum_{ij}G_{ik}G_{jl}C_{ij}^{ab}$. The occupied contributions
$\alpha$ lower the excitation rank, and $Q$ transforms the remaining virtual indices
to give $\bar C$. The usual orthogonal one-body rules applied to $\bar C$ with the
transformed integrals $\bar f$ give $\bar\sigma$. Transforming the bra with $\beta$
and restoring the reference overlap ${}^{xw}S=\det({}^{xw}S_{oo})$ gives, for example,

$$
{}^{xw}\sigma_i^a = {}^{xw}S\left(\bar\sigma_i^a+\beta_{ai}\bar\sigma_0\right).
$$

The overlap product follows by replacing $\bar\sigma$ with $\bar C$. The QMC
overlap products share this construction. For $m$ near-zero occupied overlaps, a
rank-$m$ deformation of the ket occupied orbitals gives a complete product of degree
at most $m$ in $\epsilon$. Interpolation of the products at $m+1$ nonsingular points
recovers the value at $\epsilon=0$.

### Selected determinants as local references

After a promotion, a single or double excitation of a selected determinant can be a
higher excitation of the original reference. For cross-frame blocks that exceed the
original singles and doubles space, SNOCI groups each surviving candidate with the first
selected determinant that generated it. Its occupation defines the local reference in
the same orbital frame. The candidate vector keeps its original indices, with the
fermionic signs accounted for in the local spin strings. Neither the candidate pool nor
the selection rule changes.

Both CPU and GPU products use the same groups. MPI distributes ordered pairs of
groups across ranks. Each pair contributes at the original target indices before
the usual reduction. Same-frame products and blocks already covered by the original
contractions keep their existing treatment.

Each rank keeps the pairs it can store and transform. Ranks share which pairs were
successfully biorthogonalised. For each target group, this leaves a list of source
groups to evaluate in the original orbital frames. Targets with the same list share
a spin-factorised product restricted to those sources. Each ordered pair therefore
contributes once, even when only part of a target row fits.

The contraction avoids storing dense same-spin factors for covered blocks. The number
of ordered group pairs can grow quadratically with the number of selected determinants.
Before building these pairs, each rank estimates its local storage for the orbital
transformations, reference products, spin strings and work arrays. Each spin needs one
set of transformations for a nonsingular overlap and one more for each near-zero
occupied overlap. When the upper bound exceeds available memory, each rank counts
the near-zero singular values in batches of target references. It stops at the first
pair that exceeds either memory budget.

The host operator remains resident during GPU solves, so GPU ranks check both RAM and
device memory. Ranks share the available RAM on their node and the free memory of
each GPU they use. On Linux the RAM estimate also accounts for finite cgroup v2 and
process address-space limits. The check sets aside space for the GMRES basis, working
vectors and a 10% margin. It uses the same row distribution as the solver for a
distributed GPU basis. These estimates cannot guarantee that allocations will succeed
if other processes consume memory during setup.

The log counts ordered bra–ket pairs between distinct, nonempty orbital frames.
A block in the original singles and doubles space counts once. When a block requires
local references, each ordered pair of local references counts once. Same-frame
products are excluded. The numerator counts the pairs actually biorthogonalised
across all ranks.

The remaining spin products are distributed among ranks with room for their work
arrays. If necessary, SNOCI releases pairs from the end of the local lists to make
room. Ranks able to store the requested tables share the work. Otherwise, Wick rows
are regenerated in batches. If even the original first contraction buffers exceed
the budget, the operator falls back to direct matrix elements. The printed
`factor_tables` estimate covers the raw tables for the uncovered products, even
when rows are regenerated. These choices preserve the candidate space, selection
rule and GMRES parameters.

### Deflated restarting

NOCI-PT2 uses GMRES-DR {cite}`morgan2002` when a full cycle of $m$ steps has not converged.
The first cycle is ordinary right-preconditioned GMRES. Write the Arnoldi relation as
$A P^{-1} Q_m = Q_{m+1}\bar H_m$ and the unitary least-squares reduction as
$U\bar H_m = [R; 0]$. A harmonic Ritz vector $Q_m y$ satisfies

$$
\bar H_m^\dagger \bar H_m y =
\theta \bar H_m^\dagger [y; 0].
$$

For nonsingular $R$, cancelling $R^\dagger$ gives $R y = \theta U_{1:m,1:m}y$.
A triangular solve and an eigensolve on rank zero identify the smallest $|\theta|$ through
the largest $|1/\theta|$. These directions can capture modes that ordinary GMRES repeatedly
has to resolve. A real solve keeps complex conjugate pairs together.

The solver retains at most $d=\min(\lfloor m/4\rfloor,24)$ directions. This choice limits
the work of rotating the basis and leaves at least $m-d$ slots for fresh steps. There is no
additional input setting. Each rank rotates its rows in strips and projects the recomputed
true residual into the retained space plus the residual direction. An unreliable reduced
problem falls back to ordinary restarted GMRES. Only the true RMS residual determines
convergence. Selection uses the same candidates, amplitudes and scoring rule.

### Saving a linear solve

A [checkpoint](../input/write.md#snoci-and-noci-pt2-restarts) at a deflated restart holds
the updated amplitudes and the compressed subspace. A stop partway through a cycle saves
the amplitudes at its start, all live Arnoldi vectors, the rotated Hessenberg matrix, the
rotated right-hand side, the leading unitary reduction and the Givens rotations. The next
inner step continues from the last saved direction. The right preconditioner $P^{-1}$ is
linear, so the correction
$P^{-1}\sum_j y_j q_j$ can be formed when the cycle ends without storing preconditioned
vectors as well. If the recovered NOCI state has a different overall phase, the amplitudes
and Arnoldi vectors acquire the same phase. The small least-squares problem is unchanged.

### Imaginary shifts

Where a projected candidate is nearly degenerate with the NOCI state, ${}^{xJ,wI}M^{(k)}$ is nearly
singular and the amplitudes diverge: the intruder-state problem. An imaginary level shift
$\hat H_0^{(k)} \rightarrow \hat H_0^{(k)} + i\epsilon\,\hat Q^{(k)}_\text{state}$
{cite}`forsberg1997,burton2020` moves these poles off the real axis, so the equation becomes

$$
\sum_{wI\in\mathcal S_N^{(k)}}{}^{xJ,wI}M^{(k)}(\epsilon)\,a_{wI}^{(k)}(\epsilon) = -{}^{xJ}V^{(k)},
\qquad
{}^{xJ,wI}M^{(k)}(\epsilon) = {}^{xJ,wI}F^{(k)} - E_0^{(k)}\,{}^{xJ,wI}S^{(k)} + i\epsilon\,{}^{xJ,wI}S^{(k)},
$$

and the energy is the real part of the Hylleraas functional,

$$
E_\text{PT2}^{(k)}(\epsilon) = \operatorname{Re}\Big[
\sum_{xJ,wI}a_{xJ}^{(k)*}(\epsilon)\,{}^{xJ,wI}M^{(k)}(\epsilon)\,a_{wI}^{(k)}(\epsilon)
+ \sum_{xJ}a_{xJ}^{(k)*}(\epsilon)\,{}^{xJ}V^{(k)}
+ \sum_{xJ}{}^{xJ}V^{(k)*}a_{xJ}^{(k)}(\epsilon)\Big],
$$

which reduces to $E_\text{PT2}^{(k)}$ at $\epsilon = 0$. The shift removes the divergences at the
cost of a small shift-dependent bias. `snoci.imag_shift` sets the shifts $\epsilon$ to solve for.

### First-order interacting space

Arbitrary excitation orders are accepted, but the rigorous NOCI-PT2 first-order interacting space
$\mathcal A_N^{(k)}$ consists of the single and double excitations of the references. Use
`excit.orders = {1, 2}` for NOCI-PT2 energies.

## Selected NOCI

:::{warning}
SNOCI has not been worked on for a long time and is not well developed. Its cost currently blows up
as the selected space grows. Work on it is planned.
:::

SNOCI repeats the NOCI-PT2 step, with $(k)$ labelling the selected space at iteration $k$, and
scores every candidate by its perturbative contribution,

$$
s_{xI}^{(k)} = \big|a_{xI}^{(k)}\,{}^{xI}V^{(k)}\big|.
$$

At each iteration it:

1. solves the generalised eigenvalue problem in $\mathcal V_N^{(k)}$;
2. constructs or updates the external candidate pool;
3. builds the current–candidate overlap, Hamiltonian and generalised-Fock quantities;
4. projects the candidates against the current NOCI state;
5. solves the projected NOCI-PT2 amplitude equation;
6. adds the candidates with $s_{xI}^{(k)} > \sigma$, at most `max_add` per iteration, to form
   $\mathcal V_N^{(k+1)}$, where $\sigma$ is `sigma`.

The iteration stops when $|E_\text{PT2}^{(k)}|$ falls below `tol`, when no candidate passes
$\sigma$, or after `max_iter` iterations or once the space reaches `max_dim` determinants. A
calculation limited to one iteration is a plain NOCI-PT2 calculation.

The correction is state-specific: $|\Psi^{(k)}\rangle$ may be any eigenstate of the reference
NOCI problem, not only the lowest. `roots` lists the states to correct, and each receives its own
generalised Fock operator, projector and amplitude equation. With spin-broken references the NOCI
states need not be spin-pure, so each is reported with its
$\langle S^2\rangle = \sum_{wx} c_w^* c_x \langle{}^w\Psi|\hat S^2|{}^x\Psi\rangle$; where two states
of different spin cross, listing both follows each surface through the crossing.

NOCI-PT2 and SNOCI support holomorphic SCF states.
