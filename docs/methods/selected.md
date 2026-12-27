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
equation is solved iteratively by restarted GMRES {cite}`saad1986`. The right preconditioner
is fixed throughout each solve.

- `none` leaves the system unchanged.
- `diag` uses the inverse diagonal of the projected operator including the imaginary shift.
- `woodbury` adds a rank-two correction to the unprojected diagonal through the Woodbury
  identity {cite}`woodbury1950` to account for the projection against $|\Psi^{(k)}\rangle$.
- `fock-scaled` uses the same correction with a diagonal scaled by the Fock variance.

On both CPUs and GPUs, GMRES divides the $N$ candidate rows of each Arnoldi vector
into contiguous blocks across $P$ MPI ranks. Each rank holds $\lfloor N/P\rfloor$
rows, with one extra row on each of the first $N\bmod P$ ranks. GMRES keeps a full
basis on each rank if $P=1$, $N<P$ or a vector exceeds the MPI limit of $2^{31}-1$
doubles. Each complex entry counts as two doubles.

With restart dimension $m$, the distributed basis needs at most
$16(m+1)\lceil N/P\rceil$ bytes per rank in complex double precision and half
that in real double precision. GMRES runs on GPUs when every rank holds its
one-body operator on a GPU. Otherwise all ranks run GMRES on CPUs, though
individual ranks can still apply the operator on a GPU.

With a distributed basis, both Gram–Schmidt passes sum the projection coefficients
across ranks. MPI gathers each direction before preconditioning and the combined
correction once per restart. These transfers use host memory and work without
CUDA-aware MPI.

In a geometry scan, GMRES starts from the converged amplitudes of the previous geometry. The
candidates are matched by parent reference and occupation, which the orbital alignment after the
SCF ([SCF](scf.md)) keeps comparable, and candidates new to this geometry start from zero. The NOCI
state is fixed only up to a phase, which carries into both $\mathbf V^{(k)}$ and
$\mathbf a^{(k)}$, so the previous amplitudes are rescaled by the phase of
$\langle \mathbf V^{(k)}_{\text{prev}}, \mathbf V^{(k)}\rangle$. The solution is unchanged to
within the GMRES tolerance.

### Fock-scaled Woodbury preconditioning

For a normalised candidate $|d\rangle$, let $D_d=\langle d|\hat F|d\rangle-E_0+i\epsilon$.
In the orthonormal orbitals of its parent frame, $\hat F|d\rangle$ has a component along
$|d\rangle$ and components along its single substitutions. The latter are mutually
orthogonal, so the Fock variance is

$$
v_d = \langle d|\hat F^2|d\rangle - \langle d|\hat F|d\rangle^2
    = \sum_{\sigma}\sum_{i\in\mathrm{occ}_\sigma(d)}
      \sum_{a\in\mathrm{virt}_\sigma(d)} |f^\sigma_{ai}|^2 .
$$

This sum includes all single substitutions in the frame, even those outside the candidate
space. The norm of the unprojected action is therefore
$\|(\hat F-E_0+i\epsilon)|d\rangle\|=\sqrt{|D_d|^2+v_d}$.
To use that norm as the denominator magnitude, replace $D_d$ in the Woodbury
preconditioner by

$$
\widetilde D_d = \frac{D_d}{|D_d|}\sqrt{|D_d|^2+v_d}
$$

for $D_d\ne 0$, and use $\sqrt{v_d}$ otherwise. The rank-two projection correction
is unchanged. The norm identity holds within one frame. Using that norm to scale
the projected system across frames is an approximation.

Rank zero sums the variance once per distinct spin string and combines the two spin
contributions for each candidate. The same values serve every imaginary shift for
that root. Both CPU and GPU use the existing Woodbury application, with no additional
overlap or Fock products during GMRES. The amplitude equation, true residual test and
candidate selection rule are unchanged.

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

An excitation of a selected determinant can exceed doubles relative to its original
reference. Blocks whose two sides remain within singles and doubles of their
original references retain the biorthogonal contractions above. For same-frame
Slater–Condon products, each MPI rank builds and stores only the target rows
assigned to it by the $\alpha$ spin string. Each row can still couple to any
source in that frame. The CPU and GPU use the same assignment. GPU uploads
use a bounded host buffer for one field at a time.

For the other blocks, SNOCI first tries the [grouped spin products](#grouped-spin-products)
in the original orbital frames. This lets many selected determinants share one pair
of spin factors.

If the requested tables exceed the memory budget, the planner first tries
regenerating them one group pair at a time. It limits the size of each dense
array and then checks the actual space needed for the tables, products and
spin layouts. A large number of distinct spin strings can still make a single
pair too large. The planner limits further splitting to avoid an excessive
number of small products.

When Wick intermediates are unavailable or no worker can fit even the temporary
grouped product, SNOCI can use selected determinants as local references.
The transformations for a few local references can take less space than the
padded spin products in the original frames. Each candidate belongs to
the first selected determinant that generated it. Its occupation defines a local
reference in the same orbital frame. The local spin strings account for fermionic
signs and the candidate vector keeps its original indices.

MPI distributes ordered pairs of local references across ranks. Each rank estimates
storage for the orbital transformations, spin strings and work arrays. Each spin
needs one set of transformations for a nonsingular overlap and one more for each
near-zero occupied overlap. If the upper bound exceeds the budget, each rank counts
the near-zero singular values in batches of target references. The ranks then share
their coverage. Any uncovered terms still require Wick factors. If neither
representation can cover every term, the operator uses direct matrix elements.

The host operator remains resident during GPU solves, so GPU ranks check both RAM and
device memory. Ranks share the available RAM on their node and the free memory of
each GPU they use. On Linux the RAM estimate also accounts for finite cgroup v2 and
process address-space limits. The check sets aside space for the GMRES basis, working
vectors and a 10% margin. It uses the same row distribution as the solver for a
distributed basis on either CPUs or GPUs. These estimates cannot guarantee that allocations will succeed
if other processes consume memory during setup.

The log counts ordered bra–ket pairs between distinct, nonempty orbital frames.
A block in the original singles and doubles space counts once. When a block requires
local references, each ordered pair of local references counts once. Same-frame
products are excluded. The numerator counts the pairs actually biorthogonalised
across all ranks.

### Grouped spin products

For the remaining pairs, group determinants by how often each of their two spin
strings occurs. If $d_\alpha$ and $d_\beta$ are these counts, two cuts on
$1/d_\alpha - 1/d_\beta$ separate the determinants with a frequently reused
$\alpha$ or $\beta$ string from the central group. The planner compares several
cuts with keeping the group intact. It estimates the work from the dimensions
of the padded products in both spin orders. Each determinant belongs to exactly
one group within its source or target list.

For example, let $C$ contain the source amplitudes of one group, with zeros for
absent combinations of spin strings. Write $A$ and $B$ for the $\alpha$ and
$\beta$ overlaps. Contracting $\alpha$ first gives

$$
\Theta = A C, \qquad \Theta^F = F^\alpha C, \qquad
Y = (\Theta^F + \lambda \Theta) B^T + \Theta (F^\beta)^T.
$$

The first matrix product forms both intermediates together. The second combines
the shifted and unshifted intermediates with $B$ and $F^\beta$. Only the original
target determinants receive contributions.

A reciprocal pair of groups can share both spin tables. For the forward product
$P\to Q$ with $\alpha$ first, store the $\alpha$ tables with $P$ as bra and the
$\beta$ tables with $Q$ as bra. The reverse product starts with $\beta$ and
exchanges the two tables. Hermiticity gives $A^{PQ}=(A^{QP})^\dagger$ and the
same relation for the other spin factors. For example, with coefficients packed as
$C^T$, the first product uses

$$
\left[(C^T)^* A^{PQ}\right]^* = C^T (A^{QP})^T.
$$

The conjugation applies to the factors before introducing $\lambda$. Both
directions use the same imaginary shift and their own source amplitudes. A
diagonal group or a group with only one uncovered direction contributes once.

CPU and GPU use the same group boundaries and contraction order. Large groups
are split to bound the work arrays. MPI assigns a complete group pair to one
worker, starting with the largest tables and balancing the number of spin factors.
The planner checks each worker's share of the tables against its own memory budget.
With `factor_tables = "none"` the worker generates both tables for one pair, uses
them in both directions and reuses the buffer for the next pair. With RAM or disk
storage it builds the same tables once per solve. The printed `factor_tables`
estimate counts the raw tables across workers, including any repeated strings
across groups. It is distinct from the peak temporary storage. These choices
preserve the candidate space, selection rule and GMRES parameters.

To generate a spin table, the CPU sorts source strings by excitation rank, holes
and particles. The GPU uses the same ordering on both sides of the table. This
places strings with common holes next to each other. The CPU evaluates a packet
of sources for one target using SIMD. The GPU assigns one thread to each pair of
strings and writes the factors to their original row and column in the BLAS layout.

For a single Wick branch with no zero-overlap orbital pairs, the GPU selects
a kernel by the bra and ket excitation ranks $(R_x,R_w)$. The fixed kernels
cover the same nonzero rank pairs as the CPU. The general GPU kernel handles
higher ranks, the unexcited pair and sums over zero-overlap assignments or
near-zero branches.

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

MPI rank zero reports each preparation stage as it starts. The iteration header precedes
the candidate pool update, and the determinant counts appear once the pool is ready.
For each corrected state, the `NOCI-PT2 preparation` section shows which steps run before
GMRES. For example, `Computing candidate couplings...` marks the start of the contractions
described below.

The correction is state-specific: $|\Psi^{(k)}\rangle$ may be any eigenstate of the reference
NOCI problem, not only the lowest. `roots` lists the states to correct, and each receives its own
generalised Fock operator, projector and amplitude equation. With spin-broken references the NOCI
states need not be spin-pure, so each is reported with its
$\langle S^2\rangle = \sum_{wx} c_w^* c_x \langle{}^w\Psi|\hat S^2|{}^x\Psi\rangle$; where two states
of different spin cross, listing both follows each surface through the crossing.

NOCI-PT2 and SNOCI support holomorphic SCF states.

### Two-body couplings

In step 3 each MPI rank needs $Hc$, $Sc$ and $Fc$ on its candidate rows and
$Fc$ on the selected rows. Let $P$ denote an orthonormal source frame spanning
the full orbital space. Insert its complete determinant identity between the
target bra in frame $Q$ and the operator $\hat O$,

$$
\sum_{I\in\mathcal V_P} \langle {}^Q\Psi_J|\hat O|{}^P\Psi_I\rangle c_I
=
\sum_K \langle {}^Q\Psi_J|{}^P\Psi_K\rangle
\underbrace{\sum_{I\in\mathcal V_P}
\langle {}^P\Psi_K|\hat O|{}^P\Psi_I\rangle c_I}_{W^P_K}.
$$

For $\hat O=\hat H$ the Slater–Condon rules restrict $K$ to the selected
determinants and all their single and double substitutions in $P$. This also
covers $\hat I$ and $\hat F$. Restricting $K$ to the selected determinants
alone would drop terms, since a substitution in $P$ can overlap a bra in $Q$.

Index $W^P$ by its two spin strings. With $A^{QP}$ and $B^{QP}$ the respective
$\alpha$ and $\beta$ overlap matrices, the contribution is
$A^{QP} W^P (B^{QP})^T$. The transpose is ordinary because the target bra
already enters both overlaps. For $P=Q$ the contribution is simply $W^P$.

The host constructs all three sparse actions once per root on each rank.
CPU and GPU use the same groups of spin strings, generate Wick overlap
factors for each block and contract them with BLAS or cuBLAS. Only the
output rows are partitioned. MPI gathers the products in candidate order
before projection. No persistent factor tables are required.

Direct row contractions remain available when there are fewer cross-frame
determinant pairs than spin-string pairs, when the complete source action
cannot be formed, or when Wick evaluation is disabled or being checked.
The candidate pool, amplitude equation and selection rule are unchanged.

### Ground-state diagonalisation

For `roots = {0}` with `follow = false`, SNOCI uses restarted Davidson from 4096
selected determinants when a previous state is available. Each promotion appends zeros
to the previous coefficients. A restart uses the saved coefficients in the current
determinant order. Other roots and state following use the dense solver.

The columns of $V$ are Euclidean orthonormal. Each new direction $v$ requires one
pair of products $H v$ and $S v$. Retaining $W = H V$ and $U = S V$ gives the
projected problem and residual

$$
(V^\dagger W)y = E(V^\dagger U)y,\qquad
c = V y,\qquad r = W y - E U y.
$$

The diagonal correction $-r_i/(H_{ii}-E S_{ii})$ uses a lower bound on the magnitude
of the denominator. At 32 columns the solver retains the lowest Ritz vector and its
two images. It checks the final residual directly against
$\lVert Hc-E S c\rVert_2 \leq 10^{-10}$.

A small eigenvalue of $S$ can be absent from $V^\dagger S V$. Before the solve,
rank zero checks whether the entire overlap lies above the Löwdin cutoff $\tau$.
It first tries a diagonal dominance bound, then a Cholesky factorisation of
$S-(\tau+\delta)I$ with a small roundoff margin $\delta$. The factorisation has
cubic cost and needs one temporary matrix. If the check fails, the usual dense
solver projects out the small overlap eigenvalues. Breakdown or failure to
converge within 256 iterations also returns to the dense solver.

MPI ranks apply disjoint rows of $H$ and $S$ and gather both products. With GPU
support, the local rows remain resident for the eigensolve when every rank has
enough device memory. Otherwise all ranks use the CPU. Rank zero solves the small
projected problem in both cases.
