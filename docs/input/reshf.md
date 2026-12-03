# ResHF: `reshf`

The `reshf` table optimises a ground state and its lowest excitations by
[ResHF](../methods/noci.md#reshf-reference-optimisation), and the optimised determinants are the
reference NOCI basis.

```lua
-- Optimise RHF and its five lowest excitations for the NOCI ground state alone.
reshf = {
    n = 6,
    weights = {1.0},
    cutoff = 1e-8,
}
```

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `n` | integer | `1` | Number of determinants: the ground state and its `n - 1` lowest excitations. Positive. |
| `weights` | list of numbers | `{1.0}` | State weights $w_I$ of $E_\text{SA} = \sum_I w_I E_I$, lowest root first. Non-negative and summing to one; no more weights than NOCI roots. |
| `cutoff` | number | `1e-8` | Relative floor on the singular values of each occupied-orbital overlap, keeping nearly orthogonal pairs finite. Positive. |

- The ground state is the one state with `noci = true`, normally RHF.
- The excitations promote one hole $o$ orbitals below the highest occupied orbital to $v$ orbitals
  above the lowest virtual one, at level $o + v$. The paired doubles, the same promotion in both
  spins, come first by level, then the alpha and beta singles by level.
- Convergence uses `scf.e_tol`, `scf.fds_sdf_tol`, `scf.max_cycle` and `scf.diis.space`.
- The reported commutator norm is summed over all determinants, so it grows roughly as the square
  root of their number.
- ResHF cannot be combined with holomorphic recipes.
- A closed-shell ground state and its paired doubles can be a stationary point of ResHF that it
  does not leave. Including the singles lets the orbitals break spin symmetry.
- In a scan, the determinants are rebuilt at every geometry from the ground state there.

## Optimising an excitation space

With an [`excit`](excit.md) table, every excitation of the `n` determinants of the `excit` orders
is optimised too, each with its own orbitals, and the optimised space is the reference NOCI basis.

```lua
-- Optimise every determinant of the RHF singles and doubles space together.
excit = { orders = {1, 2} }
reshf = { n = 1 }
```

- A determinant reached from more than one of the `n` is kept once.
- `det`, `qmc`, `snoci`, `gnoccmc` and `jmnoccmc` would expand this basis again, and are rejected.
- Every pair of determinants is stored each iteration, so memory and time grow as the square of
  the space size.
- Pairs of determinants are often exactly orthogonal at the start and rely on `cutoff`.
