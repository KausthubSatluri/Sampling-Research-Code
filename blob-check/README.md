# blob-check: verification of `Sampling.config.Blob` against arXiv:1709.09195

Verification of the repo's blob-method sampler against the math in
Carrillo, Craig, Patacchini, *A blob method for diffusion* (arXiv:1709.09195v4),
plus reproductions of the Section 6 numerical experiments.

## Verdict

**The implementation is correct.** `Blob.step` is exactly one forward-Euler step
of the paper's ODE system (23) for linear diffusion (m = 1, W = 0) with equal
particle masses 1/N, verified to machine precision (~2e-16), and it reproduces
the paper's Section 6 convergence rates.

## Math ↔ code mapping

Paper eq. (22)/(23) with m = 1, W = 0, masses m_j = 1/N:

    dX_i/dt = -grad V(X_i)
              - (1/N) sum_j grad phi_eps(X_i - X_j) [ 1/(phi_eps*mu)(X_i) + 1/(phi_eps*mu)(X_j) ]

with (phi_eps*mu)(X_k) = (1/N) sum_l phi_eps(X_k - X_l), and (Section 6.2)
phi_eps(x) = (8 pi eps^2)^{-d/2} exp(-|x|^2 / (8 eps^2)).

In `Blob.step`:

* `K = exp(-|X_i - X_j|^2 / (2 epsilon))` is the *unnormalized* mollifier with
  **variance `epsilon`**; the normalization constant cancels exactly between
  `grad phi_eps` and `1/(phi_eps * mu)`, so omitting it is legitimate.
* `inv_rho[i] = N / K.sum(1)[i]` = 1/(phi_eps*mu)(X_i) (up to the cancelling constant).
* `interaction = (dt/(N*epsilon)) * sum_j K_ij (inv_i + inv_j) (X_i - X_j)`
  = -dt · (mollified-entropy velocity). The `sums[:,None]*X - coeff @ X`
  identity is just the vectorized form of `sum_j coeff_ij (X_i - X_j)`.
* `X <- X - dt*grad V + interaction` is forward Euler on (23). ✓
* The self-term K_ii = 1 is correctly included in `K.sum(1)` (the convolution
  phi_eps*mu includes the particle's own blob, as in the paper).

**Parameter convention:** code `epsilon` = mollifier *variance* = 4·(paper ε)².
To match the paper's ε = h^0.99 prescription, use `Blob(epsilon=4*h**1.98)`.

**Scope:** the code implements m = 1 (linear diffusion) with a drift V only.
The paper's m ≥ 2 (porous-medium) cases and interaction potentials W are not
implemented, so the Section 6 experiments reproduced here are the m = 1 ones.
The code also uses equal masses (sampling setting), whereas the paper's grid
scheme uses weighted particles m_i = rho_0(ih)·h^d — `paper_reference.py`
implements the general weighted form and is used for the paper reproductions.

## Files / tests

| file | what it checks | result |
|---|---|---|
| `paper_reference.py` | literal (loop-based + vectorized) implementation of eq. (23), normalized mollifier, arbitrary weights | ground truth |
| `test_step_equivalence.py` | `Blob.step` vs eq. (23), 1–3 dims, with/without drift, single step + 100-step trajectories | **PASS**, max diff 2.2e-16 (single step), 8.9e-16 (100 steps) |
| `heat_1d.py` | Fig. 1 (m=1 panel) exact-vs-blob densities; Fig. 4 (m=1 column) convergence at t=0.05, eps=h^0.99 | slopes **W2 = 1.00 (paper 1.00), L1 = 1.95 (paper 2.00), L∞ = 1.95 (paper 2.00)** |
| `heat_1d_doublebump.py` | Fig. 2 (m=1 row), rho_0 = 0.3ψ(x+1)+0.7ψ(x−1), h=0.01 | **PASS**, worst L1 error 4.7e-3; gap fills (infinite propagation speed) as in paper |
| `heat_2d.py` | Fig. 5 (m=1), 2D convergence at t=0.05 | L1/L∞ slopes 1.73/1.61 over h∈[0.035,0.2], rising to ≈1.85 on the finest pair (pre-asymptotic, consistent with paper's ~2) |
| `test_sampler_fokker_planck.py` | end-to-end shipped sampler on linear Fokker–Planck dρ/dt=∇·(xρ)+Δρ: exact Gaussian evolution μ(t)=μ₀e^{-t}, σ²(t)=1+(σ₀²−1)e^{-2t} | **PASS**: mean/var match exact to ~1e-3 at t=0.5,1,2,4; converges to N(0,1) |

Notes:
* W2 slope convention: comparing the atomic particle measure to the continuum
  solution gives the paper's O(h) (dominated by the h-spaced discretization);
  a midpoint-quantile evaluation cancels that term and reveals the O(h²)
  dynamical error. `heat_1d.py` reports the paper-convention number.
* Section 6 outputs: `figure1_heat_m1.png`, `figure2_doublebump_m1.png`,
  `convergence_heat_1d.png`, `convergence_heat_2d.png`.

## Running

From this directory (needs numpy/scipy/matplotlib/torch):

    python3 test_step_equivalence.py
    python3 heat_1d.py
    python3 heat_1d_doublebump.py
    python3 heat_2d.py          # caches per-h results in heat2d_cache.json
    python3 test_sampler_fokker_planck.py
