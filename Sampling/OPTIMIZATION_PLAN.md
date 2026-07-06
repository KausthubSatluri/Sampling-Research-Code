# MollMetric Optimization Plan

> **Status: executed (W1–W4 complete, W5 not needed at current N).**
> Final benchmark (`Experiments/bench_results/final.json`, 3 seeds, same
> protocol as §1):
>
> | run | steps→conv | wall→conv | final MMD² |
> |---|---|---|---|
> | gauss/MollMetric (h=1.25) | **19** (was never) | **0.027 s** | 2.0e-6 |
> | gauss/Blob (reference) | 49 | 0.084 s | 1.3e-5 |
> | mix/MollMetric (h=1.25, warmup 2.0×100) | **173** (was never) | **0.31 s** | 1.1e-3 |
> | mix/ULA & mix/Blob (references) | never | — | 1.8e-2 / 5.9e-2 |
>
> Acceptance criteria §5: all met. W4 finding: ε-annealing implemented but a
> wash on the mixture (kept opt-in, documented in `mollmetric.md` §7); the win
> came from the step-size warmup instead. Details per workstream below.

Branch: `optimize-mollmetric-sampler`. Goal: make the `MollMetric` sampler
(`Sampling/config.py`) reach good convergence in little time — both **compute
time** (wall-clock seconds of `sampler.step`) and **program time** (number of
Euler steps). Everything below is grounded in measurements taken on this branch
(`Experiments/benchmark.py`, `Experiments/diagnose_mollmetric.py`).

## 1. Definitions (what "time to convergence" means)

- **Convergence metric.** MMD² to the target, the quantity the repo already
  tracks (`GaussianMMD` / `GaussianMixtureMMD`).
- **Noise floor.** The MMD² of an i.i.d. N-particle sample drawn from the
  target itself, estimated as the median/p95 over 20 independent draws
  (`benchmark.noise_floor`). A sampler that beats this is indistinguishable
  from perfect at that particle count. (Deterministic flows *can* beat it —
  they produce super-uniform configurations — so the floor is a threshold,
  not a bound.)
- **Converged.** First step k with MMD² ≤ 2 × floor_p95 **sustained** for all
  later recorded steps (transient dips don't count).
- **Timing protocol.** CPU, fixed seeds (1234 + repeat index), ≥3 repeats,
  report medians. Wall-clock = `time.perf_counter` around `sampler.step` only
  (metric evaluation excluded — it's instrumentation, not sampling). Three
  clocks reported per run: wall-seconds to convergence, steps to convergence,
  and flow time (steps × step_size).

## 2. Baseline (tests.py configs, N=1000, d=2, 3 seeds)

| run | threshold | final MMD² | steps→conv | wall→conv | ms/step |
|---|---|---|---|---|---|
| gauss / ULA (h=1) | 1.9e-3 | 9.7e-4 | 85 | 0.004 s | 0.1 |
| gauss / Blob (h=0.5) | 1.9e-3 | 1.3e-5 | 50 | 0.093 s | 1.8 |
| gauss / MollMetric (h=0.2) | 2.9e-3 | 5.1e-3 | **never** | — | 3.2 |
| mix / ULA (h=0.5) | 1.9e-3 | 1.8e-2 | never | — | 0.4 |
| mix / Blob (h=0.5) | 2.1e-3 | 5.9e-2 | never | — | 2.2 |
| mix / MollMetric (h=0.5) | 1.0e-3 | 7.9e-2 | never | — | 3.3 |

## 3. Diagnostic findings (what actually limits MollMetric)

1. **The Gaussian failure is a tuning artifact, not noise.** The plateau is set
   by *flow time*, not by the M=1 Monte Carlo estimator: M ∈ {1,4,16} changes
   the tail MMD² by <25% while h dominates it by orders of magnitude
   (h=0.4 → 3.6e-7; h=0.05 → 1.9e-2 after 300 steps). The baseline h=0.2 ×
   100 steps = flow time 20 is simply too short (needs ~40–60).
2. **Large steps are stable and better.** Gaussian target converges to
   ~1–2e-6 (≈1000× below the floor) for h up to 1.5; degradation starts at
   h≈2. At h=1.5, 40 steps suffice.
3. **The step has an exact 2× speedup.** Softmax weights sum to 1, so
   Σⱼ wⱼ(y−xⱼ) = y − wX. The N²×d `diff` tensor in `_u` never needs to be
   materialized: `w = softmax(−cdist(Y,X)²/2ε)`, then
   `u = (Y − w@X)/ε − w@G`. Verified identical to 4e-6 (float32 round-off);
   measured 1.4 vs 2.9 ms (N=1000) up to 79 vs 161 ms (N=8000), and memory
   drops from O(N²d) to O(N²).
4. **Cost is O(N²)** per step, confirmed empirically (500→8000 particles).
5. **The mixture is a real (physical) bottleneck.** Best result: h=1.0, flow
   time 400 → MMD² 2.3e-3 (≈ threshold; beats ULA 1.8e-2 and Blob 5.9e-2).
   h≥1.5 degrades. Mass transport between well-separated modes is slow for
   the deterministic flow — this needs algorithmic work (W4), not tuning.

## 4. Workstreams (in order)

### W1 — Exact step reformulation  *(sonnet; small diff, verified identity)*
Rewrite `MollMetric._u` as `cdist` + softmax + two matmuls (finding 3).
Add a regression test asserting the new `_u` matches the old formula to
float tolerance on random inputs, and that a seeded end-to-end run is
unchanged. Update `mollmetric.md` §6 accordingly.
**Expected: ~2× wall-clock per step, O(N²) memory. Zero behavior change.**

### W2 — Retune defaults & tests.py configs  *(haiku sweep + main-thread judgment)*
Sweep h on both targets with the benchmark harness (finding 2); set the
Gaussian experiment to h≈1.0–1.5 and mixture to h≈1.0 with enough steps to
hit flow time ~60 / ~400. Keep `n_samples=1` as default (finding 1) and note
in `mollmetric.md` that M>1 buys little at these settings.
**Expected: gauss/MollMetric converges in ~40 steps ≈ 0.06 s (old ms/step),
~0.03 s after W1 — faster than Blob (0.09 s) with 10× better final MMD².**

### W3 — Benchmark + timing become first-class  *(haiku, mechanical)*
Promote `Experiments/benchmark.py` (already on this branch) to the canonical
harness: add `--sampler/--target/--h` filters, write JSON to
`Experiments/bench_results/`, and add optional per-step timing capture to
`Experiment.optimize` (opt-in flag, so `run()` output is unchanged). Add an
early-stop option: stop when the sustained-threshold criterion of §1 is met.
**Expected: every later change is judged by the same numbers; converged runs
stop paying for dead steps.**

### W4 — Mixture convergence (the hard problem)  *(main model / opus; design work)*
Candidates, to be evaluated with the harness, best-first:
- **ε-annealing:** start with large mollifier variance (wide kernel couples the
  modes, fast mass transport), decay toward the target ε. Analogous to
  tempering; likely the biggest flow-time win.
- **Step-size schedule:** large h during transport, smaller near equilibrium
  (h=1.5 was fine early on the Gaussian; instability appears near equilibrium).
- **Warm-start spread:** the lognormal init concentrates in one quadrant;
  document sensitivity, since users control this.
Success = mixture reaches the §1 threshold in ≤200 steps / ≤0.5 s wall.

### W5 — Scale in N (stretch, only if needed)
O(N²) is fine at N=1000 (1.4 ms/step post-W1) but 79 ms/step at N=8000.
Options if larger N becomes a requirement: chunked/streaed kernel evaluation
(constant memory), `torch.compile` on `_u`, MPS/GPU device path (the code
already threads `device` through), and only then approximation (subsampled
interaction / Nyström) — approximations change the flow, so they're last.

## 5. Acceptance criteria for the branch

1. Gaussian target: MollMetric converges (§1 sense) with wall-clock ≤ Blob's
   0.09 s and final MMD² ≤ Blob's 1.3e-5. (Already achievable per §3; W1+W2.)
2. Mixture target: MollMetric reaches its threshold within 0.5 s wall / 200
   steps, or the plan is revised with documented findings. (W4.)
3. Seeded regression test proves W1 changed nothing numerically.
4. `benchmark.py --json` output committed for baseline and final states.

## 6. Risks / open questions

- The MMD² threshold on the mixture may be strict for *any* N=1000 sampler
  (no baseline sampler reaches it); if W4's best effort lands near but above,
  re-derive the threshold from a converged long-run reference instead.
- ε-annealing changes the algorithm's contract (it no longer follows a single
  mollified metric); needs sign-off before becoming a default rather than an
  opt-in schedule.
- Stability boundary h≈2 was probed on one target/ε; W2's sweep should map it
  per (target, ε) before raising defaults.
