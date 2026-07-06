"""Sampler benchmark: convergence quality vs. wall-clock and flow time.

Definitions used throughout the optimization work on this branch:

- **Noise floor**: the MMD^2 between the target and an i.i.d. N-particle sample
  from the target itself. Even a perfect sampler cannot reliably beat this, so
  it is the natural "converged" scale. We estimate median and 95th percentile
  over `FLOOR_DRAWS` independent draws.
- **Converged**: the first recorded step k such that MMD^2 <= THRESH_MULT x
  floor_p95 at step k *and at every later recorded step* (sustained, so a
  transient dip doesn't count).
- **Time to convergence** is reported three ways:
  wall-clock seconds of sampler.step calls up to k (compute time),
  number of steps k (program time), and flow time k * step_size.

Run: .venv/bin/python Experiments/benchmark.py [--repeats R] [--json PATH]
"""
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).parent.parent))

import torch
import Sampling.config as cfg

FLOOR_DRAWS = 20
THRESH_MULT = 2.0


def sample_target(target, n, generator=None):
    """Draw n i.i.d. points from a GaussianTarget or GaussianMixtureTarget."""
    if isinstance(target, cfg.GaussianTarget):
        L = torch.linalg.cholesky(target.cov_matrix)
        z = torch.randn(n, target.dimension, generator=generator)
        return target.mean + z @ L.T
    if isinstance(target, cfg.GaussianMixtureTarget):
        idx = torch.multinomial(target.weights, n, replacement=True,
                                generator=generator)
        z = torch.randn(n, target.dimension, generator=generator)
        mus = torch.stack(target.means)[idx]
        Ls = torch.stack([torch.linalg.cholesky(c) for c in target.covs])[idx]
        return mus + torch.einsum("nij,nj->ni", Ls, z)
    raise TypeError(f"unsupported target {type(target).__name__}")


def noise_floor(exp, n):
    # Seeded so every benchmark of the same (target, metric, N) sees the same
    # threshold -- otherwise cross-run comparisons use different goalposts.
    gen = torch.Generator().manual_seed(99)
    vals = []
    for _ in range(FLOOR_DRAWS):
        X = sample_target(exp.target, n, generator=gen)
        vals.append(exp.metric.distance(X).item())
    t = torch.tensor(vals)
    return t.median().item(), t.quantile(0.95).item()


def run_one(exp, step_size, seed):
    """One seeded run; returns per-step sampler wall time and MMD^2 history."""
    torch.manual_seed(seed)
    exp.sampler.reset()  # stateful samplers (annealing clocks) start fresh per repeat
    X = exp.initial.sample("cpu")
    mmd0 = exp.metric.distance(X).item()
    step_times, mmd = [], []
    for step in range(exp.steps):
        h = exp.warmup_size if (exp.warmup_size is not None
                                and step < exp.warmup_steps) else step_size
        t0 = time.perf_counter()
        X = exp.sampler.step(X, exp.target, h, "cpu")
        step_times.append(time.perf_counter() - t0)
        mmd.append(exp.metric.distance(X).item())
    return mmd0, step_times, mmd


def convergence_step(mmd, thresh):
    """First index k (1-based step) with mmd[j] <= thresh for all j >= k."""
    k = None
    for i, v in enumerate(mmd):
        if v <= thresh:
            if k is None:
                k = i + 1
        else:
            k = None
    return k


def flow_time(exp, k, step_size):
    """Flow time after k steps, accounting for an optional warmup phase."""
    if exp.warmup_size is not None and exp.warmup_steps > 0:
        return (exp.warmup_size * min(k, exp.warmup_steps)
                + step_size * max(k - exp.warmup_steps, 0))
    return k * step_size


def bench(name, exp, step_size, repeats):
    floor_med, floor_p95 = noise_floor(exp, exp.initial.count)
    thresh = THRESH_MULT * floor_p95
    rows = []
    for r in range(repeats):
        mmd0, times, mmd = run_one(exp, step_size, seed=1234 + r)
        k = convergence_step(mmd, thresh)
        rows.append({
            "seed": 1234 + r,
            "mmd_initial": mmd0,
            "mmd_final": mmd[-1],
            "steps_to_converge": k,
            "wall_s_to_converge": sum(times[:k]) if k else None,
            "flow_time_to_converge": flow_time(exp, k, step_size) if k else None,
            "wall_s_total": sum(times),
            "ms_per_step": 1e3 * sum(times) / len(times),
        })
    return {
        "name": name,
        "step_size": step_size,
        "steps": exp.steps,
        "N": exp.initial.count,
        "floor_median": floor_med,
        "floor_p95": floor_p95,
        "threshold": thresh,
        "runs": rows,
    }


def build_experiments():
    d = 2
    gauss: dict[str, Any] = dict(
        dimension=d, target_mean=5.0, target_cov=10.0,
        initial="lognormal", initial_mean=0.0, initial_cov=1.0,
        count=1000, steps=100, output_dir="Experiments/bench_tmp")
    mix: dict[str, Any] = dict(
        dimension=d,
        means=[torch.full((d,), -4.0), torch.full((d,), 4.0),
               torch.full((d,), 0.0)],
        covs=[1.0, 1.0, 1.0], weights=torch.tensor([0.5, 0.1, 0.4]),
        initial="lognormal", initial_mean=0.0, initial_cov=4.0,
        count=1000, output_dir="Experiments/bench_tmp")
    return [
        ("gauss/ula", cfg.gaussian_experiment(**gauss, step_size=1.0, sampler="ula"), 1.0),
        ("gauss/blob", cfg.gaussian_experiment(**gauss, step_size=0.5, sampler="blob", epsilon=1.0), 0.5),
        # MollMetric entries mirror the tuned tests.py configs (branch W2/W4).
        ("gauss/mollmetric", cfg.gaussian_experiment(**gauss, step_size=1.25, sampler="mollmetric", epsilon=1.0), 1.25),
        ("mix/ula", cfg.mixture_experiment(**mix, steps=200, step_size=0.5, sampler="ula"), 0.5),
        ("mix/blob", cfg.mixture_experiment(**mix, steps=200, step_size=0.5, sampler="blob", epsilon=0.25), 0.5),
        ("mix/mollmetric", cfg.mixture_experiment(**mix, steps=260, step_size=1.25,
                                                  warmup_size=2.0, warmup_steps=100,
                                                  sampler="mollmetric", epsilon=0.25), 1.25),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--h", type=float, default=None)
    ap.add_argument("--json", type=Path, default=Path("Experiments/bench_results/bench.json"))
    args = ap.parse_args()

    results = []
    for name, exp, h in build_experiments():
        if args.only is not None and args.only not in name:
            continue
        step_size = args.h if args.h is not None else h
        res = bench(name, exp, step_size, args.repeats)
        results.append(res)
        med = lambda key: sorted((r[key] if r[key] is not None else float("inf"))
                                 for r in res["runs"])[len(res["runs"]) // 2]
        k, wall = med("steps_to_converge"), med("wall_s_to_converge")
        print(f"{name:18s} thresh={res['threshold']:.2e} "
              f"final={med('mmd_final'):.2e} "
              f"steps->conv={k if k != float('inf') else 'never'} "
              f"wall->conv={wall if wall != float('inf') else 'never'} "
              f"({med('ms_per_step'):.1f} ms/step)")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
