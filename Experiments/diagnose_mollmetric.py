"""Diagnostics for the MollMetric plateau and per-step cost.

1. Plateau vs (step_size h, MC samples M) on the Gaussian target: if the
   MMD^2 plateau is MC noise it should fall with h and with 1/M.
2. Per-step wall time vs particle count N (O(N^2) check) and vs M.

Run: .venv/bin/python Experiments/diagnose_mollmetric.py
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import torch
import Sampling.config as cfg

GAUSS = dict(dimension=2, target_mean=5.0, target_cov=10.0,
             initial="lognormal", initial_mean=0.0, initial_cov=1.0,
             output_dir="Experiments/bench_tmp")


def plateau(h, M, steps=300, count=1000, seed=1234):
    exp = cfg.gaussian_experiment(**GAUSS, count=count, steps=steps,
                                  step_size=h, sampler="mollmetric",
                                  epsilon=1.0, n_samples=M)
    torch.manual_seed(seed)
    X = exp.initial.sample("cpu")
    t0 = time.perf_counter()
    tail = []
    for s in range(steps):
        X = exp.sampler.step(X, exp.target, h, "cpu")
        if s >= steps - 50:
            tail.append(exp.metric.distance(X).item())
    wall = time.perf_counter() - t0
    t = torch.tensor(tail)
    return t.median().item(), wall / steps


print("== plateau MMD^2 (median of last 50 of 300 steps), Gaussian target, N=1000 ==")
for h in (0.4, 0.2, 0.1, 0.05):
    for M in (1, 4, 16):
        med, per = plateau(h, M)
        print(f"h={h:<5} M={M:<3} plateau={med:.2e}  {1e3*per:6.1f} ms/step")

print("== per-step cost vs N (h=0.2, M=1, 30 steps) ==")
for n in (500, 1000, 2000, 4000, 8000):
    _, per = plateau(0.2, 1, steps=30, count=n)
    print(f"N={n:<6} {1e3*per:7.1f} ms/step")
