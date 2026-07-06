"""Regression test: the reformulated MollMetric._u equals the original formula.

The original implementation materialized the N x N x d diff tensor:
    diff = Y.unsqueeze(1) - X.unsqueeze(0)
    w = softmax(-diff.pow(2).sum(-1) / (2 eps))
    grad_log_rho = -(w.unsqueeze(-1) * diff).sum(1) / eps
The reformulation uses sum_j w_j (y - x_j) = y - w @ X (weights sum to 1).

Checks, in float64:
1. _u matches the literal original on random inputs to ~1e-12.
2. One full seeded step matches (identical noise consumption).
3. End-to-end sanity: a seeded 60-step run on the Gaussian target of
   tests.py reaches MMD^2 below the i.i.d.-sample noise floor scale (1e-3).

Run: .venv/bin/python Experiments/test_mollmetric_step.py
"""
import sys
import math
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import torch
import Sampling.config as cfg

torch.set_default_dtype(torch.float64)


def u_original(Y, X, G, epsilon):
    diff = Y.unsqueeze(1) - X.unsqueeze(0)
    w = torch.softmax(-diff.pow(2).sum(-1) / (2 * epsilon), dim=1)
    grad_log_rho = -(w.unsqueeze(-1) * diff).sum(1) / epsilon
    return -(grad_log_rho + w @ G)


def step_original(m, X, target, step_size):
    G = target.gradient(X, "cpu")
    sigma = math.sqrt(m.epsilon)
    v = torch.zeros_like(X)
    for _ in range(m.n_samples):
        v += u_original(X + sigma * torch.randn_like(X), X, G, m.epsilon)
    return X + step_size * v / m.n_samples


# 1. _u equivalence on random inputs
gen = torch.Generator().manual_seed(0)
for N, d, eps in [(50, 1, 0.25), (200, 2, 1.0), (100, 3, 4.0), (300, 2, 0.05)]:
    m = cfg.MollMetric(epsilon=eps)
    X = torch.randn(N, d, generator=gen)
    Y = X + math.sqrt(eps) * torch.randn(N, d, generator=gen)
    G = torch.randn(N, d, generator=gen)
    err = (m._u(Y, X, G) - u_original(Y, X, G, eps)).abs().max().item()
    assert err < 1e-10, f"_u mismatch (N={N}, d={d}, eps={eps}): {err}"
    print(f"_u  N={N:<4} d={d} eps={eps:<5} max err {err:.2e}  OK")

# 2. Full-step equivalence (same seed => same noise draws)
target = cfg.GaussianTarget(torch.full((2,), 5.0), 10.0 * torch.eye(2))
for M in (1, 4):
    m = cfg.MollMetric(epsilon=1.0, n_samples=M)
    torch.manual_seed(7)
    X0 = torch.randn(400, 2) + 1.0
    torch.manual_seed(11)
    X_new = m.step(X0.clone(), target, 0.5, "cpu")
    torch.manual_seed(11)
    X_ref = step_original(m, X0.clone(), target, 0.5)
    err = (X_new - X_ref).abs().max().item()
    assert err < 1e-10, f"step mismatch (M={M}): {err}"
    print(f"step M={M} max err {err:.2e}  OK")

# 3. End-to-end convergence sanity (float64, tests.py Gaussian config, h=1.0)
exp = cfg.gaussian_experiment(
    dimension=2, target_mean=5.0, target_cov=10.0,
    initial="lognormal", initial_mean=0.0, initial_cov=1.0,
    count=1000, steps=60, step_size=1.0, sampler="mollmetric", epsilon=1.0,
    output_dir="Experiments/bench_tmp")
torch.manual_seed(1234)
X = exp.initial.sample("cpu")
for _ in range(exp.steps):
    X = exp.sampler.step(X, exp.target, 1.0, "cpu")
final = exp.metric.distance(X).item()
assert final < 1e-3, f"end-to-end MMD^2 too high: {final}"
print(f"end-to-end 60-step MMD^2 = {final:.2e}  OK")

print("all MollMetric reformulation tests passed")
