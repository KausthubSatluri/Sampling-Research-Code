"""Equal-work accuracy benchmark for the normal-expectation integrators.

For Gauss-Hermite order q in dimension d, the rule has q**d nodes.  This
benchmark gives Monte Carlo q**d total samples and Sobol q points per
dimension, so every method performs the same number of integrand evaluations.

Run:
    .venv/bin/python Experiments/benchmark_integrators.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Callable

import torch

sys.path.append(str(Path(__file__).parent.parent))

from Sampling.integrators import (  # noqa: E402
    GaussHermiteIntegrator,
    MonteCarloIntegrator,
    SobolIntegrator,
)


TensorFunction = Callable[[torch.Tensor], torch.Tensor]


def test_functions(d: int) -> dict[str, tuple[TensorFunction, float]]:
    """Return functions with exact expectations under N(0, I_d)."""
    shift = torch.full((d,), 0.5, dtype=torch.float64)

    def polynomial(z: torch.Tensor) -> torch.Tensor:
        return (z.pow(4) + 0.5 * z.pow(2)).mean(dim=1)

    def shifted_bump(z: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.25 * (z - shift).pow(2).sum(dim=1))

    def ridge_indicator(z: torch.Tensor) -> torch.Tensor:
        return (z.sum(dim=1) / math.sqrt(d) > 0.5).to(torch.float64)

    bump_exact = math.exp(-d / 24.0) * 1.5 ** (-d / 2.0)
    indicator_exact = 0.5 * math.erfc(0.5 / math.sqrt(2.0))
    return {
        "polynomial": (polynomial, 3.5),
        "shifted_bump": (shifted_bump, bump_exact),
        "ridge_indicator": (ridge_indicator, indicator_exact),
    }


def estimate(integrator: object, d: int, fn: TensorFunction) -> float:
    z, weights = integrator.nodes(N=1, d=d, dtype=torch.float64)  # type: ignore[attr-defined]
    if z.ndim == 3:
        z = z[:, 0, :]
    return torch.dot(weights, fn(z)).item()


def summarize(errors: list[float]) -> dict[str, float]:
    values = torch.tensor(errors, dtype=torch.float64)
    return {
        "median_relative_error": values.median().item(),
        "q10_relative_error": values.quantile(0.10).item(),
        "q90_relative_error": values.quantile(0.90).item(),
    }


def run_benchmark(max_dimension: int, gh_order: int, trials: int,
                  base_seed: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for d in range(1, max_dimension + 1):
        budget = gh_order ** d
        functions = test_functions(d)
        errors = {
            name: {method: [] for method in ("gh", "mc", "sobol")}
            for name in functions
        }

        gh = GaussHermiteIntegrator(n_nodes=gh_order)
        for name, (fn, exact) in functions.items():
            relative_error = abs(estimate(gh, d, fn) - exact) / abs(exact)
            errors[name]["gh"].append(relative_error)

        for trial in range(trials):
            seed = base_seed + 10_000 * d + trial
            torch.manual_seed(seed)
            mc = MonteCarloIntegrator(n_samples=budget)
            sobol = SobolIntegrator(n_samples=gh_order, seed=seed)
            for name, (fn, exact) in functions.items():
                errors[name]["mc"].append(
                    abs(estimate(mc, d, fn) - exact) / abs(exact)
                )
                errors[name]["sobol"].append(
                    abs(estimate(sobol, d, fn) - exact) / abs(exact)
                )

        for name in functions:
            summaries = {
                method: summarize(method_errors)
                for method, method_errors in errors[name].items()
            }
            winner = min(
                summaries,
                key=lambda method: summaries[method]["median_relative_error"],
            )
            rows.append({
                "dimension": d,
                "evaluations": budget,
                "function": name,
                "winner": winner,
                "methods": summaries,
            })
    return rows


def print_table(rows: list[dict[str, object]]) -> None:
    print("Errors are median relative errors; MC and Sobol use independent scrambles.")
    print(f"{'d':>2} {'evals':>7} {'function':<16} {'GH':>11} {'MC':>11} {'Sobol':>11} {'best':>7}")
    for row in rows:
        methods = row["methods"]
        assert isinstance(methods, dict)
        medians = {
            method: methods[method]["median_relative_error"]
            for method in ("gh", "mc", "sobol")
        }
        print(
            f"{row['dimension']:2d} {row['evaluations']:7d} "
            f"{row['function']:<16} {medians['gh']:11.3e} "
            f"{medians['mc']:11.3e} {medians['sobol']:11.3e} "
            f"{row['winner']:>7}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-dimension", type=int, default=10)
    parser.add_argument("--gh-order", type=int, default=3)
    parser.add_argument("--trials", type=int, default=256)
    parser.add_argument("--base-seed", type=int, default=20260719)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = run_benchmark(
        max_dimension=args.max_dimension,
        gh_order=args.gh_order,
        trials=args.trials,
        base_seed=args.base_seed,
    )
    print_table(rows)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
