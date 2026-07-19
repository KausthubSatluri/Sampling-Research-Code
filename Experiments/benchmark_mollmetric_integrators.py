"""Equal-work benchmark of GH and Sobol on the MollMetric ``_u`` integrand.

For a finite cloud ``X`` and gradients ``G``, let ``I`` be uniform on the
particle indices and ``Z ~ N(0, I_d)``.  Gaussian integration by parts gives

    E[u(X_I + sqrt(epsilon) Z; X, G, epsilon)] = -mean(G, dim=0).

Thus the benchmark has an exact finite-cloud reference and does not require a
higher-budget numerical method as ground truth.  Run, for example,

    .venv/bin/python Experiments/benchmark_mollmetric_integrators.py \
        --output Experiments/mollmetric_integrator_benchmark_results.json

To reproduce the multi-cloud evidence used by ``AutoIntegrator``, run

    .venv/bin/python Experiments/benchmark_mollmetric_integrators.py \
        --auto-calibration \
        --output Experiments/auto_integrator_calibration.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent.parent))

from Sampling.integrators import GaussHermiteIntegrator, SobolIntegrator  # noqa: E402
from Sampling.samplers import MollMetric  # noqa: E402


DTYPE = torch.float64
AUTO_CALIBRATION_CLOUD_SEEDS = (17, 101, 1009, 10007, 20260719)
AUTO_CALIBRATION_MAX_DIMENSIONS = {2: 9, 3: 8, 4: 8, 5: 8}


def make_cloud(d: int, n_particles: int, base_seed: int) -> torch.Tensor:
    """Return a fixed, non-symmetric Gaussian-style particle cloud."""
    generator = torch.Generator(device="cpu").manual_seed(base_seed + 1_003 * d)
    centered = torch.randn(n_particles, d, generator=generator, dtype=DTYPE)
    centered -= centered.mean(dim=0, keepdim=True)
    coordinates = torch.arange(d, dtype=DTYPE)
    shift = 0.50 + 0.10 * torch.sin(coordinates + 1.0)
    return centered + shift


def batched_u(y: torch.Tensor, x: torch.Tensor, g: torch.Tensor,
              epsilon: float) -> torch.Tensor:
    """Vectorized ``MollMetric._u`` for ``y`` shaped ``(S, N, d)``."""
    s, n, d = y.shape
    flat_y = y.reshape(s * n, d)
    weights = torch.softmax(
        -torch.cdist(flat_y, x).square() / (2.0 * epsilon), dim=1
    )
    grad_log_rho = -(flat_y - weights @ x) / epsilon
    return -(grad_log_rho + weights @ g).reshape(s, n, d)


def estimate(nodes: torch.Tensor, weights: torch.Tensor, x: torch.Tensor,
             g: torch.Tensor, epsilon: float, chunk_size: int) -> torch.Tensor:
    """Average ``_u`` over KDE components and quadrature nodes in chunks."""
    total = torch.zeros(x.shape[1], dtype=DTYPE)
    sigma = math.sqrt(epsilon)
    for start in range(0, nodes.shape[0], chunk_size):
        stop = min(start + chunk_size, nodes.shape[0])
        y = x.unsqueeze(0) + sigma * nodes[start:stop].unsqueeze(1)
        values = batched_u(y, x, g, epsilon).mean(dim=1)
        total += (weights[start:stop, None] * values).sum(dim=0)
    return total


def relative_l2(estimate_value: torch.Tensor, exact: torch.Tensor) -> float:
    return (torch.linalg.vector_norm(estimate_value - exact)
            / torch.linalg.vector_norm(exact)).item()


def validate_implementation(gh_order: int) -> None:
    """Check vectorization against ``_u`` and validate both quadrature rules."""
    d, n, epsilon = 3, 5, 1.5
    x = make_cloud(d, n, base_seed=91)
    g = x.clone()
    nodes, _ = SobolIntegrator(n_samples=7, seed=17).nodes(n, d, dtype=DTYPE)
    y = x.unsqueeze(0) + math.sqrt(epsilon) * nodes[:4].unsqueeze(1)
    vectorized = batched_u(y, x, g, epsilon)
    sampler = MollMetric(epsilon=epsilon)
    direct = torch.stack([sampler._u(y[k], x, g, epsilon) for k in range(4)])
    torch.testing.assert_close(vectorized, direct, rtol=2e-13, atol=2e-13)

    for rule, expected in (
        (GaussHermiteIntegrator(n_nodes=gh_order), gh_order ** d),
        (SobolIntegrator(n_samples=gh_order, seed=17), gh_order ** d),
    ):
        z, w = rule.nodes(n, d, dtype=DTYPE)
        assert z.shape == (expected, d)
        assert w.shape == (expected,)
        torch.testing.assert_close(w.sum(), torch.tensor(1.0, dtype=DTYPE),
                                   rtol=2e-14, atol=2e-14)


def quantile_summary(errors: list[float]) -> dict[str, float]:
    values = torch.tensor(errors, dtype=DTYPE)
    return {
        "median_relative_l2_error": values.median().item(),
        "q10_relative_l2_error": values.quantile(0.10).item(),
        "q90_relative_l2_error": values.quantile(0.90).item(),
    }


def aggregate_calibration_errors(
    gh_errors: list[float], sobol_errors_by_cloud: list[list[float]]
) -> tuple[float, float, str]:
    """Aggregate cloud replications, favoring GH when medians tie."""
    if not gh_errors or len(gh_errors) != len(sobol_errors_by_cloud):
        raise ValueError("GH and Sobol errors must contain the same nonzero cloud count")
    if any(not errors for errors in sobol_errors_by_cloud):
        raise ValueError("each cloud must contain at least one Sobol scramble error")
    gh_median = statistics.median(gh_errors)
    sobol_median = statistics.median(
        statistics.median(errors) for errors in sobol_errors_by_cloud
    )
    return gh_median, sobol_median, "gh" if gh_median <= sobol_median else "sobol"


def run_benchmark(max_dimension: int, gh_order: int, n_particles: int,
                  scrambles: int, base_seed: int,
                  epsilon_per_dimension: float,
                  chunk_size: int) -> dict[str, object]:
    validate_implementation(gh_order)
    started = time.perf_counter()
    rows: list[dict[str, object]] = []
    for d in range(1, max_dimension + 1):
        n_evaluations = gh_order ** d
        epsilon = epsilon_per_dimension * d
        x = make_cloud(d, n_particles, base_seed)
        g = x.clone()  # Standard-Gaussian target: grad U(x) = x.
        exact = -g.mean(dim=0)

        gh = GaussHermiteIntegrator(n_nodes=gh_order)
        gh_nodes, gh_weights = gh.nodes(n_particles, d, dtype=DTYPE)
        assert gh_nodes.shape[0] == n_evaluations
        gh_value = estimate(
            gh_nodes, gh_weights, x, g, epsilon, chunk_size
        )
        gh_error = relative_l2(gh_value, exact)

        sobol_errors: list[float] = []
        for trial in range(scrambles):
            seed = base_seed + 100_003 * d + trial
            sobol = SobolIntegrator(n_samples=gh_order, seed=seed)
            sobol_nodes, sobol_weights = sobol.nodes(
                n_particles, d, dtype=DTYPE
            )
            assert sobol_nodes.shape[0] == n_evaluations
            sobol_value = estimate(
                sobol_nodes, sobol_weights, x, g, epsilon, chunk_size
            )
            sobol_errors.append(relative_l2(sobol_value, exact))

        sobol_summary = quantile_summary(sobol_errors)
        winner = (
            "gh" if gh_error <= sobol_summary["median_relative_l2_error"]
            else "sobol"
        )
        rows.append({
            "dimension": d,
            "evaluations": n_evaluations,
            "n_particles": n_particles,
            "epsilon": epsilon,
            "exact_vector": exact.tolist(),
            "gh_relative_l2_error": gh_error,
            "sobol": sobol_summary,
            "winner": winner,
        })

    runtime = time.perf_counter() - started
    return {
        "metadata": {
            "integrand": "MollMetric._u",
            "dtype": "float64",
            "gh_nodes_per_dimension": gh_order,
            "sobol_scrambles": scrambles,
            "base_seed": base_seed,
            "cloud": "centered finite N(0,I) draw plus deterministic shift",
            "target_gradient": "G=X (standard Gaussian target)",
            "epsilon_formula": f"epsilon={epsilon_per_dimension}*d",
            "exact_identity": "E_{I,Z}[u(X_I+sqrt(epsilon)Z)]=-mean(G)",
            "runtime_seconds": runtime,
        },
        "rows": rows,
    }


def run_auto_calibration(n_particles: int, scrambles: int,
                         epsilon_per_dimension: float,
                         chunk_size: int) -> dict[str, object]:
    """Run the replicated benchmark used to select AutoIntegrator cutoffs."""
    for q in AUTO_CALIBRATION_MAX_DIMENSIONS:
        validate_implementation(q)

    started = time.perf_counter()
    rows: list[dict[str, object]] = []
    for q, max_dimension in AUTO_CALIBRATION_MAX_DIMENSIONS.items():
        for d in range(1, max_dimension + 1):
            n_evaluations = q ** d
            epsilon = epsilon_per_dimension * d
            gh = GaussHermiteIntegrator(n_nodes=q)
            gh_nodes, gh_weights = gh.nodes(n_particles, d, dtype=DTYPE)
            assert gh_nodes.shape[0] == n_evaluations

            gh_errors: list[float] = []
            sobol_errors_by_cloud: list[list[float]] = []
            for cloud_seed in AUTO_CALIBRATION_CLOUD_SEEDS:
                x = make_cloud(d, n_particles, cloud_seed)
                g = x.clone()
                exact = -g.mean(dim=0)
                gh_value = estimate(
                    gh_nodes, gh_weights, x, g, epsilon, chunk_size
                )
                gh_errors.append(relative_l2(gh_value, exact))

                sobol_errors: list[float] = []
                for trial in range(scrambles):
                    seed = cloud_seed + 100_003 * d + trial
                    sobol = SobolIntegrator(n_samples=q, seed=seed)
                    sobol_nodes, sobol_weights = sobol.nodes(
                        n_particles, d, dtype=DTYPE
                    )
                    assert sobol_nodes.shape[0] == n_evaluations
                    sobol_value = estimate(
                        sobol_nodes, sobol_weights, x, g, epsilon, chunk_size
                    )
                    sobol_errors.append(relative_l2(sobol_value, exact))
                sobol_errors_by_cloud.append(sobol_errors)

            gh_median, sobol_median, winner = aggregate_calibration_errors(
                gh_errors, sobol_errors_by_cloud
            )
            rows.append({
                "q": q,
                "dimension": d,
                "evaluations": n_evaluations,
                "gh_median_relative_l2_error": gh_median,
                "sobol_median_relative_l2_error": sobol_median,
                "winner": winner,
            })

    return {
        "metadata": {
            "mode": "auto_integrator_calibration",
            "integrand": "MollMetric._u",
            "dtype": "float64",
            "sample_scope": "per_dimension",
            "orders": list(AUTO_CALIBRATION_MAX_DIMENSIONS),
            "max_dimension_by_order": AUTO_CALIBRATION_MAX_DIMENSIONS,
            "cloud_seeds": list(AUTO_CALIBRATION_CLOUD_SEEDS),
            "cloud_aggregation": "median of five relative L2 errors",
            "sobol_scrambles_per_cloud": scrambles,
            "sobol_aggregation": (
                "median across clouds of each cloud's median scramble error"
            ),
            "tie_breaker": "gh",
            "n_particles": n_particles,
            "cloud": "centered finite N(0,I) draw plus deterministic shift",
            "target_gradient": "G=X (standard Gaussian target)",
            "epsilon_formula": f"epsilon={epsilon_per_dimension}*d",
            "exact_identity": "E_{I,Z}[u(X_I+sqrt(epsilon)Z)]=-mean(G)",
            "runtime_seconds": time.perf_counter() - started,
        },
        "rows": rows,
    }


def print_table(result: dict[str, object]) -> None:
    metadata = result["metadata"]
    rows = result["rows"]
    assert isinstance(metadata, dict) and isinstance(rows, list)
    print("Relative L2 error against exact -mean(G); Sobol values summarize scrambles.")
    print(f"{'d':>2} {'evals':>7} {'eps':>6} {'GH':>11} "
          f"{'Sobol q10':>11} {'median':>11} {'q90':>11} {'best':>7}")
    for row in rows:
        assert isinstance(row, dict)
        sobol = row["sobol"]
        assert isinstance(sobol, dict)
        print(
            f"{row['dimension']:2d} {row['evaluations']:7d} {row['epsilon']:6.2f} "
            f"{row['gh_relative_l2_error']:11.3e} "
            f"{sobol['q10_relative_l2_error']:11.3e} "
            f"{sobol['median_relative_l2_error']:11.3e} "
            f"{sobol['q90_relative_l2_error']:11.3e} {row['winner']:>7}"
        )
    print(f"Runtime: {metadata['runtime_seconds']:.2f} s")


def print_auto_calibration_table(result: dict[str, object]) -> None:
    metadata = result["metadata"]
    rows = result["rows"]
    assert isinstance(metadata, dict) and isinstance(rows, list)
    print("Auto calibration: median relative L2 errors across five clouds.")
    print(f"{'q':>2} {'d':>2} {'evals':>7} {'GH':>11} {'Sobol':>11} {'best':>7}")
    for row in rows:
        assert isinstance(row, dict)
        print(
            f"{row['q']:2d} {row['dimension']:2d} {row['evaluations']:7d} "
            f"{row['gh_median_relative_l2_error']:11.3e} "
            f"{row['sobol_median_relative_l2_error']:11.3e} "
            f"{row['winner']:>7}"
        )
    print(f"Runtime: {metadata['runtime_seconds']:.2f} s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--auto-calibration", action="store_true",
        help="run the fixed five-cloud q=2..5 AutoIntegrator calibration",
    )
    parser.add_argument("--max-dimension", type=int, default=10)
    parser.add_argument("--gh-order", type=int, default=3)
    parser.add_argument("--n-particles", type=int, default=12)
    parser.add_argument("--scrambles", type=int, default=64)
    parser.add_argument("--base-seed", type=int, default=20260719)
    parser.add_argument("--epsilon-per-dimension", type=float, default=0.5)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.max_dimension, args.gh_order, args.n_particles, args.scrambles,
           args.chunk_size) < 1:
        parser.error("dimensions, GH order, particles, scrambles, and chunk size must be positive")
    if args.epsilon_per_dimension <= 0:
        parser.error("--epsilon-per-dimension must be positive")

    if args.auto_calibration:
        result = run_auto_calibration(
            n_particles=args.n_particles,
            scrambles=args.scrambles,
            epsilon_per_dimension=args.epsilon_per_dimension,
            chunk_size=args.chunk_size,
        )
        print_auto_calibration_table(result)
    else:
        result = run_benchmark(
            max_dimension=args.max_dimension,
            gh_order=args.gh_order,
            n_particles=args.n_particles,
            scrambles=args.scrambles,
            base_seed=args.base_seed,
            epsilon_per_dimension=args.epsilon_per_dimension,
            chunk_size=args.chunk_size,
        )
        print_table(result)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
