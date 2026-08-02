"""Run GH node-count benchmarks against a 35-node reference, including cosine similarity.

Produces one static vector-field plot and one plot per particle-flow step size.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

sys.path.append(str(Path(__file__).parent.parent))

from Sampling.initials import LogNormalInitial  # noqa: E402
from Sampling.integrators import GaussHermiteIntegrator  # noqa: E402
from Sampling.samplers import MollMetric  # noqa: E402
from Sampling.targets import GaussianTarget  # noqa: E402
from benchmark_gh_quadrature import (  # noqa: E402
    VectorFieldMetrics,
    compare_gh_node_counts,
    compare_particle_flow_node_counts,
    particle_flow_vector_fields,
)

DIMENSION = 2
EPSILON = 0.5
SEED = 0
PARTICLE_COUNT = 1_000
REFERENCE_NODES = 35
CANDIDATE_NODES = list(range(1, 16))
STEP_COUNT = 5
STEP_SIZES = (0.01, 0.05, 0.1)

OUTPUT_DIR = Path(__file__).parent / "results" / "ref35_with_cosine"

CSV_HEADER = (
    "nodes,absolute_error,relative_error,median_error,median_relative_error,"
    "rmse,p95_error,maximum_error,cosine_similarity"
)


def print_table(comparisons: list[tuple[int, VectorFieldMetrics]]) -> None:
    print(CSV_HEADER)
    for node_count, m in comparisons:
        print(
            f"{node_count},{m.absolute_error:.6e},{m.relative_error:.6e},"
            f"{m.median_error:.6e},{m.median_relative_error:.6e},"
            f"{m.root_mean_square_error:.6e},{m.p95_error:.6e},"
            f"{m.maximum_error:.6e},{m.cosine_similarity:.12f}"
        )


def plot_with_cosine(
    comparisons: list[tuple[int, VectorFieldMetrics]],
    title: str,
    output_path: Path,
) -> None:
    """Three panels: absolute errors, relative errors, and cosine misalignment."""
    if not comparisons:
        raise ValueError("comparisons must not be empty")

    nodes = [node_count for node_count, _ in comparisons]
    metrics = [metric for _, metric in comparisons]
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)

    axes[0].plot(nodes, [m.absolute_error for m in metrics], marker="o", label="Mean absolute")
    axes[0].plot(nodes, [m.median_error for m in metrics], marker="o", label="Median absolute")
    axes[0].plot(nodes, [m.p95_error for m in metrics], marker="o", label="P95 absolute")
    axes[0].plot(nodes, [m.maximum_error for m in metrics], marker="o", label="Maximum")
    axes[0].plot(
        nodes,
        [m.root_mean_square_error for m in metrics],
        marker="o",
        linestyle="--",
        label="RMSE",
    )
    axes[0].set_title("Absolute error statistics")
    axes[0].set_ylabel("Error")

    axes[1].plot(nodes, [m.relative_error for m in metrics], marker="o", label="Global relative")
    axes[1].plot(
        nodes,
        [m.median_relative_error for m in metrics],
        marker="o",
        label="Median relative",
    )
    axes[1].set_title("Relative error statistics")
    axes[1].set_ylabel("Relative error")

    axes[2].plot(
        nodes,
        [1.0 - m.cosine_similarity for m in metrics],
        marker="o",
        color="tab:red",
        label=r"$1 - \cos$",
    )
    axes[2].set_title("Cosine misalignment (0 = identical direction)")
    axes[2].set_ylabel(r"$1 - \cos(u, v)$")

    for axis in axes:
        axis.set_yscale("symlog", linthresh=1e-16)
        axis.set_xlabel("Nodes per dimension")
        axis.set_xticks(nodes)
        axis.grid(True, which="both", alpha=0.3)
        axis.legend()

    figure.suptitle(title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def main() -> None:
    initial = LogNormalInitial(
        count=PARTICLE_COUNT,
        mean=torch.zeros(DIMENSION),
        cov_matrix=torch.eye(DIMENSION),
    )
    target = GaussianTarget(
        mean=torch.zeros(DIMENSION),
        cov_matrix=torch.eye(DIMENSION),
    )
    with torch.random.fork_rng():
        torch.manual_seed(SEED)
        frozen_particles = initial.sample()

    shared_params = (
        f"LogNormal init, Gaussian target, d={DIMENSION}, "
        f"N={PARTICLE_COUNT}, eps={EPSILON}, seed={SEED}, ref={REFERENCE_NODES} nodes/dim"
    )

    # --- Static vector field on the frozen particle state ---
    with torch.no_grad():
        reference_sampler = MollMetric(
            epsilon=EPSILON,
            integrator=GaussHermiteIntegrator(n_nodes=REFERENCE_NODES),
        )
        static_reference = reference_sampler.vector_field(frozen_particles, target)

    static_comparisons = compare_gh_node_counts(
        particles=frozen_particles,
        target=target,
        epsilon=EPSILON,
        node_counts=CANDIDATE_NODES,
        reference=static_reference,
    )
    print(f"=== static vector field | {shared_params} ===")
    print_table(static_comparisons)
    static_path = OUTPUT_DIR / "gh_static_vector_field.png"
    plot_with_cosine(
        static_comparisons,
        f"GH static vector-field error vs {REFERENCE_NODES}-node reference\n{shared_params}",
        static_path,
    )
    print(f"plot={static_path}\n")

    # --- Particle flows over a short explicit-Euler trajectory ---
    for step_size in STEP_SIZES:
        reference_flow = particle_flow_vector_fields(
            particles=frozen_particles,
            target=target,
            epsilon=EPSILON,
            node_count=REFERENCE_NODES,
            step_size=step_size,
            step_count=STEP_COUNT,
        )
        flow_comparisons = compare_particle_flow_node_counts(
            particles=frozen_particles,
            target=target,
            epsilon=EPSILON,
            node_counts=CANDIDATE_NODES,
            step_size=step_size,
            reference=reference_flow.vector_fields,
            step_count=STEP_COUNT,
        )
        flow_params = (
            f"{shared_params}, h={step_size}, {STEP_COUNT} Euler steps "
            f"(T={step_size * STEP_COUNT:g})"
        )
        print(f"=== particle flow | {flow_params} ===")
        print_table(flow_comparisons)

        label = str(step_size).replace(".", "p")
        flow_path = OUTPUT_DIR / f"gh_particle_flow_cos_h_{label}.png"
        plot_with_cosine(
            flow_comparisons,
            f"GH particle-flow field error vs {REFERENCE_NODES}-node reference\n{flow_params}",
            flow_path,
        )
        print(f"plot={flow_path}\n")


if __name__ == "__main__":
    main()
