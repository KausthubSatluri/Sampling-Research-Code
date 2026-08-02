"""Small Gauss-Hermite benchmark for the MollMetric vector field."""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch

sys.path.append(str(Path(__file__).parent.parent))

from Sampling.initials import Initial, LogNormalInitial  # noqa: E402
from Sampling.integrators import GaussHermiteIntegrator  # noqa: E402
from Sampling.samplers import MollMetric  # noqa: E402
from Sampling.targets import GaussianTarget, Target  # noqa: E402


@dataclass(frozen=True)
class GHQuadratureCase:
    """Fixed inputs for one future Gauss-Hermite vector-field test."""

    node_count: int
    particle_state: torch.Tensor
    query_points: torch.Tensor
    target: Target
    epsilon: float
    seed: int


@dataclass(frozen=True)
class VectorFieldMetrics:
    """Similarity statistics for a candidate field against a reference field."""

    absolute_error: float
    relative_error: float
    median_error: float
    median_relative_error: float
    root_mean_square_error: float
    p95_error: float
    maximum_error: float
    cosine_similarity: float
    query_count: int


@dataclass(frozen=True)
class ReferenceSearchStep:
    node_count: int
    comparison: VectorFieldMetrics


@dataclass(frozen=True)
class ReferenceVectorField:
    values: torch.Tensor
    node_count: int
    converged: bool
    history: tuple[ReferenceSearchStep, ...]


@dataclass(frozen=True)
class ParticleFlowTrajectory:
    """Vector fields observed along an explicit-Euler particle flow."""

    vector_fields: torch.Tensor
    final_particles: torch.Tensor


@dataclass(frozen=True)
class ReferenceParticleFlow:
    """Highest-order particle flow selected by a bounded convergence search."""

    trajectory: ParticleFlowTrajectory
    node_count: int
    converged: bool
    history: tuple[ReferenceSearchStep, ...]


def vector_field_metrics(
    candidate: torch.Tensor,
    reference: torch.Tensor,
) -> VectorFieldMetrics:
    """Compare fields shaped ``(..., dimension)`` using pointwise Euclidean errors."""
    if candidate.shape != reference.shape:
        raise ValueError(
            f"candidate and reference must have the same shape, got "
            f"{candidate.shape} and {reference.shape}"
        )
    if candidate.numel() == 0:
        raise ValueError("vector fields must not be empty")
    if not candidate.is_floating_point() or not reference.is_floating_point():
        raise TypeError("vector fields must use floating-point tensors")
    if not torch.isfinite(candidate).all() or not torch.isfinite(reference).all():
        raise ValueError("vector fields must contain only finite values")

    candidate = candidate.to(dtype=torch.float64, device=reference.device)
    reference = reference.to(dtype=torch.float64)
    difference = candidate - reference
    pointwise_errors = torch.linalg.vector_norm(difference, dim=-1)
    reference_magnitudes = torch.linalg.vector_norm(reference, dim=-1)
    query_count = pointwise_errors.numel()
    scale = torch.maximum(
        reference_magnitudes.median(),
        torch.ones((), dtype=reference.dtype, device=reference.device),
    )
    tolerance = max(torch.finfo(reference.dtype).eps, 1e-12) * scale.item()
    pointwise_relative_errors = pointwise_errors / reference_magnitudes.clamp_min(tolerance)
    relative_error = (
        torch.linalg.vector_norm(difference)
        / torch.linalg.vector_norm(reference).clamp_min(tolerance * query_count**0.5)
    )
    cosine_similarity = (
        torch.dot(candidate.reshape(-1), reference.reshape(-1))
        / (
            torch.linalg.vector_norm(candidate)
            * torch.linalg.vector_norm(reference)
        ).clamp_min(tolerance**2 * query_count)
    )

    return VectorFieldMetrics(
        absolute_error=pointwise_errors.mean().item(),
        relative_error=relative_error.item(),
        median_error=pointwise_errors.median().item(),
        median_relative_error=pointwise_relative_errors.median().item(),
        root_mean_square_error=difference.square().mean().sqrt().item(),
        p95_error=torch.quantile(pointwise_errors, 0.95).item(),
        maximum_error=pointwise_errors.max().item(),
        cosine_similarity=cosine_similarity.item(),
        query_count=query_count,
    )


def find_reference_vector_field(
    particles: torch.Tensor,
    target: Target,
    epsilon: float,
    threshold: float = 1e-4,
    starting_nodes: int = 2,
    node_step: int = 1,
    maximum_nodes: int = 10,
    device: str = "cpu",
) -> ReferenceVectorField:
    """Increase GH order until successive vector fields meet the relative threshold."""
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError(f"epsilon must be finite and positive, got {epsilon!r}")
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold!r}")
    if starting_nodes < 1:
        raise ValueError(f"starting_nodes must be at least 1, got {starting_nodes!r}")
    if node_step < 1:
        raise ValueError(f"node_step must be at least 1, got {node_step!r}")
    if maximum_nodes < starting_nodes + node_step:
        raise ValueError("maximum_nodes must allow at least two GH evaluations")
    if particles.ndim != 2 or particles.numel() == 0:
        raise ValueError("particles must be a nonempty (particle, dimension) tensor")
    if not particles.is_floating_point() or not torch.isfinite(particles).all():
        raise ValueError("particles must contain only finite floating-point values")

    def evaluate(node_count: int) -> torch.Tensor:
        sampler = MollMetric(
            epsilon=epsilon,
            integrator=GaussHermiteIntegrator(n_nodes=node_count),
        )
        return sampler.vector_field(particles, target, device=device)

    history: list[ReferenceSearchStep] = []
    with torch.no_grad():
        previous = evaluate(starting_nodes)
        previous_node_count = starting_nodes
        for node_count in range(starting_nodes + node_step, maximum_nodes + 1, node_step):
            current = evaluate(node_count)
            comparison = vector_field_metrics(current, previous)
            history.append(ReferenceSearchStep(node_count, comparison))
            if comparison.relative_error <= threshold:
                return ReferenceVectorField(
                    values=current.detach().clone(),
                    node_count=node_count,
                    converged=True,
                    history=tuple(history),
                )
            previous = current
            previous_node_count = node_count

    return ReferenceVectorField(
        values=previous.detach().clone(),
        node_count=previous_node_count,
        converged=False,
        history=tuple(history),
    )


def compare_gh_node_counts(
    particles: torch.Tensor,
    target: Target,
    epsilon: float,
    node_counts: list[int],
    reference: torch.Tensor,
    device: str = "cpu",
) -> list[tuple[int, VectorFieldMetrics]]:
    """Compare GH fields on one frozen particle state with a fixed reference."""
    comparisons: list[tuple[int, VectorFieldMetrics]] = []
    with torch.no_grad():
        for node_count in node_counts:
            sampler = MollMetric(
                epsilon=epsilon,
                integrator=GaussHermiteIntegrator(n_nodes=node_count),
            )
            candidate = sampler.vector_field(particles, target, device=device)
            comparisons.append(
                (node_count, vector_field_metrics(candidate, reference))
            )
    return comparisons


def particle_flow_vector_fields(
    particles: torch.Tensor,
    target: Target,
    epsilon: float,
    node_count: int,
    step_size: float,
    step_count: int = 10,
    device: str = "cpu",
) -> ParticleFlowTrajectory:
    """Run explicit Euler and return all pre-update fields plus final particles."""
    if particles.ndim != 2 or particles.numel() == 0:
        raise ValueError("particles must be a nonempty (particle, dimension) tensor")
    if not particles.is_floating_point() or not torch.isfinite(particles).all():
        raise ValueError("particles must contain only finite floating-point values")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError(f"epsilon must be finite and positive, got {epsilon!r}")
    if node_count < 1:
        raise ValueError(f"node_count must be at least 1, got {node_count!r}")
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError(f"step_size must be finite and positive, got {step_size!r}")
    if step_count < 1:
        raise ValueError(f"step_count must be at least 1, got {step_count!r}")

    sampler = MollMetric(
        epsilon=epsilon,
        integrator=GaussHermiteIntegrator(n_nodes=node_count),
    )
    current_particles = particles.detach().clone().to(device)
    vector_fields: list[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(step_count):
            field = sampler.vector_field(current_particles, target, device=device)
            vector_fields.append(field.detach().clone())
            current_particles = current_particles + step_size * field

    return ParticleFlowTrajectory(
        vector_fields=torch.stack(vector_fields),
        final_particles=current_particles.detach().clone(),
    )


def find_reference_particle_flow(
    particles: torch.Tensor,
    target: Target,
    epsilon: float,
    step_size: float,
    threshold: float = 1e-4,
    step_count: int = 10,
    starting_nodes: int = 1,
    node_step: int = 1,
    maximum_nodes: int = 50,
    device: str = "cpu",
) -> ReferenceParticleFlow:
    """Increase GH order until successive particle-flow field histories agree."""
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"threshold must be finite and positive, got {threshold!r}")
    if starting_nodes < 1:
        raise ValueError(f"starting_nodes must be at least 1, got {starting_nodes!r}")
    if node_step < 1:
        raise ValueError(f"node_step must be at least 1, got {node_step!r}")
    if maximum_nodes < starting_nodes + node_step:
        raise ValueError("maximum_nodes must allow at least two GH evaluations")

    def evaluate(node_count: int) -> ParticleFlowTrajectory:
        return particle_flow_vector_fields(
            particles=particles,
            target=target,
            epsilon=epsilon,
            node_count=node_count,
            step_size=step_size,
            step_count=step_count,
            device=device,
        )

    history: list[ReferenceSearchStep] = []
    previous = evaluate(starting_nodes)
    previous_node_count = starting_nodes
    for node_count in range(starting_nodes + node_step, maximum_nodes + 1, node_step):
        current = evaluate(node_count)
        comparison = vector_field_metrics(
            current.vector_fields,
            previous.vector_fields,
        )
        history.append(ReferenceSearchStep(node_count, comparison))
        if comparison.relative_error <= threshold:
            return ReferenceParticleFlow(
                trajectory=current,
                node_count=node_count,
                converged=True,
                history=tuple(history),
            )
        previous = current
        previous_node_count = node_count

    return ReferenceParticleFlow(
        trajectory=previous,
        node_count=previous_node_count,
        converged=False,
        history=tuple(history),
    )


def compare_particle_flow_node_counts(
    particles: torch.Tensor,
    target: Target,
    epsilon: float,
    node_counts: list[int],
    step_size: float,
    reference: torch.Tensor,
    step_count: int = 10,
    device: str = "cpu",
) -> list[tuple[int, VectorFieldMetrics]]:
    """Compare complete particle-flow field histories with a fixed reference."""
    comparisons: list[tuple[int, VectorFieldMetrics]] = []
    for node_count in node_counts:
        candidate = particle_flow_vector_fields(
            particles=particles,
            target=target,
            epsilon=epsilon,
            node_count=node_count,
            step_size=step_size,
            step_count=step_count,
            device=device,
        )
        comparisons.append(
            (
                node_count,
                vector_field_metrics(candidate.vector_fields, reference),
            )
        )
    return comparisons


def plot_gh_comparisons(
    comparisons: list[tuple[int, VectorFieldMetrics]],
    reference_node_count: int,
    output_path: Path,
    context_label: str | None = None,
) -> None:
    """Plot absolute and relative errors against a fixed GH reference field."""
    if not comparisons:
        raise ValueError("comparisons must not be empty")

    nodes = [node_count for node_count, _ in comparisons]
    metrics = [metric for _, metric in comparisons]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    axes[0].plot(nodes, [m.absolute_error for m in metrics], marker="o", label="Mean absolute")
    axes[0].plot(nodes, [m.median_error for m in metrics], marker="o", label="Median absolute")
    axes[0].plot(nodes, [m.p95_error for m in metrics], marker="o", label="P95 absolute")
    axes[0].set_title("Absolute error statistics")

    axes[1].plot(nodes, [m.relative_error for m in metrics], marker="o", label="Global relative")
    axes[1].plot(
        nodes,
        [m.median_relative_error for m in metrics],
        marker="o",
        label="Median relative",
    )
    axes[1].set_title("Relative error statistics")

    for axis in axes:
        axis.set_yscale("symlog", linthresh=1e-12)
        axis.set_xlabel("Nodes per dimension")
        axis.set_ylabel("Error")
        axis.set_xticks(nodes)
        axis.grid(True, which="both", alpha=0.3)
        axis.legend()

    title = f"Gauss-Hermite vector-field error relative to {reference_node_count} nodes"
    if context_label is not None:
        title = f"{title} ({context_label})"
    figure.suptitle(title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def build_fixed_cases(
    initial: Initial,
    target: Target,
    node_counts: list[int],
    epsilon: float,
    seed: int,
    state_count: int = 4,
    query_count: int = 512,
) -> list[GHQuadratureCase]:
    """Build reproducible particle states and query points without evaluating them."""
    cases: list[GHQuadratureCase] = []
    for state_index in range(state_count):
        state_seed = seed + state_index
        with torch.random.fork_rng():
            torch.manual_seed(state_seed)
            particles = initial.sample()

        lower = particles.amin(dim=0)
        upper = particles.amax(dim=0)
        query_engine = torch.quasirandom.SobolEngine(
            dimension=initial.dimension,
            scramble=True,
            seed=state_seed,
        )
        query_points = lower + (upper - lower) * query_engine.draw(query_count)

        for node_count in node_counts:
            cases.append(
                GHQuadratureCase(
                    node_count=node_count,
                    particle_state=particles.clone(),
                    query_points=query_points.clone(),
                    target=target,
                    epsilon=epsilon,
                    seed=state_seed,
                )
            )
    return cases


def benchmark_gh(
    initial: Initial,
    target: Target,
    node_counts: list[int],
    epsilon: float,
    seed: int,
) -> None:
    """Evaluate the MollMetric vector field for each GH node count."""
    torch.manual_seed(seed)
    particles = initial.sample()

    for node_count in node_counts:
        sampler = MollMetric(
            epsilon=epsilon,
            integrator=GaussHermiteIntegrator(n_nodes=node_count),
        )
        start = time.perf_counter()
        vector_field = sampler.vector_field(particles, target)
        elapsed = time.perf_counter() - start
        total_nodes = node_count ** particles.shape[1]
        print(
            f"nodes_per_dimension={node_count} total_nodes={total_nodes} "
            f"seconds={elapsed:.6f} vector_norm={vector_field.norm().item():.6f}"
        )


if __name__ == "__main__":
    dimension = 2
    epsilon = 0.5
    seed = 0
    step_count = 10
    initial = LogNormalInitial(
        count=1_000,
        mean=torch.zeros(dimension),
        cov_matrix=torch.eye(dimension),
    )
    target = GaussianTarget(
        mean=torch.zeros(dimension),
        cov_matrix=torch.eye(dimension),
    )
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        frozen_particles = initial.sample()

    reference_node_count = 35
    for step_size in (0.01, 0.1):
        reference = particle_flow_vector_fields(
            particles=frozen_particles,
            target=target,
            epsilon=epsilon,
            node_count=reference_node_count,
            step_size=step_size,
            step_count=step_count,
        )
        comparisons = compare_particle_flow_node_counts(
            particles=frozen_particles,
            target=target,
            epsilon=epsilon,
            node_counts=list(range(1, 16)),
            step_size=step_size,
            reference=reference.vector_fields,
            step_count=step_count,
        )
        print(
            f"step_size={step_size} reference_nodes={reference_node_count}"
        )
        print(
            "nodes,absolute_error,relative_error,median_error,median_relative_error,"
            "rmse,p95_error,maximum_error,cosine_similarity"
        )
        for node_count, metrics in comparisons:
            print(
                f"{node_count},{metrics.absolute_error:.6e},"
                f"{metrics.relative_error:.6e},{metrics.median_error:.6e},"
                f"{metrics.median_relative_error:.6e},"
                f"{metrics.root_mean_square_error:.6e},{metrics.p95_error:.6e},"
                f"{metrics.maximum_error:.6e},{metrics.cosine_similarity:.9f}"
            )

        step_size_label = str(step_size).replace(".", "p")
        plot_path = (
            Path(__file__).parent
            / "results"
            / "legacy_particle_flow"
            / f"gh_particle_flow_h_{step_size_label}.png"
        )
        plot_gh_comparisons(
            comparisons,
            reference_node_count,
            plot_path,
            context_label=f"{step_count} steps, h={step_size}",
        )
        print(f"plot={plot_path}")
