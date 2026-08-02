from __future__ import annotations

import torch

from .targets import Target, GaussianTarget, GaussianMixtureTarget
from .initials import GaussianInitial, LogNormalInitial
from .metrics import Metric, GaussianMMD, GaussianMixtureMMD
from .samplers import Sampler, ULA, Blob, MollMetric
from .integrators import (Integrator, MonteCarloIntegrator, GaussHermiteIntegrator,
                          SobolIntegrator, AutoIntegrator)
from .experiment import Experiment


def _as_mean(value: torch.Tensor | float | int, dimension: int) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    return torch.full((dimension,), float(value))


def _as_cov(value: torch.Tensor | float | int, dimension: int) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    return float(value) * torch.eye(dimension)


def _build_integrator(integrator: str | Integrator | None, n_samples: int) -> Integrator | None:
    # n_samples is total draws for MC and points per dimension for GH/Sobol/Auto.
    if integrator is None or isinstance(integrator, Integrator):
        return integrator
    name = integrator.lower()
    if name in ("mc", "montecarlo", "monte-carlo"):
        return MonteCarloIntegrator(n_samples=n_samples)
    if name in ("gh", "gausshermite", "gauss-hermite"):
        return GaussHermiteIntegrator(n_nodes=n_samples)
    if name in ("sobol", "qmc"):
        return SobolIntegrator(n_samples=n_samples)
    if name in ("auto", "automatic"):
        return AutoIntegrator(n_samples=n_samples)
    raise ValueError(
        f"unknown integrator {integrator!r}; choose from 'mc', 'gh', 'sobol', 'auto'"
    )


def _build_sampler(sampler: str | Sampler | None, epsilon: float, n_samples: int = 1,
                   integrator: str | Integrator | None = None,
                   outer_convolution: bool = True) -> Sampler:
    if sampler is None:
        return ULA()
    if isinstance(sampler, Sampler):
        return sampler
    name = sampler.lower()
    if name == "ula":
        return ULA()
    if name == "blob":
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive for a blob sampler, got {epsilon!r}")
        return Blob(epsilon=epsilon)
    if name == "mollmetric":
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive for a mollmetric sampler, got {epsilon!r}")
        if n_samples < 1:
            raise ValueError(f"n_samples must be at least 1 for a mollmetric sampler, got {n_samples!r}")
        return MollMetric(epsilon=epsilon, n_samples=n_samples,
                          integrator=_build_integrator(integrator, n_samples),
                          outer_convolution=outer_convolution)
    raise ValueError(f"unknown sampler {sampler!r}; choose from 'ula', 'blob', 'mollmetric'")


def _make_experiment(
    target: Target,
    metric: Metric,
    dimension: int,
    *,
    count: int,
    initial: str,
    initial_mean: torch.Tensor | float,
    initial_cov: torch.Tensor | float,
    steps: int,
    step_size: float | list[float],
    sampler: str | Sampler | None,
    epsilon: float,
    n_samples: int,
    output_dir: str,
    scale: str,
    warmup_size: float | None = None,
    warmup_steps: int = 0,
    integrator: str | Integrator | None = None,
    outer_convolution: bool = True,
) -> Experiment:
    initials = {"lognormal": LogNormalInitial, "gaussian": GaussianInitial,
                "normal": GaussianInitial}
    try:
        Init = initials[initial.lower()]
    except KeyError:
        raise ValueError(f"unknown initial {initial!r}; choose from {sorted(initials)}")
    init = Init(count, _as_mean(initial_mean, dimension), _as_cov(initial_cov, dimension))

    return Experiment(target, init, steps, step_size, metric,
                      _build_sampler(sampler, epsilon, n_samples, integrator,
                                     outer_convolution),
                      output_dir=output_dir, scale=scale,
                      warmup_size=warmup_size, warmup_steps=warmup_steps)


def gaussian_experiment(
    dimension: int,
    *,
    target_mean: torch.Tensor | float = 0.0,
    target_cov: torch.Tensor | float = 1.0,
    count: int = 1000,
    initial: str = "lognormal",
    initial_mean: torch.Tensor | float = 0.0,
    initial_cov: torch.Tensor | float = 1.0,
    steps: int = 100,
    step_size: float | list[float] = 1.0,
    bandwidth: torch.Tensor | float | None = None,
    sampler: str | Sampler | None = None,
    epsilon: float = 1.0,
    n_samples: int = 1,
    output_dir: str = "Experiments",
    scale: str = "lin-log",
    warmup_size: float | None = None,
    warmup_steps: int = 0,
    integrator: str | Integrator | None = None,
    outer_convolution: bool = True,
) -> Experiment:
    d = dimension
    target = GaussianTarget(_as_mean(target_mean, d), _as_cov(target_cov, d))
    metric = GaussianMMD(target, bandwidth=bandwidth)
    return _make_experiment(target, metric, d, count=count, initial=initial,
                            initial_mean=initial_mean, initial_cov=initial_cov,
                            steps=steps, step_size=step_size, sampler=sampler,
                            epsilon=epsilon, n_samples=n_samples,
                            output_dir=output_dir, scale=scale,
                            warmup_size=warmup_size, warmup_steps=warmup_steps,
                            integrator=integrator,
                            outer_convolution=outer_convolution)


def mixture_experiment(
    dimension: int,
    *,
    means: list[torch.Tensor | float],
    covs: list[torch.Tensor | float],
    weights: torch.Tensor | list[float | int],
    count: int = 1000,
    initial: str = "lognormal",
    initial_mean: torch.Tensor | float = 0.0,
    initial_cov: torch.Tensor | float = 1.0,
    steps: int = 100,
    step_size: float | list[float] = 1.0,
    bandwidth: torch.Tensor | float | None = None,
    sampler: str | Sampler | None = None,
    epsilon: float = 1.0,
    n_samples: int = 1,
    output_dir: str = "Experiments",
    scale: str = "lin-log",
    warmup_size: float | None = None,
    warmup_steps: int = 0,
    integrator: str | Integrator | None = None,
    outer_convolution: bool = True,
) -> Experiment:
    d = dimension
    comp_means = [_as_mean(m, d) for m in means]
    comp_covs = [_as_cov(c, d) for c in covs]
    w = weights if isinstance(weights, torch.Tensor) \
        else torch.tensor([float(x) for x in weights])
    target = GaussianMixtureTarget(comp_means, comp_covs, w)
    metric = GaussianMixtureMMD(target, bandwidth=bandwidth)
    return _make_experiment(target, metric, d, count=count, initial=initial,
                            initial_mean=initial_mean, initial_cov=initial_cov,
                            steps=steps, step_size=step_size, sampler=sampler,
                            epsilon=epsilon, n_samples=n_samples,
                            output_dir=output_dir, scale=scale,
                            warmup_size=warmup_size, warmup_steps=warmup_steps,
                            integrator=integrator,
                            outer_convolution=outer_convolution)
