"""Backwards-compatible re-export shim.

The library was split into per-concern modules; import from those directly in
new code. Existing `import Sampling.config as cfg` call sites keep working.
"""
from __future__ import annotations

from .targets import Target, GaussianTarget, GaussianMixtureTarget
from .initials import Initial, GaussianInitial, LogNormalInitial
from .metrics import Kernel, Metric, GaussianMMD, GaussianMixtureMMD
from .integrators import (Integrator, MonteCarloIntegrator, GaussHermiteIntegrator,
                          SobolIntegrator, AutoIntegrator, select_auto_integrator)
from .samplers import Sampler, ULA, Blob, MollMetric
from .experiment import Experiment, SEED, flow_time_axis
from .plotting import PLOT_ARTIFACTS, prune_orphan_plots
from .factories import (gaussian_experiment, mixture_experiment,
                        _as_mean, _as_cov, _build_integrator, _build_sampler,
                        _make_experiment)

__all__ = [
    "Target", "GaussianTarget", "GaussianMixtureTarget",
    "Initial", "GaussianInitial", "LogNormalInitial",
    "Kernel", "Metric", "GaussianMMD", "GaussianMixtureMMD",
    "Integrator", "MonteCarloIntegrator", "GaussHermiteIntegrator", "SobolIntegrator",
    "AutoIntegrator", "select_auto_integrator",
    "Sampler", "ULA", "Blob", "MollMetric",
    "Experiment", "SEED",
    "PLOT_ARTIFACTS", "prune_orphan_plots",
    "gaussian_experiment", "mixture_experiment",
]
