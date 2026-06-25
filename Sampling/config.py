from __future__ import annotations
from abc import ABC, abstractmethod
import math
import os
import sys
import numpy as np
import torch
from torch.distributions import MultivariateNormal
import matplotlib.pyplot as plt

from dataclasses import dataclass, field, InitVar
from typing import Generic, TypeVar

@dataclass
class Experiment:
    target: Target
    initial: Initial
    steps: int
    epsilon: float | list[float]
    metric: Metric
    sampler: Sampler # Algorithm used
    output_dir: str = "Experiments"  # figures/animations for this experiment land here

    # Derived in post init
    particle_count: int = field(init=False)
    dimension: int = field(init=False)

    def __post_init__(self):
        # Derive particle count and dimension from data
        self.particle_count = self.initial.count
        self.dimension = self.target.dimension

        # Ensure dimensions are same across initial and target
        assert(self.dimension == self.initial.dimension)

        # Ensure this experiment's output directory exists
        os.makedirs(self.output_dir, exist_ok=True)

    def optimize(self, epsilon: float, device: str = "cpu", report: int = 1):
        X = self.initial.sample(device)

        recorded_steps = []
        metric_history = []
        for step in range(self.steps):
            X = self.sampler.step(X, self.target, epsilon, device)
            if (step + 1) % report == 0:
                distance = self.metric.distance(X, device).item()
                recorded_steps.append(step + 1)
                metric_history.append(distance)

        return X, recorded_steps, metric_history

    def run(self, animate: bool = False, which: str = "all", device: str = "cpu"):
        print("Starting Run")
        # epsilon may be a single step size or several; normalize to a list to iterate
        eps = self.epsilon if isinstance(self.epsilon, list) else [self.epsilon]
        runs = []  # one (epsilon, recorded_steps, metric_history) tuple per epsilon
        for ep in eps:
            X, recorded_steps, metric_history = self.optimize(ep, device)
            runs.append((ep, recorded_steps, metric_history))

        # The metric-over-time plot is always produced
        self._plot_metrics(runs)
        if animate:
            self.animate(which, device)

        return runs

    def _plot_metrics(self, runs, log_scale: bool = True):
        # Overlay the metric-to-target curve for each epsilon against continuous time
        # (step x epsilon), so different step sizes share a common time axis.
        fig, ax = plt.subplots(figsize=(8, 5))
        for epsilon, recorded_steps, metric_history in runs:
            time_axis = np.array(recorded_steps) * epsilon
            ax.plot(time_axis, metric_history, linewidth=1.2, label=f"epsilon = {epsilon}")

        ax.set_xlabel("Time (step x epsilon)")
        ax.set_ylabel("Metric to target")
        ax.set_title("Convergence: metric to target over time")
        ax.grid(True, alpha=0.3)
        ax.legend()
        if log_scale:
            ax.set_xscale("log")  # epsilons can span several orders of magnitude in time

        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "mmd_over_time.png"), dpi=150)
        plt.close(fig)

    def animate(self, which: str = "all", device: str = "cpu"):
        # Per-experiment animation entry point. The heavy A/C/D rendering lives in flow_viz,
        # which is Experiment-driven and writes into self.output_dir. Imported lazily so a
        # run without animation never pays the matplotlib/scipy import cost.
        from . import flow_viz
        flow_viz.render_all(self, which=which, device=device)

@dataclass
class Sampler(ABC):
    @abstractmethod
    def step(self, X: torch.Tensor, target: Target, epsilon: float, device: str = "cpu") -> torch.Tensor:
        pass

@dataclass
class ULA(Sampler):
    def step(self, X: torch.Tensor, target: Target, epsilon: float, device: str = "cpu") -> torch.Tensor:
        # One unadjusted Langevin step: X <- X - epsilon * grad U(X) + sqrt(2 epsilon) * noise
        noise = torch.randn_like(X)
        drift = epsilon * target.gradient(X, device)
        diffusion = torch.sqrt(torch.tensor(2 * epsilon, device=device)) * noise
        return X - drift + diffusion

@dataclass
class Metric(ABC):
    target: Target

    @abstractmethod
    def distance(self, X: torch.Tensor, device: str = "cpu") -> torch.Tensor:
        pass

@dataclass
class GaussianMMD(Metric):
    kernel: Kernel = field(init=False)
    bandwidth: InitVar[torch.Tensor | float | None] = None

    def __post_init__(self, bandwidth: torch.Tensor | float | None):
        # Build the (unnormalized Gaussian) kernel from the target's dimension.
        # bandwidth=None -> Kernel's default (10 * dimension); a scalar or (d, d)
        # tensor is forwarded to Kernel as-is.
        self.kernel = Kernel(self.target.dimension, bandwidth=bandwidth)

    def distance(self, X: torch.Tensor, device: str = "cpu") -> torch.Tensor:
        # Closed-form MMD^2 to the Gaussian target (unnormalized Gaussian kernel)
        N, d = X.shape
        S = self.kernel.var.to(device)
        target_mean = self.target.mean.to(device)
        target_var = self.target.cov_matrix.to(device)

        def slogdet(cov):
            return torch.linalg.slogdet(cov)[1]

        ldS = slogdet(S)
        cov1 = S
        cov2 = S + target_var
        cov3 = S + 2 * target_var

        quad1 = self.kernel.sq_mahalanobis(X, X, cov1, device)
        t1 = torch.exp(0.5 * (ldS - slogdet(cov1)) - quad1 / 2).sum() / (N ** 2)

        quad2 = self.kernel.sq_mahalanobis(X, target_mean, cov2, device)
        t2 = 2 * torch.exp(0.5 * (ldS - slogdet(cov2)) - quad2 / 2).sum() / N

        quad3 = 0  # provably zero but explicit calc yields fp error (>0)
        t3 = torch.exp(0.5 * (ldS - slogdet(cov3)) - quad3 / 2).sum()

        return t1 - t2 + t3

@dataclass
class Target(ABC):
    dimension: int = field(init=False)  # derived from the data (e.g. mean.shape[0])

    @abstractmethod
    def potential(self, x, device: str = "cpu"):
        pass

    @abstractmethod
    def gradient(self, x, device: str = "cpu") -> torch.Tensor:
        pass

@dataclass
class GaussianTarget(Target):
    mean: torch.Tensor
    cov_matrix: torch.Tensor

    def __post_init__(self):
        if self.cov_matrix.dim() < 2:
            self.cov_matrix = self.cov_matrix.reshape(1, 1)
        self.dimension = self.mean.shape[0]

    def potential(self, x: torch.Tensor, device: str = "cpu"):
        diff = x - self.mean.to(device)
        cov_inv = torch.linalg.inv(self.cov_matrix.to(device))
        return 0.5 * diff @ cov_inv @ diff

    def gradient(self, x: torch.Tensor, device: str = "cpu") -> torch.Tensor:
        return torch.linalg.solve(self.cov_matrix.to(device), (x - self.mean.to(device)).T).T

@dataclass
class Initial(ABC):
    count: int
    dimension: int = field(init=False)  # derived from the data (e.g. mean.shape[0])

    @abstractmethod
    def sample(self, device: str = "cpu") -> torch.Tensor:
        pass

@dataclass
class GaussianInitial(Initial):
    mean: torch.Tensor
    cov_matrix: torch.Tensor

    def __post_init__(self):
        if self.cov_matrix.dim() < 2:
            self.cov_matrix = self.cov_matrix.reshape(1, 1)
        self.dimension = self.mean.shape[0]

    def sample(self, device: str = "cpu"):
        dist = MultivariateNormal(self.mean.to(device), self.cov_matrix.to(device))
        return dist.sample((self.count,))

@dataclass
class LogNormalInitial(Initial):
    mean: torch.Tensor
    cov_matrix: torch.Tensor

    def __post_init__(self):
        if self.cov_matrix.dim() < 2:
            self.cov_matrix = self.cov_matrix.reshape(1, 1)
        self.dimension = self.mean.shape[0]

    def sample(self, device: str = "cpu"):
        dist = MultivariateNormal(self.mean.to(device), self.cov_matrix.to(device))
        return torch.exp(dist.sample((self.count,)))


@dataclass
class Kernel:
    dimension: int
    var: torch.Tensor = field(init=False)
    bandwidth: InitVar[torch.Tensor | float | None] = None

    def __post_init__(self, bandwidth: torch.Tensor | float | None):
        if bandwidth is None:
            bandwidth = 10 * self.dimension
        if not (isinstance(bandwidth, torch.Tensor) and bandwidth.ndim == 2):
            bandwidth = bandwidth * torch.eye(self.dimension)
        self.var = bandwidth

    def sq_mahalanobis(self, A: torch.Tensor, B: torch.Tensor, var: torch.Tensor | None = None, device: str = "cpu"):
        # Pairwise squared Mahalanobis distances bw A & B w/ metric var
        var = self.var if var is None else var
        var = var.to(device)
        if var.dim() < 2:
            var = var.reshape(1, 1)
        A = A.reshape(-1, A.shape[-1])
        B = B.reshape(-1, B.shape[-1])
        AV = torch.linalg.solve(var, A.T).T
        BV = torch.linalg.solve(var, B.T).T
        cross = AV @ B.T
        diagA = (AV * A).sum(-1)
        diagB = (BV * B).sum(-1)
        return diagA.unsqueeze(1) + diagB.unsqueeze(0) - 2 * cross

    def evaluate(self, A: torch.Tensor, B: torch.Tensor, device: str = "cpu"):
        # Unnormalized Gaussian kernel
        return torch.exp(-self.sq_mahalanobis(A, B, device=device) / 2)

### Everything below is Claude generated to streamline the process of running experiments ###
# --------------------------------------------------------------------------- factory


def _as_mean(value: torch.Tensor | float, dimension: int) -> torch.Tensor:
    # Scalar -> constant mean vector of shape (dimension,); a tensor passes through.
    if isinstance(value, torch.Tensor):
        return value
    return torch.full((dimension,), float(value))


def _as_cov(value: torch.Tensor | float, dimension: int) -> torch.Tensor:
    # Scalar -> isotropic covariance (value * I); a tensor passes through.
    if isinstance(value, torch.Tensor):
        return value
    return float(value) * torch.eye(dimension)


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
    epsilon: float | list[float] = 1.0,
    bandwidth: torch.Tensor | float | None = None,
    sampler: Sampler | None = None,
    output_dir: str = "Experiments",
) -> Experiment:
    """Build a full Gaussian-target / Gaussian-MMD experiment from scalars.

    `dimension` is the single size knob. The mean/cov arguments may be scalars
    (expanded to a constant vector / isotropic matrix) or tensors (used as-is).
    Tensors are built on CPU and moved to the device inside Experiment.run(device=...).
    """
    d = dimension
    target = GaussianTarget(_as_mean(target_mean, d), _as_cov(target_cov, d))

    initials = {"lognormal": LogNormalInitial, "gaussian": GaussianInitial,
                "normal": GaussianInitial}
    try:
        Init = initials[initial.lower()]
    except KeyError:
        raise ValueError(f"unknown initial {initial!r}; choose from {sorted(initials)}")
    init = Init(count, _as_mean(initial_mean, d), _as_cov(initial_cov, d))

    metric = GaussianMMD(target, bandwidth=bandwidth)
    return Experiment(target, init, steps, epsilon, metric,
                      sampler or ULA(), output_dir=output_dir)
