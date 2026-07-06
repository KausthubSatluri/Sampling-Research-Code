from __future__ import annotations
from abc import ABC, abstractmethod
import math
import os
import sys
import time
import numpy as np
import torch
from torch.distributions import MultivariateNormal
import matplotlib.pyplot as plt

from dataclasses import dataclass, field, InitVar
from typing import Generic, TypeVar


SEED = 0

### PLOTTING SCAFFOLDING CODE ###################################################################################

# Every plot artifact an Experiment can write into its output_dir. Single source of
# truth for the orphan-plot cleanup below: mmd_over_time.png comes from
# Experiment._plot_metrics; the rest are the .png/.gif pairs written by flow_viz's
# View A/C/D renderers. A directory is only ever pruned if it contains one of these.
PLOT_ARTIFACTS = frozenset({
    "mmd_over_time.png",
    "flow_landscape_2d.png", "flow_landscape_2d.gif",
    "coord_morph.png", "coord_morph.gif",
})

# Every Experiment constructed this session registers here (see __post_init__).
# prune_orphan_plots -- opt-in, called explicitly (e.g. at the end of tests.py) --
# treats each registered experiment's output_dir as "active" and prunes any other
# directory holding orphaned plots -- i.e. plots from experiments no longer in
# tests.py. Registry-driven so the active set == the experiments actually defined.
_REGISTRY: list[Experiment] = []


def prune_orphan_plots(experiments: list[Experiment] | None = None) -> None:
    """Delete plot artifacts left behind by experiments no longer defined in the run.

    "Active" directories are the output_dirs of ``experiments`` (defaults to every
    Experiment constructed this session). Starting from the directory that contains the
    entry-point script (i.e. the folder holding tests.py), any directory that holds a
    PLOT_ARTIFACTS file but is *not* an active output_dir is an orphan: its known plot
    files are removed, and if it is a subdirectory that ends up empty it is removed too.
    The script's own directory is never removed -- only its loose plot files.
    """
    experiments = experiments if experiments is not None else _REGISTRY
    if not experiments:
        return

    # The root is the folder that holds the entry-point script (tests.py). Assumes the
    # run's CWD is Code/ so relative output_dirs like "Experiments" resolve underneath
    # it -- the same assumption tests.py's sys.path bootstrap already relies on.
    script = sys.argv[0] if sys.argv else ""
    if not script:  # interactive / no script -- nothing to anchor the scan to
        return
    root = os.path.realpath(os.path.dirname(os.path.abspath(script)))
    if not os.path.isdir(root):
        return

    active = {os.path.realpath(e.output_dir) for e in experiments}

    for dirpath, _dirnames, filenames in os.walk(root):
        rp = os.path.realpath(dirpath)
        if rp in active:  # a live experiment owns this directory -- leave it alone
            continue
        hits = [f for f in filenames if f in PLOT_ARTIFACTS]
        if not hits:  # only ever touch directories that actually hold known plots
            continue

        for name in hits:
            os.remove(os.path.join(dirpath, name))
            print(f"[prune] removed orphan plot {os.path.join(dirpath, name)}")

        # A pruned subdirectory that held nothing but plots is itself an orphan; remove
        # it. Never remove the root (it holds tests.py); leave dirs with leftover files.
        if rp != root:
            if not os.listdir(dirpath):
                os.rmdir(dirpath)
                print(f"[prune] removed empty orphan directory {dirpath}")
            else:
                print(f"[prune] kept {dirpath}: non-plot files remain")


### END PLOTTING SCAFFOLDING CODE ###################################################################################

@dataclass
class Experiment:
    target: Target
    initial: Initial
    steps: int
    step_size: float | list[float]
    metric: Metric
    sampler: Sampler # Algorithm used
    output_dir: str = "Experiments"  # figures/animations for this experiment land here
    # Axis scaling for mmd_over_time.png: "<yscale>-<xscale>", each "log" or "lin".
    scale: str = "lin-log"
    # Opt-in step-size warmup: use warmup_size for the first warmup_steps steps, then
    # step_size. Large early steps speed up mass transport on multimodal targets where
    # instability only bites near equilibrium (see Sampling/OPTIMIZATION_PLAN.md W4).
    warmup_size: float | None = None
    warmup_steps: int = 0

    # Derived in post init
    particle_count: int = field(init=False)
    dimension: int = field(init=False)
    flow_record: dict | None = field(default=None, init=False)

    def __post_init__(self):
        # Derive particle count and dimension from data
        self.particle_count = self.initial.count
        self.dimension = self.target.dimension

        # Ensure dimensions are same across initial and target
        assert self.dimension == self.initial.dimension, "dimensions don't match"

        # Ensure this experiment's output directory exists
        os.makedirs(self.output_dir, exist_ok=True)

        # Register as "active" so an explicit prune_orphan_plots call keeps this
        # experiment's output_dir and only cleans plots from experiments no longer defined.
        _REGISTRY.append(self)

    def optimize(self, step_size: float, device: str = "cpu", report: int = 1,
                 capture: bool = False, stop_below: float | None = None, patience: int = 5):
        """Run optimization with optional early stopping and per-step timing.

        stop_below: if not None, stops the run once the metric has stayed at or below
                    the threshold for `patience` consecutive reports (sustained convergence).
        patience: number of consecutive reports to wait before triggering early stopping.

        After optimization completes, self.step_times holds per-step sampler wall times
        (seconds) from this call, stored as a plain list of floats.
        """
        self.sampler.reset()  # stateful samplers (annealing clocks) start fresh per run
        X = self.initial.sample(device)

        # Optional thin-projection capture for the animation: coords 0 & 1 of every
        # particle each step. Recorded every step regardless of `report` -- the
        # animation needs one frame per step.
        def snap(t):
            return t.detach().cpu().numpy().copy()
        c0: list[np.ndarray] = []
        c1: list[np.ndarray] = []
        if capture:
            c0.append(snap(X[:, 0]))
            c1.append(snap(X[:, 1]))

        recorded_steps = []
        metric_history = []
        step_times = []
        for step in range(self.steps):
            h = self.warmup_size if (self.warmup_size is not None
                                     and step < self.warmup_steps) else step_size
            t0 = time.perf_counter()
            X = self.sampler.step(X, self.target, h, device)
            step_times.append(time.perf_counter() - t0)
            if capture:
                c0.append(snap(X[:, 0]))
                c1.append(snap(X[:, 1]))
            if (step + 1) % report == 0:
                distance = self.metric.distance(X, device).item()
                recorded_steps.append(step + 1)
                metric_history.append(distance)
                # Early stopping: if the last `patience` entries are all <= stop_below, break
                if stop_below is not None and len(metric_history) >= patience:
                    if all(v <= stop_below for v in metric_history[-patience:]):
                        break

        self.step_times = step_times

        if capture:
            self.flow_record = {
                "c0": np.stack(c0),
                "c1": np.stack(c1),
            }

        return X, recorded_steps, metric_history

    def run(self, animate: bool = False, which: str = "all", device: str = "cpu",
            scale: str | None = None):
        print("Starting Run")
        # One seed for the whole run: the metric curves and the captured animation then
        # share a deterministic initial cloud, and the run is reproducible.
        torch.manual_seed(SEED)
        # step_size may be a single step size or several; normalize to a list to iterate
        sizes = self.step_size if isinstance(self.step_size, list) else [self.step_size]
        runs = []  # one (step_size, recorded_steps, metric_history) tuple per step_size
        for i, size in enumerate(sizes):
            # Capture the animation's projections on the first step_size only -- the views
            # consume a single run (matching the legacy run_record behaviour).
            X, recorded_steps, metric_history = self.optimize(
                size, device, capture=(animate and i == 0))
            runs.append((size, recorded_steps, metric_history))

        # The metric-over-time plot is always produced. `scale` overrides this
        # experiment's configured self.scale for this run only when passed.
        self._plot_metrics(runs, scale=self.scale if scale is None else scale)
        if animate:
            self.animate(which, device)

        return runs

    def _plot_metrics(self, runs, scale: str = "lin-log"):
        # Overlay the metric-to-target curve for each step_size against continuous time
        # (step x step_size), so different step sizes share a common time axis.
        #
        # `scale` is "<yscale>-<xscale>", each part "log" or "lin"; e.g. the default
        # "lin-log" is a linear metric (y) axis against a logarithmic time (x) axis.
        valid = {"log-log", "log-lin", "lin-log", "lin-lin"}
        if scale not in valid:
            raise ValueError(f"unknown scale {scale!r}; choose from {sorted(valid)}")
        yscale, xscale = scale.split("-")

        fig, ax = plt.subplots(figsize=(8, 5))
        all_metrics = []
        for step_size, recorded_steps, metric_history in runs:
            steps_arr = np.array(recorded_steps)
            if self.warmup_size is not None and self.warmup_steps > 0:
                # Flow time under warmup: warmup_size for the first warmup_steps
                # steps, step_size after — keeps the time axis honest.
                time_axis = (self.warmup_size * np.minimum(steps_arr, self.warmup_steps)
                             + step_size * np.maximum(steps_arr - self.warmup_steps, 0))
            else:
                time_axis = steps_arr * step_size
            start, end = metric_history[0], metric_history[-1]
            label = f"step_size = {step_size} (start {start:.2e}, end {end:.2e})"
            line, = ax.plot(time_axis, metric_history, linewidth=1.2, label=label)
            # Mark the first/last points so the start/end values are also visible on the curve itself.
            ax.scatter([time_axis[0], time_axis[-1]], [start, end], color=line.get_color(), s=15, zorder=3)
            all_metrics.extend(metric_history)

        ax.set_xlabel("Time (step x step_size)")
        ax.set_ylabel("Metric to target")
        ax.set_title("Convergence: metric to target over time")
        ax.grid(True, alpha=0.3)
        ax.legend()
        # step_sizes can span several orders of magnitude in time, hence log is common
        ax.set_xscale("log" if xscale == "log" else "linear")
        ax.set_yscale("log" if yscale == "log" else "linear")

        # Y-axis: padded max, strict min at 0. The floor at 0 only applies to a linear
        # axis (a log axis cannot include 0, and the MMD can dip slightly negative from
        # fp error near convergence), so for log-y we leave the bottom to autoscale.
        if all_metrics:
            ymax = max(all_metrics)
            pad = 0.05 * abs(ymax) if ymax != 0 else 0.05
            if yscale == "lin":
                ax.set_ylim(bottom=0, top=ymax + pad)
            else:
                ax.set_ylim(top=ymax + pad)

        fig.tight_layout()
        # Filename is one of PLOT_ARTIFACTS -- keep that set in sync if this changes.
        fig.savefig(os.path.join(self.output_dir, "mmd_over_time.png"), dpi=150)
        plt.close(fig)

    def animate(self, which: str = "all", device: str = "cpu"):
        # Per-experiment animation entry point. The heavy A/C rendering lives in flow_viz,
        # which is Experiment-driven and writes into self.output_dir. Imported lazily so a
        # run without animation never pays the matplotlib import cost.
        from . import flow_viz
        flow_viz.render_all(self, which=which, device=device, record=self.flow_record)

@dataclass
class Sampler(ABC):
    @abstractmethod
    def step(self, X: torch.Tensor, target: Target, step_size: float, device: str = "cpu") -> torch.Tensor:
        pass

    def reset(self) -> None:
        # Called at the start of each optimize() run so stateful samplers (e.g. an
        # annealing schedule's clock) start fresh; stateless samplers ignore it.
        pass

@dataclass
class ULA(Sampler):
    def step(self, X: torch.Tensor, target: Target, step_size: float, device: str = "cpu") -> torch.Tensor:
        # One unadjusted Langevin step: X <- X - step_size * grad U(X) + sqrt(2 step_size) * noise
        noise = torch.randn_like(X)
        drift = step_size * target.gradient(X, device)
        diffusion = torch.sqrt(torch.tensor(2 * step_size, device=device)) * noise
        return X - drift + diffusion
@dataclass
class Blob(Sampler):
    epsilon: float

    def step(self, X: torch.Tensor, target: Target, step_size: float, device: str = "cpu") -> torch.Tensor:
        N, _ = X.shape
        X = X.to(device)

        drift = step_size * target.gradient(X, device)

        sq_dists = torch.cdist(X, X) ** 2
        K = torch.exp(-sq_dists / (2*self.epsilon))
        inv_rho = N / K.sum(1)
        coeff = K * (inv_rho[:, None] + inv_rho[None, :])
        sums = coeff.sum(1)
        interaction = (step_size/(N*self.epsilon)) * (sums[:, None]*X - coeff @ X)
        return X - drift + interaction

@dataclass
class MollMetric(Sampler):
    epsilon: float      # mollifier variance (same convention as Blob)
    n_samples: int = 1  # MC samples for the outer convolution
    # Opt-in epsilon annealing (mollmetric.md section 7): start the mollifier variance
    # at epsilon_start and decay it geometrically to epsilon over the first anneal_time
    # units of flow time (accumulated step_size). A wide early kernel couples distant
    # modes, speeding up mass transport on multimodal targets. None disables annealing,
    # recovering the fixed-epsilon flow exactly.
    epsilon_start: float | None = None
    anneal_time: float = 0.0
    _flow_time: float = field(default=0.0, init=False)

    def __post_init__(self):
        if self.epsilon_start is not None and self.epsilon_start <= 0:
            raise ValueError(f"epsilon_start must be positive, got {self.epsilon_start!r}")

    def reset(self) -> None:
        self._flow_time = 0.0

    def _current_epsilon(self) -> float:
        if self.epsilon_start is None or self.anneal_time <= 0:
            return self.epsilon
        frac = max(0.0, 1.0 - self._flow_time / self.anneal_time)
        return self.epsilon * (self.epsilon_start / self.epsilon) ** frac

    def _u(self, Y: torch.Tensor, X: torch.Tensor, G: torch.Tensor,
           epsilon: float | None = None) -> torch.Tensor:
        # Inner field u(y) = -[grad(phi*rho) + phi*(gradU rho)] / (phi*rho)
        # The softmax weights sum to 1, so sum_j w_j (y - x_j) = y - w @ X and the
        # N^2 x d diff tensor is never materialized (mollmetric.md section 3).
        eps = self.epsilon if epsilon is None else epsilon
        w = torch.softmax(-torch.cdist(Y, X).pow(2) / (2 * eps), dim=1)
        grad_log_rho = -(Y - w @ X) / eps
        return -(grad_log_rho + w @ G)

    def step(self, X: torch.Tensor, target: Target, step_size: float, device: str = "cpu") -> torch.Tensor:
        X = X.to(device)
        G = target.gradient(X, device)
        eps = self._current_epsilon()
        sigma = math.sqrt(eps)

        v = torch.zeros_like(X)
        for _ in range(self.n_samples):
            v += self._u(X + sigma * torch.randn_like(X), X, G, eps)
        self._flow_time += step_size
        return X + step_size * v / self.n_samples

@dataclass
class Metric(ABC):

    @abstractmethod
    def distance(self, X: torch.Tensor, device: str = "cpu") -> torch.Tensor:
        pass

@dataclass
class GaussianMMD(Metric):
    target: GaussianTarget
    kernel: Kernel = field(init=False)
    bandwidth: InitVar[torch.Tensor | float | None] = None

    def __post_init__(self, bandwidth: torch.Tensor | float | None):
        self.kernel = Kernel(self.target.dimension, bandwidth=bandwidth)

    def distance(self, X: torch.Tensor, device: str = "cpu") -> torch.Tensor:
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
class GaussianMixtureMMD(Metric):
    target: GaussianMixtureTarget
    kernel: Kernel = field(init=False)
    bandwidth: InitVar[torch.Tensor | float | None] = None

    def __post_init__(self, bandwidth: torch.Tensor | float | None):
        self.kernel = Kernel(self.target.dimension, bandwidth=bandwidth)

    def distance(self, X: torch.Tensor, device: str = "cpu") -> torch.Tensor:
        N, d = X.shape
        S = self.kernel.var.to(device)
        mus = torch.stack(self.target.means).to(device)
        Sigmas = torch.stack(self.target.covs).to(device)
        w = torch.log_softmax(torch.log(self.target.weights.to(device)), dim=0).exp()
        K = mus.shape[0]

        def slogdet(cov):
            return torch.linalg.slogdet(cov)[1]

        ldS = slogdet(S)

        quadA = self.kernel.sq_mahalanobis(X, X, S, device)
        A = torch.exp(-quadA / 2).sum() / (N ** 2)

        B = X.new_zeros(())
        for c in range(K):
            cov = S + Sigmas[c]
            prefactor = torch.exp(0.5 * (ldS - slogdet(cov)))
            quad = self.kernel.sq_mahalanobis(X, mus[c], cov, device)
            B = B + w[c] * prefactor * torch.exp(-quad / 2).sum() / N

        C = X.new_zeros(())
        for c in range(K):
            for cp in range(K):
                cov = S + Sigmas[c] + Sigmas[cp]
                prefactor = torch.exp(0.5 * (ldS - slogdet(cov)))
                quad = self.kernel.sq_mahalanobis(mus[c], mus[cp], cov, device)
                C = C + w[c] * w[cp] * prefactor * torch.exp(-quad / 2).sum()

        return A - 2 * B + C

@dataclass
class Target(ABC):
    dimension: int = field(init=False)  # derived from the data (e.g. mean.shape[0])

    @abstractmethod
    def potential(self, x, device: str = "cpu") -> torch.Tensor:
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
class GaussianMixtureTarget(Target):
    means: list[torch.Tensor]
    covs: list[torch.Tensor]
    weights: torch.Tensor

    def __post_init__(self):
        assert len(self.means) == len(self.covs) == len(self.weights), \
            "Mean/Variance/Weights quantities are inconsistent"
        self.dimension = self.means[0].shape[0]

    def _log_components(self, x, device: str = "cpu"):
        x = x.to(device)
        mu = torch.stack(self.means).to(device)
        L = torch.linalg.cholesky(torch.stack(self.covs).to(device))
        diff = x.unsqueeze(1) - mu.unsqueeze(0)
        prec = torch.cholesky_solve(diff.permute(1, 2, 0), L).permute(2, 0, 1)
        quad = (diff * prec).sum(-1)
        logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
        log_comp = -0.5 * (self.dimension * math.log(2 * math.pi) + logdet + quad)
        return log_comp, prec

    def potential(self, x: torch.Tensor, device: str = "cpu"):
        x = x.unsqueeze(0) if x.dim() == 1 else x
        x = x.to(device)
        log_comp, _ = self._log_components(x, device)
        logw = torch.log_softmax(torch.log(self.weights.to(device)), dim=0)
        U = -torch.logsumexp(logw + log_comp, dim=-1)
        return U

    def gradient(self, x: torch.Tensor, device: str = "cpu"):
        x = x.unsqueeze(0) if x.dim() == 1 else x
        x = x.to(device)
        log_comp, prec = self._log_components(x, device)
        logw = torch.log_softmax(torch.log(self.weights.to(device)), dim=0)
        r = torch.softmax(logw + log_comp, dim=-1)
        grad = (r.unsqueeze(-1) * prec).sum(1)
        return grad
            

@dataclass
class Initial(ABC):
    count: int
    dimension: int = field(init=False)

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

### Everything below is Claude generated but has been thoroughly vetted and looks correct ###
# --------------------------------------------------------------------------- factory


def _as_mean(value: torch.Tensor | float | int, dimension: int) -> torch.Tensor:
    # Scalar -> constant mean vector of shape (dimension,); a tensor passes through.
    if isinstance(value, torch.Tensor):
        return value
    return torch.full((dimension,), float(value))


def _as_cov(value: torch.Tensor | float | int, dimension: int) -> torch.Tensor:
    # Scalar -> isotropic covariance (value * I); a tensor passes through.
    if isinstance(value, torch.Tensor):
        return value
    return float(value) * torch.eye(dimension)


def _build_sampler(sampler: str | Sampler | None, epsilon: float, n_samples: int = 1) -> Sampler:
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
        return MollMetric(epsilon=epsilon, n_samples=n_samples)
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
) -> Experiment:
    # Shared tail of the factories: everything past the target/metric, which is the
    # only part that differs between the gaussian and mixture experiments.
    initials = {"lognormal": LogNormalInitial, "gaussian": GaussianInitial,
                "normal": GaussianInitial}
    try:
        Init = initials[initial.lower()]
    except KeyError:
        raise ValueError(f"unknown initial {initial!r}; choose from {sorted(initials)}")
    init = Init(count, _as_mean(initial_mean, dimension), _as_cov(initial_cov, dimension))

    return Experiment(target, init, steps, step_size, metric,
                      _build_sampler(sampler, epsilon, n_samples), output_dir=output_dir,
                      scale=scale, warmup_size=warmup_size, warmup_steps=warmup_steps)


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
) -> Experiment:
    d = dimension
    target = GaussianTarget(_as_mean(target_mean, d), _as_cov(target_cov, d))
    metric = GaussianMMD(target, bandwidth=bandwidth)
    return _make_experiment(target, metric, d, count=count, initial=initial,
                            initial_mean=initial_mean, initial_cov=initial_cov,
                            steps=steps, step_size=step_size, sampler=sampler,
                            epsilon=epsilon, n_samples=n_samples,
                            output_dir=output_dir, scale=scale,
                            warmup_size=warmup_size, warmup_steps=warmup_steps)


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
                            warmup_size=warmup_size, warmup_steps=warmup_steps)
