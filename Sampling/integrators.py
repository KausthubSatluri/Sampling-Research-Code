from __future__ import annotations
from abc import ABC, abstractmethod
import math
from dataclasses import dataclass, field

import numpy as np
import torch


# Largest dimension where replicated MollMetric benchmarks favor Gauss-Hermite.
AUTO_GH_MAX_DIMENSION: dict[int, int] = {2: 8, 3: 6, 4: 5, 5: 6}


def select_auto_integrator(n_samples: int, dimension: int) -> str:
    """Return the calibrated MollMetric rule for a per-dimension sample count."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples!r}")
    if dimension < 1:
        raise ValueError(f"dimension must be at least 1, got {dimension!r}")
    calibrated_samples = min(5, max(2, n_samples))
    cutoff = AUTO_GH_MAX_DIMENSION[calibrated_samples]
    return "gh" if dimension <= cutoff else "sobol"


@dataclass
class Integrator(ABC):
    """Quadrature rule for E_{z ~ N(0, I_d)}[u(X + sigma z)] in MollMetric.step.

    nodes() returns (Z, w) with w summing to 1 and Z either (S, d) -- one shared
    node set broadcast across all N particles -- or (S, N, d) -- per-particle nodes.
    """

    @abstractmethod
    def nodes(self, N: int, d: int, device: str = "cpu",
              dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        pass

    def reset(self) -> None:
        pass


@dataclass
class MonteCarloIntegrator(Integrator):
    """Plain Monte Carlo: n_samples iid N(0, I) draws, independent per particle."""
    n_samples: int = 1

    def nodes(self, N: int, d: int, device: str = "cpu",
              dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        Z = torch.randn(self.n_samples, N, d, device=device, dtype=dtype)
        w = torch.full((self.n_samples,), 1.0 / self.n_samples, device=device, dtype=dtype)
        return Z, w


@dataclass
class GaussHermiteIntegrator(Integrator):
    """Tensor-product Gauss-Hermite quadrature: n_nodes per dimension, n_nodes**d total."""
    n_nodes: int = 3
    _cache: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if self.n_nodes < 1:
            raise ValueError(f"n_nodes must be at least 1, got {self.n_nodes!r}")

    def nodes(self, N: int, d: int, device: str = "cpu",
              dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        key = (d, device, dtype)
        if key not in self._cache:
            # hermgauss integrates against exp(-x^2); z = sqrt(2) x turns it into a
            # standard-normal expectation with weights w/sqrt(pi)
            x, w = np.polynomial.hermite.hermgauss(self.n_nodes)
            z1 = torch.as_tensor(math.sqrt(2.0) * x, dtype=dtype)
            w1 = torch.as_tensor(w / math.sqrt(math.pi), dtype=dtype)
            Z = torch.cartesian_prod(*([z1] * d)).reshape(-1, d)
            W = torch.cartesian_prod(*([w1] * d)).reshape(-1, d).prod(dim=1)
            self._cache[key] = (Z.to(device), W.to(device))
        return self._cache[key]


@dataclass
class SobolIntegrator(Integrator):
    """Randomized QMC with n_samples points per dimension and n_samples**d total."""
    n_samples: int = 8
    seed: int | None = None
    sample_scope: str = field(default="per_dimension", init=False)
    _engine: torch.quasirandom.SobolEngine | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.n_samples < 1:
            raise ValueError(f"n_samples must be at least 1, got {self.n_samples!r}")

    def reset(self) -> None:
        self._engine = None

    def nodes(self, N: int, d: int, device: str = "cpu",
              dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        if self._engine is None or self._engine.dimension != d:
            seed = self.seed if self.seed is not None \
                else int(torch.randint(0, 2**31 - 1, (1,)).item())
            self._engine = torch.quasirandom.SobolEngine(d, scramble=True, seed=seed)
        total_samples = self.n_samples ** d
        u = self._engine.draw(total_samples, dtype=dtype).to(device)
        # clamp away from {0, 1} where the inverse normal CDF diverges
        tiny = torch.finfo(dtype).eps
        Z = torch.special.ndtri(u.clamp(tiny, 1.0 - tiny))
        w = torch.full((total_samples,), 1.0 / total_samples,
                       device=device, dtype=dtype)
        return Z, w


@dataclass
class AutoIntegrator(Integrator):
    """Choose calibrated Gauss-Hermite or Sobol quadrature for MollMetric."""
    n_samples: int = 3
    seed: int | None = None
    sample_scope: str = field(default="per_dimension", init=False)
    resolved_integrator: str | None = field(default=None, init=False)
    _delegate: Integrator | None = field(default=None, init=False, repr=False)
    _delegate_key: tuple[str, int] | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.n_samples < 1:
            raise ValueError(f"n_samples must be at least 1, got {self.n_samples!r}")

    def reset(self) -> None:
        if self._delegate is not None:
            self._delegate.reset()
        self._delegate = None
        self._delegate_key = None
        self.resolved_integrator = None

    def nodes(self, N: int, d: int, device: str = "cpu",
              dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        resolved = select_auto_integrator(self.n_samples, d)
        key = (resolved, d)
        if self._delegate is None or self._delegate_key != key:
            if resolved == "gh":
                self._delegate = GaussHermiteIntegrator(n_nodes=self.n_samples)
            else:
                self._delegate = SobolIntegrator(n_samples=self.n_samples, seed=self.seed)
            self._delegate_key = key
        self.resolved_integrator = resolved
        return self._delegate.nodes(N, d, device, dtype)
