from __future__ import annotations
from abc import ABC, abstractmethod
import math
from dataclasses import dataclass, field

import torch

from .targets import Target
from .integrators import Integrator, MonteCarloIntegrator


@dataclass
class Sampler(ABC):
    @abstractmethod
    def step(self, X: torch.Tensor, target: Target, step_size: float, device: str = "cpu") -> torch.Tensor:
        pass

    def reset(self) -> None:
        pass


@dataclass
class ULA(Sampler):
    def step(self, X: torch.Tensor, target: Target, step_size: float, device: str = "cpu") -> torch.Tensor:
        # X <- X - step_size * grad U(X) + sqrt(2 step_size) * noise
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
    n_samples: int = 1  # MC samples for the outer convolution (used when integrator is None)
    integrator: Integrator | None = None
    # opt-in epsilon annealing: decay geometrically from epsilon_start to epsilon
    # over the first anneal_time units of flow time; None disables annealing
    epsilon_start: float | None = None
    anneal_time: float = 0.0
    _flow_time: float = field(default=0.0, init=False)

    def __post_init__(self):
        if self.epsilon_start is not None and self.epsilon_start <= 0:
            raise ValueError(f"epsilon_start must be positive, got {self.epsilon_start!r}")
        if self.integrator is None:
            self.integrator = MonteCarloIntegrator(n_samples=self.n_samples)

    def reset(self) -> None:
        self._flow_time = 0.0
        assert self.integrator is not None
        self.integrator.reset()

    def _current_epsilon(self) -> float:
        if self.epsilon_start is None or self.anneal_time <= 0:
            return self.epsilon
        frac = max(0.0, 1.0 - self._flow_time / self.anneal_time)
        return self.epsilon * (self.epsilon_start / self.epsilon) ** frac

    def _u(self, Y: torch.Tensor, X: torch.Tensor, G: torch.Tensor,
           epsilon: float | None = None) -> torch.Tensor:
        # u(y) = -[grad(phi*rho) + phi*(gradU rho)] / (phi*rho); softmax weights sum
        # to 1, so sum_j w_j (y - x_j) = y - w @ X and no N^2 x d tensor is formed
        eps = self.epsilon if epsilon is None else epsilon
        w = torch.softmax(-torch.cdist(Y, X).pow(2) / (2 * eps), dim=1)
        grad_log_rho = -(Y - w @ X) / eps
        return -(grad_log_rho + w @ G)

    def vector_field(self, X: torch.Tensor, target: Target, device: str = "cpu") -> torch.Tensor:
        X = X.to(device)
        N, d = X.shape
        G = target.gradient(X, device)
        eps = self._current_epsilon()
        sigma = math.sqrt(eps)

        assert self.integrator is not None
        Z, w = self.integrator.nodes(N, d, device, X.dtype)
        v = torch.zeros_like(X)
        for k in range(Z.shape[0]):
            v += w[k] * self._u(X + sigma * Z[k], X, G, eps)
        return v

    def step(self, X: torch.Tensor, target: Target, step_size: float, device: str = "cpu") -> torch.Tensor:
        X = X.to(device)
        N, d = X.shape
        G = target.gradient(X, device)
        eps = self._current_epsilon()
        sigma = math.sqrt(eps)

        # Z broadcasts over the cloud whether it is (S, N, d) or shared (S, d)
        assert self.integrator is not None
        Z, w = self.integrator.nodes(N, d, device, X.dtype)
        v = torch.zeros_like(X)
        for k in range(Z.shape[0]):
            v += w[k] * self._u(X + sigma * Z[k], X, G, eps)
        self._flow_time += step_size
        return X + step_size * v
