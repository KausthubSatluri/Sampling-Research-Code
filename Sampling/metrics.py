from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, InitVar

import torch

from .targets import GaussianTarget, GaussianMixtureTarget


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
        var = self.var if var is None else var
        var = var.to(device=device, dtype=A.dtype)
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
        return torch.exp(-self.sq_mahalanobis(A, B, device=device) / 2)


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
        S = self.kernel.var.to(device=device, dtype=X.dtype)
        target_mean = self.target.mean.to(device=device, dtype=X.dtype)
        target_var = self.target.cov_matrix.to(device=device, dtype=X.dtype)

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
        S = self.kernel.var.to(device=device, dtype=X.dtype)
        mus = torch.stack(self.target.means).to(device=device, dtype=X.dtype)
        Sigmas = torch.stack(self.target.covs).to(device=device, dtype=X.dtype)
        weights = self.target.weights.to(device=device, dtype=X.dtype)
        w = torch.log_softmax(torch.log(weights), dim=0).exp()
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
