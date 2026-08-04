from __future__ import annotations
from abc import ABC, abstractmethod
import math
from dataclasses import dataclass, field

import torch


@dataclass
class Target(ABC):
    dimension: int = field(init=False)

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
        # grad U = sum_c r_c(x) Sigma_c^{-1} (x - mu_c) with posterior responsibilities r
        r = torch.softmax(logw + log_comp, dim=-1)
        grad = (r.unsqueeze(-1) * prec).sum(1)
        return grad
    