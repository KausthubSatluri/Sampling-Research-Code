from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch
from torch.distributions import MultivariateNormal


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
