"""Regression checks for CPU float64 MMD reporting from MPS runs.

Run with: .venv/bin/python Experiments/test_mps_mmd_precision.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from Sampling.experiment import Experiment
from Sampling.metrics import GaussianMMD, GaussianMixtureMMD, Metric
from Sampling.targets import GaussianMixtureTarget, GaussianTarget


class StaticInitial:
    count = 3
    dimension = 1

    def sample(self, device: str) -> torch.Tensor:
        # A CPU tensor lets this test run where MPS is unavailable; the sampler
        # records the requested device, which verifies the optimization path.
        return torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.float32)


class RecordingSampler:
    def __init__(self):
        self.devices = []

    def reset(self) -> None:
        pass

    def step(self, X, target, step_size, device: str):
        self.devices.append(device)
        return X


class RecordingMetric(Metric):
    def __init__(self):
        self.inputs = []

    def distance(self, X: torch.Tensor, device: str = "cpu") -> torch.Tensor:
        self.inputs.append((X.device.type, X.dtype, device))
        return X.new_tensor(0.25)


def test_mps_reports_cpu_float64_without_moving_sampler() -> None:
    metric = RecordingMetric()
    sampler = RecordingSampler()
    target = GaussianTarget(torch.zeros(1), torch.eye(1))
    with tempfile.TemporaryDirectory() as output_dir:
        exp = Experiment(target, StaticInitial(), 3, 0.1, metric, sampler, output_dir)
        _, recorded_steps, history = exp.optimize(0.1, device="mps", report=2)

    assert sampler.devices == ["mps", "mps", "mps"]
    assert metric.inputs == [("cpu", torch.float64, "cpu")] * 2
    assert recorded_steps == [2, 3]
    assert history == [0.25, 0.25]


def test_mmd_converts_metric_tensors_to_input_dtype() -> None:
    X = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.float64)
    gaussian = GaussianMMD(GaussianTarget(torch.zeros(1), torch.eye(1)))
    mixture = GaussianMixtureMMD(GaussianMixtureTarget(
        [torch.zeros(1), torch.ones(1)], [torch.eye(1), torch.eye(1)],
        torch.tensor([0.5, 0.5]),
    ))

    assert gaussian.distance(X).dtype == torch.float64
    assert mixture.distance(X).dtype == torch.float64


def test_cpu_reporting_preserves_input_dtype_and_device() -> None:
    metric = RecordingMetric()
    sampler = RecordingSampler()
    target = GaussianTarget(torch.zeros(1), torch.eye(1))
    with tempfile.TemporaryDirectory() as output_dir:
        exp = Experiment(target, StaticInitial(), 1, 0.1, metric, sampler, output_dir)
        exp.optimize(0.1, device="cpu")

    assert sampler.devices == ["cpu"]
    assert metric.inputs == [("cpu", torch.float32, "cpu")]


test_mps_reports_cpu_float64_without_moving_sampler()
test_mmd_converts_metric_tensors_to_input_dtype()
test_cpu_reporting_preserves_input_dtype_and_device()
print("MPS MMD precision tests passed")
