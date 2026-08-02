import unittest
from dataclasses import dataclass
from unittest.mock import patch

import torch
from fastapi import HTTPException

from Sampling.experiment import _describe
from Sampling.factories import gaussian_experiment, mixture_experiment
from Sampling.integrators import Integrator, SobolIntegrator
from Sampling.samplers import MollMetric
from Sampling.targets import GaussianTarget
from server.prefill import manifest_to_config
from server.schemas import RunConfig


@dataclass
class SentinelIntegrator(Integrator):
    node_calls: int = 0
    reset_calls: int = 0

    def nodes(self, N, d, device="cpu", dtype=torch.float32):
        self.node_calls += 1
        raise AssertionError("disabled outer convolution requested integration nodes")

    def reset(self) -> None:
        self.reset_calls += 1


class MollMetricOuterConvolutionTests(unittest.TestCase):
    def setUp(self):
        self.X = torch.tensor(
            [[0.0, 1.0], [2.0, -1.0], [0.5, 0.25]], dtype=torch.float64
        )
        self.target = GaussianTarget(
            torch.zeros(2, dtype=torch.float64),
            torch.eye(2, dtype=torch.float64),
        )

    def test_disabled_mode_is_exact_inner_field_and_never_requests_nodes(self):
        integrator = SentinelIntegrator()
        sampler = MollMetric(
            epsilon=0.7,
            integrator=integrator,
            outer_convolution=False,
            epsilon_start=1.4,
            anneal_time=2.0,
        )
        eps = sampler._current_epsilon()
        expected = sampler._u(
            self.X, self.X, self.target.gradient(self.X, "cpu"), eps
        )

        torch.testing.assert_close(
            sampler.vector_field(self.X, self.target), expected, rtol=0, atol=0
        )
        torch.testing.assert_close(
            sampler.step(self.X, self.target, 0.25),
            self.X + 0.25 * expected,
            rtol=0,
            atol=0,
        )
        self.assertEqual(0, integrator.node_calls)
        self.assertEqual(0.25, sampler._flow_time)

        sampler.reset()
        self.assertEqual(0.0, sampler._flow_time)
        self.assertEqual(1, integrator.reset_calls)

    def test_default_remains_enabled(self):
        sampler = MollMetric(epsilon=0.7)
        self.assertTrue(sampler.outer_convolution)

    def test_both_public_factories_propagate_the_flag_and_keep_integrator_config(self):
        gaussian = gaussian_experiment(
            2,
            sampler="mollmetric",
            integrator="sobol",
            n_samples=2,
            outer_convolution=False,
            count=10,
            steps=1,
        )
        mixture = mixture_experiment(
            2,
            means=[-1.0, 1.0],
            covs=[1.0, 1.0],
            weights=[1.0, 1.0],
            sampler="mollmetric",
            integrator="sobol",
            n_samples=2,
            outer_convolution=False,
            count=10,
            steps=1,
        )

        for experiment in (gaussian, mixture):
            self.assertIsInstance(experiment.sampler, MollMetric)
            self.assertFalse(experiment.sampler.outer_convolution)
            self.assertIsInstance(experiment.sampler.integrator, SobolIntegrator)
            described = _describe(experiment.sampler)
            self.assertFalse(described["outer_convolution"])
            self.assertEqual("SobolIntegrator", described["integrator"]["type"])


class OuterConvolutionConfigTests(unittest.TestCase):
    @staticmethod
    def manifest(outer_convolution_marker=...):
        sampler = {
            "type": "MollMetric",
            "epsilon": 1.0,
            "n_samples": 2,
            "integrator": {"type": "GaussHermiteIntegrator", "n_nodes": 2},
        }
        if outer_convolution_marker is not ...:
            sampler["outer_convolution"] = outer_convolution_marker
        return {
            "animated": False,
            "params": {
                "dimension": 2,
                "count": 10,
                "steps": 2,
                "step_size": 0.5,
                "scale": "lin-lin",
                "warmup_size": 0,
                "warmup_steps": 0,
                "report": 1,
                "sampler": sampler,
                "initial": {
                    "type": "GaussianInitial",
                    "mean": [0.0, 0.0],
                    "cov_matrix": [[1.0, 0.0], [0.0, 1.0]],
                },
                "target": {
                    "type": "GaussianTarget",
                    "mean": [0.0, 0.0],
                    "cov_matrix": [[1.0, 0.0], [0.0, 1.0]],
                },
            },
        }

    def test_schema_default_and_manifest_prefill_are_backward_compatible(self):
        self.assertTrue(RunConfig(name="default").outer_convolution)
        with patch("server.prefill.next_free_name", return_value="clone"):
            legacy, _ = manifest_to_config("legacy", self.manifest())
            disabled, _ = manifest_to_config("disabled", self.manifest(False))
        self.assertTrue(legacy.outer_convolution)
        self.assertFalse(disabled.outer_convolution)
        self.assertEqual("gh", disabled.integrator)
        self.assertEqual(2, disabled.n_samples)

    def test_backend_budget_validation_is_conditional_on_outer_convolution(self):
        from server import main, store

        enabled = RunConfig(
            name="enabled-budget",
            count=10,
            steps=1,
            dimension=2,
            n_samples=700,
            integrator="gh",
            outer_convolution=True,
        )
        disabled = enabled.model_copy(
            update={"name": "disabled-budget", "outer_convolution": False}
        )

        with patch.object(store, "name_taken", return_value=False), \
                patch.object(main.manager, "active_or_queued_names", return_value=set()):
            with self.assertRaises(HTTPException) as context:
                main._validate(enabled)
            self.assertEqual(422, context.exception.status_code)
            self.assertFalse(main._validate(disabled).outer_convolution)


if __name__ == "__main__":
    unittest.main()
