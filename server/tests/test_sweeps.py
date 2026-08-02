import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from server.schemas import RunConfig, SweepConfig
from server import sweeps


def base_config(name: str = "base") -> RunConfig:
    return RunConfig(name=name, count=10, steps=2, n_samples=1)


class SweepExpansionTests(unittest.TestCase):
    def test_cartesian_product_and_names_are_unchanged(self):
        config = SweepConfig(
            name="grid", base=base_config(),
            axes=[{"param": "epsilon", "values": [0.1, 0.2]},
                  {"param": "steps", "values": [1, 2]}],
            variants=[{"label": "a", "overrides": {}},
                      {"label": "b", "overrides": {}}],
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
            expansion = sweeps.expand(config)
        self.assertEqual(8, len(expansion.members))
        self.assertEqual("grid__a__epsilon-0p1__steps-1", expansion.members[0].run)
        self.assertEqual(1, expansion.members[0].coords["steps"])

    def test_tuple_sweep_preserves_rows_without_cross_product(self):
        config = SweepConfig(
            name="pairs", mode="tuples", base=base_config(), axes=[],
            tuples={"params": ["epsilon", "step_size"],
                    "values": [[0.1, 0.001], [0.25, 0.005], [0.5, 0.01]]},
            variants=[{"label": "a", "overrides": {"epsilon": 9}},
                      {"label": "b", "overrides": {}}],
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
            expansion = sweeps.expand(config)
        self.assertEqual(6, len(expansion.members))
        self.assertEqual([(0.1, 0.001), (0.25, 0.005), (0.5, 0.01)], [
            (point["epsilon"], point["step_size"]) for point in expansion.points])
        self.assertEqual(0.1, expansion.configs[0].epsilon)
        self.assertEqual([0.1, 0.25, 0.5], expansion.axes[0].values)

    def test_flow_time_makes_steps_counteract_step_size(self):
        config = SweepConfig(
            name="held", base=base_config(), flow_time=100.0,
            axes=[{"param": "epsilon", "values": [0.5, 1]},
                  {"param": "step_size", "values": [1, 0.5, 0.05]}],
            variants=[{"label": "a", "overrides": {}}],
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
            expansion = sweeps.expand(config)
        derived = {(rc.step_size, rc.steps) for rc in expansion.configs}
        self.assertEqual({(1, 100), (0.5, 200), (0.05, 2000)}, derived)
        # every member simulates the same interval, which is the point of the field
        for rc in expansion.configs:
            self.assertAlmostEqual(100.0, rc.steps * rc.step_size)

    def test_flow_time_overrides_a_variant_and_survives_the_index(self):
        config = SweepConfig(
            name="held2", base=base_config(), flow_time=10.0,
            axes=[{"param": "step_size", "values": [0.5]}],
            variants=[{"label": "a", "overrides": {"steps": 7}}],
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
            expansion = sweeps.expand(config)
            self.assertEqual(20, expansion.configs[0].steps)
            sweeps.save_index(config, expansion)
            self.assertEqual(10.0, sweeps.info("held2").flow_time)

    def test_flow_time_beyond_the_step_cap_is_rejected(self):
        config = SweepConfig(
            name="toomany", base=base_config(), flow_time=1000.0,
            axes=[{"param": "step_size", "values": [0.001]}],
            variants=[{"label": "a", "overrides": {}}],
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
            with self.assertRaisesRegex(sweeps.SweepError, "above the cap"):
                sweeps.expand(config)

    def test_rejects_fractional_integer_nonfinite_and_normalized_duplicates(self):
        cases = [
            ({"params": ["steps", "epsilon"], "values": [[1.5, 0.1]]}, "integer"),
            ({"params": ["epsilon", "step_size"], "values": [[math.inf, 0.1]]}, "finite"),
            ({"params": ["steps", "epsilon"], "values": [[1, 0.1], [1.0, 0.1]]},
             "unique"),
        ]
        for tuples, message in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory, \
                    patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
                config = SweepConfig(
                    name="bad", mode="tuples", base=base_config(), axes=[], tuples=tuples,
                    variants=[{"label": "a"}, {"label": "b"}],
                )
                with self.assertRaisesRegex(sweeps.SweepError, message):
                    sweeps.expand(config)

    def test_rejects_member_name_collision(self):
        config = SweepConfig(
            name="collision", mode="tuples", base=base_config(), axes=[],
            tuples={"params": ["epsilon", "step_size"],
                    "values": [[1.0000001, 0.1], [1.0000002, 0.1]]},
            variants=[{"label": "a"}, {"label": "b"}],
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
            with self.assertRaisesRegex(sweeps.SweepError, "names are not unique"):
                sweeps.expand(config)

    def test_rejects_invalid_shape_params_labels_and_member_limit(self):
        cases = [
            ({"mode": "tuples", "axes": [],
              "tuples": {"params": ["epsilon", "epsilon"], "values": [[0.1, 0.2]]},
              "variants": [{"label": "a"}, {"label": "b"}]}, "distinct"),
            ({"mode": "tuples", "axes": [],
              "tuples": {"params": ["epsilon", "not_a_param"], "values": [[0.1, 0.2]]},
              "variants": [{"label": "a"}, {"label": "b"}]}, "not sweepable"),
            ({"axes": [{"param": "epsilon", "values": [0.1]}],
              "variants": [{"label": "!!!"}, {"label": "b"}]}, "must not be empty"),
            ({"mode": "tuples", "axes": [],
              "tuples": {"params": ["epsilon", "step_size"],
                         "values": [[float(i + 1), 0.1] for i in range(101)]},
              "variants": [{"label": "a"}, {"label": "b"}]}, "above the cap"),
        ]
        for data, message in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory, \
                    patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
                config = SweepConfig(name="bad", base=base_config(), **data)
                with self.assertRaisesRegex(sweeps.SweepError, message):
                    sweeps.expand(config)

    def test_invalid_expanded_run_rejects_the_expansion(self):
        config = SweepConfig(
            name="invalid", mode="tuples", base=base_config(), axes=[],
            tuples={"params": ["epsilon", "step_size"],
                    "values": [[0.1, 0.01], [-1, 0.01]]},
            variants=[{"label": "a"}, {"label": "b"}],
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
            with self.assertRaisesRegex(sweeps.SweepError, "invalid sweep member"):
                sweeps.expand(config)

    def test_tuple_index_round_trip_and_old_index_default(self):
        config = SweepConfig(
            name="pairs", mode="tuples", base=base_config(), axes=[],
            tuples={"params": ["epsilon", "step_size"], "values": [[0.1, 0.01]]},
            variants=[{"label": "a"}, {"label": "b"}],
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
            expansion = sweeps.expand(config)
            sweeps.save_index(config, expansion)
            loaded = sweeps.info("pairs")
            self.assertEqual("tuples", loaded.mode)
            self.assertEqual([(0.1, 0.01)], loaded.tuples.values)

            index = json.loads((Path(directory) / "pairs.json").read_text())
            index.pop("mode")
            index.pop("tuples")
            (Path(directory) / "old.json").write_text(json.dumps({**index, "slug": "old"}))
            self.assertEqual("cartesian", sweeps.info("old").mode)

    def test_submission_ids_are_persisted_and_job_errors_are_exposed(self):
        from server import main

        config = SweepConfig(
            name="persisted", base=base_config(),
            axes=[{"param": "epsilon", "values": [0.1]}],
            variants=[{"label": "a"}, {"label": "b"}],
        )

        class FakeJob:
            def __init__(self, job_id, error=None):
                self.id, self.error, self.status = job_id, error, "failed" if error else "done"

        class FakeManager:
            def __init__(self):
                self.jobs = {}
            def submit(self, run):
                job = FakeJob(f"job-{len(self.jobs) + 1}")
                self.jobs[job.id] = job
                return job
            def get(self, job_id):
                return self.jobs.get(job_id)

        fake = FakeManager()
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)), \
                patch.object(main.sweeps, "SWEEPS_ROOT", Path(directory)), \
                patch.object(main, "manager", fake), \
                patch.object(sweeps, "manager", fake), \
                patch.object(main, "_validate", side_effect=lambda run: run):
            response = main.create_sweep(config)
            self.assertEqual({"slug": "persisted", "members": 2}, response)
            raw = json.loads((Path(directory) / "persisted.json").read_text())
            self.assertEqual(["job-1", "job-2"], [m["job_id"] for m in raw["members"]])
            fake.jobs["job-1"].error = "runner exploded"
            fake.jobs["job-1"].status = "failed"
            info = sweeps.info("persisted")
            self.assertEqual("runner exploded", info.members[0].error)
            self.assertEqual("failed", info.members[0].status)

    def test_enqueue_failure_leaves_a_trackable_index(self):
        from fastapi import HTTPException
        from server import main

        config = SweepConfig(
            name="partial", base=base_config(),
            axes=[{"param": "epsilon", "values": [0.1]}],
            variants=[{"label": "a"}, {"label": "b"}],
        )

        class FakeManager:
            def __init__(self):
                self.calls = 0
            def submit(self, run):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("queue offline")
                return type("Job", (), {"id": "job-1"})()

        fake = FakeManager()
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)), \
                patch.object(main, "manager", fake), \
                patch.object(main, "_validate", side_effect=lambda run: run):
            with self.assertRaisesRegex(HTTPException, "enqueue failed"):
                main.create_sweep(config)
            raw = json.loads((Path(directory) / "partial.json").read_text())
            self.assertEqual("job-1", raw["members"][0]["job_id"])
            self.assertIn("enqueue failed", raw["members"][1]["error"])

    def test_registry_derives_sweepable_and_int_params(self):
        from server import schemas
        self.assertIn("target_mean", schemas.SWEEPABLE_PARAMS)
        self.assertIn("initial_mean", schemas.SWEEPABLE_PARAMS)
        self.assertEqual(schemas.SWEEPABLE_PARAMS, tuple(p.key for p in schemas.SWEEP_PARAMS))
        self.assertEqual(schemas.INT_PARAMS,
                         frozenset(p.key for p in schemas.SWEEP_PARAMS if p.kind == "int"))
        # newly added mean params are floats, so they must not be integer-constrained
        self.assertNotIn("target_mean", schemas.INT_PARAMS)
        self.assertNotIn("initial_mean", schemas.INT_PARAMS)
        # sweeps.py must share the exact same object, not a stale copy
        self.assertIs(sweeps.INT_PARAMS, schemas.INT_PARAMS)

    def test_sweep_new_float_param_with_negative_values(self):
        config = SweepConfig(
            name="means", base=base_config(),
            axes=[{"param": "target_mean", "values": [-2, 0, 2]}],
            variants=[{"label": "a", "overrides": {}}, {"label": "b", "overrides": {}}],
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
            expansion = sweeps.expand(config)
        self.assertEqual(6, len(expansion.members))
        names = [m.run for m in expansion.members]
        self.assertEqual(len(names), len(set(names)))  # negative/zero coords stay unique
        self.assertEqual(-2.0, expansion.configs[0].target_mean)

    def test_single_variant_sweep_expands(self):
        config = SweepConfig(
            name="solo", base=base_config(),
            axes=[{"param": "dimension", "values": [2, 3, 4]}],
            variants=[{"label": "only", "overrides": {}}],  # min_length is now 1
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
            expansion = sweeps.expand(config)
        self.assertEqual(3, len(expansion.members))
        self.assertEqual({"only"}, {m.variant for m in expansion.members})

    def test_over_budget_member_error_names_the_member(self):
        from fastapi import HTTPException
        from server import main

        # base defaults: sampler=mollmetric, integrator=auto, dimension=2. n_samples=700
        # gives 700**2 = 490000 nodes, above MAX_INTEGRATION_NODES (390625).
        config = SweepConfig(
            name="overbudget", base=base_config(),
            axes=[{"param": "n_samples", "values": [3, 700]}],
            variants=[{"label": "moll", "overrides": {}}],
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
            with self.assertRaises(HTTPException) as ctx:
                main.create_sweep(config)
        self.assertEqual(422, ctx.exception.status_code)
        self.assertIn("member", str(ctx.exception.detail))
        self.assertIn("n_samples-700", str(ctx.exception.detail))

    def test_no_outer_variant_preserves_flag_and_skips_integration_budget(self):
        from server import main, store

        config = SweepConfig(
            name="no-outer-budget", base=base_config(),
            axes=[{"param": "n_samples", "values": [700]}],
            variants=[{
                "label": "direct",
                "overrides": {"outer_convolution": False, "integrator": "gh"},
            }],
        )
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "SWEEPS_ROOT", Path(directory)):
            expansion = sweeps.expand(config)
        member = expansion.configs[0]
        self.assertFalse(member.outer_convolution)
        self.assertEqual(700, member.n_samples)
        with patch.object(store, "name_taken", return_value=False), \
                patch.object(main.manager, "active_or_queued_names", return_value=set()):
            self.assertFalse(main._validate(member).outer_convolution)


if __name__ == "__main__":
    unittest.main()
