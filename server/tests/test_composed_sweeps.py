"""Composed sweep views: indices that point at runs owned by other sweeps.

Covers the two properties the conv-vs-noconv view depends on -- that a member resolves
purely by run name (no job_id, no slug-matching), and that such a view cannot be deleted
"with runs", since those runs belong to the source sweeps.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from server import store, sweeps


def manifest(final_mmd: float = 1e-6, steps: int = 4, step_size: float = 0.25) -> dict:
    history = [final_mmd * 10, final_mmd]
    return {
        "created": "2026-07-21T00:00:00",
        "params": {"target": {"type": "GaussianTarget"},
                   "sampler": {"type": "MollMetric", "epsilon": 1.0},
                   "initial": {"type": "LogNormalInitial"}, "metric": "GaussianMMD",
                   "steps": steps, "step_size": step_size, "count": 10, "dimension": 2,
                   "warmup_size": None, "warmup_steps": 0, "report": 2,
                   "scale": "log-lin"},
        "runs": [{"step_size": step_size, "recorded_steps": [2, steps],
                  "metric_history": history}],
        "step_times_last": [0.01] * steps,
        "animated": False,
    }


class ComposedIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.experiments = self.root / "Experiments"
        self.sweeproot = self.root / "_sweeps"
        self.experiments.mkdir()
        self.sweeproot.mkdir()
        # sweeps._member_status reads sweeps.EXPERIMENTS_ROOT, while results() goes
        # through store.load_manifest, which reads store.EXPERIMENTS_ROOT -- both need
        # redirecting or the test would silently consult the real Experiments/ tree.
        self.patches = [
            patch.object(sweeps, "SWEEPS_ROOT", self.sweeproot),
            patch.object(sweeps, "EXPERIMENTS_ROOT", self.experiments),
            patch.object(store, "EXPERIMENTS_ROOT", self.experiments),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(self.tmp.cleanup)
        for p in self.patches:
            self.addCleanup(p.stop)

    def write_run(self, name: str, final_mmd: float) -> None:
        (self.experiments / name).mkdir(parents=True)
        (self.experiments / name / "run.json").write_text(json.dumps(manifest(final_mmd)))

    def composed_index(self, members: list[dict]) -> dict:
        return {
            "slug": "combined", "name": "combined", "created": "2026-07-21T00:00:00",
            "mode": "cartesian", "composed": True,
            "composed_from": ["src_a", "src_b"],
            "base": {"name": "", "dimension": 2, "count": 10, "steps": 4},
            "axes": [{"param": "epsilon", "values": [1, 2.5]},
                     {"param": "step_size", "values": [0.25]}],
            "tuples": None, "flow_time": 100.0,
            "variants": [{"label": "a", "overrides": {}}, {"label": "b", "overrides": {}}],
            "members": members,
        }

    def test_members_resolve_by_run_name_alone(self):
        """No job_id, and run names that do not start with the composed slug."""
        self.write_run("unrelated_sweep__a__epsilon-1", 1e-9)
        self.write_run("totally_other_name", 1e-3)
        index = self.composed_index([
            {"run": "unrelated_sweep__a__epsilon-1", "variant": "a",
             "coords": {"epsilon": 1, "step_size": 0.25}},
            {"run": "totally_other_name", "variant": "b",
             "coords": {"epsilon": 2.5, "step_size": 0.25}},
        ])
        sweeps._write_index("combined", index)

        info = sweeps.info("combined")
        self.assertEqual(["done", "done"], [m.status for m in info.members])
        self.assertTrue(all(m.job_id is None for m in info.members))
        self.assertEqual(100.0, info.flow_time)

        results = sweeps.results("combined", None, 1e-2)
        self.assertEqual({("a", 1e-9), ("b", 1e-3)},
                         {(r.variant, r.final_mmd) for r in results.results})

    def test_absent_runs_report_missing_and_are_skipped(self):
        self.write_run("present", 1e-9)
        index = self.composed_index([
            {"run": "present", "variant": "a",
             "coords": {"epsilon": 1, "step_size": 0.25}},
            {"run": "never_ran", "variant": "b",
             "coords": {"epsilon": 2.5, "step_size": 0.25}},
        ])
        sweeps._write_index("combined", index)
        self.assertEqual(["done", "missing"],
                         [m.status for m in sweeps.info("combined").members])
        self.assertEqual(["a"], [r.variant for r in
                                 sweeps.results("combined", None, 1e-2).results])

    def test_composed_flag_survives_the_round_trip(self):
        self.write_run("present", 1e-9)
        sweeps._write_index("combined", self.composed_index(
            [{"run": "present", "variant": "a",
              "coords": {"epsilon": 1, "step_size": 0.25}}]))
        self.assertIs(True, sweeps.load_index("combined").get("composed"))
        # the extra key must not break the response model, which is built field by field
        self.assertEqual("combined", sweeps.info("combined").slug)


class ComposedDeleteGuardTests(unittest.TestCase):
    """delete_sweep must not delete runs a composed view merely points at."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.sweeproot = Path(self.tmp.name) / "_sweeps"
        self.sweeproot.mkdir()
        self.patch = patch.object(sweeps, "SWEEPS_ROOT", self.sweeproot)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.addCleanup(self.tmp.cleanup)

    def index(self, composed: bool) -> dict:
        return {"slug": "s", "name": "s", "created": "2026-07-21T00:00:00",
                "mode": "cartesian", "composed": composed,
                "base": {"name": ""}, "axes": [], "tuples": None,
                "variants": [], "members": [{"run": "borrowed", "variant": "a",
                                             "coords": {}}]}

    def test_with_runs_on_a_composed_sweep_is_refused(self):
        from server import main
        sweeps._write_index("s", self.index(composed=True))
        with self.assertRaises(HTTPException) as caught:
            main.delete_sweep("s", with_runs=True)
        self.assertEqual(422, caught.exception.status_code)
        self.assertIn("composed view", caught.exception.detail)
        # refused *before* anything was dropped
        self.assertIsNotNone(sweeps.load_index("s"))

    def test_index_only_deletion_of_a_composed_sweep_is_allowed(self):
        from server import main
        sweeps._write_index("s", self.index(composed=True))
        with patch.object(sweeps, "cancel", return_value=0):
            out = main.delete_sweep("s", with_runs=False)
        self.assertEqual([], out["deleted_runs"])
        self.assertIsNone(sweeps.load_index("s"))

    def test_ordinary_sweeps_still_delete_their_runs(self):
        from server import main
        sweeps._write_index("s", self.index(composed=False))
        with patch.object(sweeps, "cancel", return_value=0), \
                patch.object(main.manager, "active_or_queued_names", return_value=set()), \
                patch.object(main.store, "delete_runs", return_value=["borrowed"]) as dele:
            out = main.delete_sweep("s", with_runs=True)
        dele.assert_called_once_with(["borrowed"])
        self.assertEqual(["borrowed"], out["deleted_runs"])


if __name__ == "__main__":
    unittest.main()
