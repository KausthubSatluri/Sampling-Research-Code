import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def minimal_manifest(dimension: int) -> dict:
    """Smallest manifest that prefill.manifest_to_config accepts."""
    return {
        "animated": False,
        "params": {
            "dimension": dimension, "count": 100, "steps": 2, "step_size": 0.5,
            "scale": "lin-lin", "warmup_size": 0, "warmup_steps": 0, "report": 1,
            "sampler": {"type": "ULA"},
            "initial": {"type": "LogNormalInitial", "mean": 0.0, "cov_matrix": 1.0},
            "target": {"type": "GaussianTarget", "mean": 0.0, "cov_matrix": 1.0},
        },
        "runs": [{"step_size": 0.5, "recorded_steps": [1, 2], "metric_history": [0.1, 0.05]}],
        "step_times_last": [0.001, 0.001],
    }


class RenderAnimationTests(unittest.TestCase):
    def test_render_animation_adds_gifs_and_preserves_curves(self):
        import Sampling.config as cfg

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run1"
            exp = cfg.gaussian_experiment(2, sampler="ula", count=200, steps=2,
                                          step_size=0.5, output_dir=str(out))
            exp.run(animate=False)  # writes run.json + mmd_over_time.png, no gifs
            before = json.loads((out / "run.json").read_text())
            self.assertFalse(before["animated"])
            self.assertFalse((out / "flow_landscape_2d.gif").exists())

            # a fresh experiment for the same dir re-renders in place (as the job does)
            exp2 = cfg.gaussian_experiment(2, sampler="ula", count=200, steps=2,
                                           step_size=0.5, output_dir=str(out))
            exp2.render_animation()

            self.assertTrue((out / "flow_landscape_2d.gif").exists())
            self.assertTrue((out / "coord_morph.gif").exists())
            after = json.loads((out / "run.json").read_text())
            self.assertTrue(after["animated"])  # flag flipped
            # non-destructive: curves + params untouched
            self.assertEqual(before["runs"], after["runs"])
            self.assertEqual(before["params"], after["params"])

    def test_render_animation_rejects_1d(self):
        import Sampling.config as cfg

        with tempfile.TemporaryDirectory() as d:
            exp = cfg.gaussian_experiment(1, sampler="ula", count=50, steps=1,
                                          step_size=0.5, output_dir=str(Path(d) / "r"))
            with self.assertRaisesRegex(ValueError, "dimension >= 2"):
                exp.render_animation()


class AnimateEndpointTests(unittest.TestCase):
    def test_404_when_run_has_no_manifest(self):
        from fastapi import HTTPException
        from server import main, store

        with tempfile.TemporaryDirectory() as d, \
                patch.object(store, "EXPERIMENTS_ROOT", Path(d)):
            with self.assertRaises(HTTPException) as ctx:
                main.animate_run("nope")
            self.assertEqual(404, ctx.exception.status_code)

    def test_422_when_dimension_is_one(self):
        from fastapi import HTTPException
        from server import main, store

        with tempfile.TemporaryDirectory() as d, \
                patch.object(store, "EXPERIMENTS_ROOT", Path(d)):
            r = Path(d) / "onedim"
            r.mkdir()
            (r / "run.json").write_text(json.dumps(minimal_manifest(1)))
            with self.assertRaises(HTTPException) as ctx:
                main.animate_run("onedim")
            self.assertEqual(422, ctx.exception.status_code)

    def test_409_when_run_is_busy(self):
        from fastapi import HTTPException
        from server import main, store

        class FakeManager:
            def active_or_queued_names(self):
                return {"busy"}

        with tempfile.TemporaryDirectory() as d, \
                patch.object(store, "EXPERIMENTS_ROOT", Path(d)), \
                patch.object(main, "manager", FakeManager()):
            r = Path(d) / "busy"
            r.mkdir()
            (r / "run.json").write_text(json.dumps(minimal_manifest(2)))
            with self.assertRaises(HTTPException) as ctx:
                main.animate_run("busy")
            self.assertEqual(409, ctx.exception.status_code)


if __name__ == "__main__":
    unittest.main()
