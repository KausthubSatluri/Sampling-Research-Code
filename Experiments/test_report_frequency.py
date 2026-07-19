"""Regression checks for configurable MMD reporting frequency.

Run with: .venv/bin/python Experiments/test_report_frequency.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import torch

import Sampling.config as cfg


def make_experiment(output_dir: str, steps: int = 7):
    return cfg.gaussian_experiment(
        2, count=24, steps=steps, step_size=0.1, sampler="ula",
        initial="gaussian", output_dir=output_dir,
    )


with tempfile.TemporaryDirectory() as tmp:
    callbacks = []
    exp = make_experiment(tmp)
    torch.manual_seed(11)
    final_sparse, recorded, metrics = exp.optimize(
        0.1, report=3,
        progress_callback=lambda step, total, mmd: callbacks.append((step, total, mmd)),
    )
    assert recorded == [3, 6, 7]
    assert len(metrics) == 3
    assert [step for step, _, _ in callbacks] == recorded
    assert all(total == 7 for _, total, _ in callbacks)

    dense = make_experiment(tmp)
    torch.manual_seed(11)
    final_dense, dense_recorded, _ = dense.optimize(0.1)
    assert dense_recorded == list(range(1, 8))
    assert torch.equal(final_sparse, final_dense)

    try:
        make_experiment(tmp).optimize(0.1, report=0)
    except ValueError as err:
        assert "report must be at least 1" in str(err)
    else:
        raise AssertionError("report=0 should fail")

    manifest_exp = make_experiment(tmp)
    manifest_exp._plot_metrics = lambda runs, scale: None
    manifest_exp.run(report=3)
    manifest = json.loads((Path(tmp) / "run.json").read_text())
    assert manifest["params"]["report"] == 3
    assert manifest["runs"][0]["recorded_steps"] == [3, 6, 7]

print("report-frequency tests passed")
