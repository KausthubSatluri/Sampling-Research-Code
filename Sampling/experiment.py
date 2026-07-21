from __future__ import annotations
import dataclasses
import json
import os
import time
from datetime import datetime
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import matplotlib.pyplot as plt

from .targets import Target
from .initials import Initial
from .metrics import Metric
from .samplers import Sampler
from .plotting import _REGISTRY

SEED = 0


def flow_time_axis(recorded_steps, step_size: float,
                   warmup_size: float | None, warmup_steps: int) -> np.ndarray:
    """Continuous flow time for each recorded step, honoring step-size warmup."""
    steps_arr = np.asarray(recorded_steps)
    if warmup_size is not None and warmup_steps > 0:
        return (warmup_size * np.minimum(steps_arr, warmup_steps)
                + step_size * np.maximum(steps_arr - warmup_steps, 0))
    return steps_arr * step_size


def _describe(obj) -> dict:
    """Serialize a component (target/sampler/initial/...) to a plain dict:
    class name plus public dataclass fields, tensors as lists."""
    def plain(v):
        if isinstance(v, torch.Tensor):
            return v.detach().cpu().tolist()
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if dataclasses.is_dataclass(v) and not isinstance(v, type):
            return _describe(v)
        if isinstance(v, (int, float, str, bool)) or v is None:
            return v
        return repr(v)

    out: dict = {"type": type(obj).__name__}
    if dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            if f.name.startswith("_"):
                continue
            out[f.name] = plain(getattr(obj, f.name, None))
    return out


@dataclass
class Experiment:
    target: Target
    initial: Initial
    steps: int
    step_size: float | list[float]
    metric: Metric
    sampler: Sampler
    output_dir: str = "Experiments"
    # axis scaling for mmd_over_time.png: "<yscale>-<xscale>", each "log" or "lin"
    scale: str = "lin-log"
    # opt-in warmup: use warmup_size for the first warmup_steps steps, then step_size
    warmup_size: float | None = None
    warmup_steps: int = 0

    particle_count: int = field(init=False)
    dimension: int = field(init=False)
    flow_record: dict | None = field(default=None, init=False)

    def __post_init__(self):
        self.particle_count = self.initial.count
        self.dimension = self.target.dimension
        assert self.dimension == self.initial.dimension, "dimensions don't match"
        os.makedirs(self.output_dir, exist_ok=True)
        _REGISTRY.append(self)

    def optimize(self, step_size: float, device: str = "cpu", report: int = 1,
                 capture: bool = False, stop_below: float | None = None, patience: int = 5,
                 progress_callback: Callable[[int, int, float], None] | None = None):
        """Run optimization with optional early stopping and per-step timing.

        stop_below: if not None, stops once the metric has stayed at or below the
                    threshold for `patience` consecutive reports.
        After completion, self.step_times holds per-step sampler wall times (seconds).
        """
        if report < 1:
            raise ValueError(f"report must be at least 1, got {report!r}")

        self.sampler.reset()
        X = self.initial.sample(device)

        def snap(t):
            return t.detach().cpu().numpy().copy()
        c0: list[np.ndarray] = []
        c1: list[np.ndarray] = []
        if capture:
            c0.append(snap(X[:, 0]))
            c1.append(snap(X[:, 1]))

        recorded_steps = []
        metric_history = []
        step_times = []
        for step in range(self.steps):
            h = self.warmup_size if (self.warmup_size is not None
                                     and step < self.warmup_steps) else step_size
            t0 = time.perf_counter()
            X = self.sampler.step(X, self.target, h, device)
            step_times.append(time.perf_counter() - t0)
            if capture:
                c0.append(snap(X[:, 0]))
                c1.append(snap(X[:, 1]))
            if (step + 1) % report == 0 or step + 1 == self.steps:
                # The MMD is a difference of nearly equal O(1) terms, so in float32 it
                # quantizes at 2**-23 ~ 1.2e-7 -- above the accuracy the samplers reach
                # (MollMetric gets to ~1e-12 here).  Always evaluate it on CPU in
                # float64, leaving the sampler state and all optimization work on the
                # run device.  float32 particle positions are not the limit: dynamics in
                # float32 vs float64 agree to 0.4% at MMD^2 = 1e-11.
                metric_X = X.detach().cpu().to(torch.float64)
                metric_device = "cpu"
                distance = self.metric.distance(metric_X, metric_device).item()
                recorded_steps.append(step + 1)
                metric_history.append(distance)
                if progress_callback is not None:
                    progress_callback(step + 1, self.steps, distance)
                if stop_below is not None and len(metric_history) >= patience:
                    if all(v <= stop_below for v in metric_history[-patience:]):
                        break

        self.step_times = step_times

        if capture:
            self.flow_record = {
                "c0": np.stack(c0),
                "c1": np.stack(c1),
            }

        return X, recorded_steps, metric_history

    def run(self, animate: bool = False, which: str = "all", device: str = "cpu",
            scale: str | None = None,
            progress_callback: Callable[[int, int, float], None] | None = None,
            stage_callback: Callable[[str], None] | None = None,
            report: int = 1):
        print("Starting Run")
        torch.manual_seed(SEED)
        sizes = self.step_size if isinstance(self.step_size, list) else [self.step_size]
        runs = []
        for i, size in enumerate(sizes):
            # animation projections are captured on the first step_size only
            X, recorded_steps, metric_history = self.optimize(
                size, device, report=report, capture=(animate and i == 0),
                progress_callback=progress_callback)
            runs.append((size, recorded_steps, metric_history))

        self._plot_metrics(runs, scale=self.scale if scale is None else scale)
        if animate:
            self.animate(which, device, stage_callback=stage_callback)
        self._write_manifest(runs, animated=animate, report=report)

        return runs

    def _write_manifest(self, runs, animated: bool, report: int) -> None:
        manifest = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "params": {
                "target": _describe(self.target),
                "sampler": _describe(self.sampler),
                "initial": _describe(self.initial),
                "metric": type(self.metric).__name__,
                "steps": self.steps,
                "step_size": self.step_size,
                "count": self.particle_count,
                "dimension": self.dimension,
                "warmup_size": self.warmup_size,
                "warmup_steps": self.warmup_steps,
                "report": report,
                "scale": self.scale,
            },
            "runs": [{"step_size": h, "recorded_steps": rs, "metric_history": mh}
                     for h, rs, mh in runs],
            "step_times_last": getattr(self, "step_times", []),
            "animated": animated,
        }
        with open(os.path.join(self.output_dir, "run.json"), "w") as f:
            json.dump(manifest, f)

    def _plot_metrics(self, runs, scale: str = "lin-log"):
        valid = {"log-log", "log-lin", "lin-log", "lin-lin"}
        if scale not in valid:
            raise ValueError(f"unknown scale {scale!r}; choose from {sorted(valid)}")
        yscale, xscale = scale.split("-")

        fig, ax = plt.subplots(figsize=(8, 5))
        all_metrics = []
        for step_size, recorded_steps, metric_history in runs:
            time_axis = flow_time_axis(recorded_steps, step_size,
                                       self.warmup_size, self.warmup_steps)
            start, end = metric_history[0], metric_history[-1]
            label = f"step_size = {step_size} (start {start:.2e}, end {end:.2e})"
            line, = ax.plot(time_axis, metric_history, linewidth=1.2, label=label)
            ax.scatter([time_axis[0], time_axis[-1]], [start, end], color=line.get_color(), s=15, zorder=3)
            all_metrics.extend(metric_history)

        ax.set_xlabel("Time (step x step_size)")
        ax.set_ylabel("Metric to target")
        ax.set_title("Convergence: metric to target over time")
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xscale("log" if xscale == "log" else "linear")
        ax.set_yscale("log" if yscale == "log" else "linear")

        # floor at 0 only on a linear y-axis (MMD can dip slightly negative from fp error)
        if all_metrics:
            ymax = max(all_metrics)
            pad = 0.05 * abs(ymax) if ymax != 0 else 0.05
            if yscale == "lin":
                ax.set_ylim(bottom=0, top=ymax + pad)
            else:
                ax.set_ylim(top=ymax + pad)

        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "mmd_over_time.png"), dpi=150)
        plt.close(fig)

    def animate(self, which: str = "all", device: str = "cpu",
                stage_callback: Callable[[str], None] | None = None):
        # imported lazily so a run without animation never pays the rendering import cost
        from . import flow_viz
        flow_viz.render_all(self, which=which, device=device, record=self.flow_record,
                            stage_callback=stage_callback)

    def render_animation(self, which: str = "all", device: str = "cpu", report: int = 1,
                         progress_callback: Callable[[int, int, float], None] | None = None,
                         stage_callback: Callable[[str], None] | None = None):
        """Re-render the flow GIFs for an already-completed run, in place.

        The per-step particle positions the animation needs are never persisted, so we
        re-simulate the first step size (the only one run() ever captures) through the
        real optimize path — deterministic under SEED, so this reproduces the animation a
        fresh animated run would have made. Non-destructive: writes only the GIFs plus the
        manifest's `animated` flag, never the MMD curves or mmd_over_time.png.
        """
        if self.dimension < 2:
            raise ValueError("animations project two coordinates; need dimension >= 2")
        torch.manual_seed(SEED)
        size = self.step_size[0] if isinstance(self.step_size, list) else self.step_size
        self.optimize(size, device, report=report, capture=True,
                      progress_callback=progress_callback)
        self.animate(which, device, stage_callback=stage_callback)
        # Flip the manifest's `animated` flag, preserving every other key. This also bumps
        # run.json's mtime, which the summary cache keys on, so the new GIFs surface.
        path = os.path.join(self.output_dir, "run.json")
        if os.path.exists(path):
            with open(path) as f:
                manifest = json.load(f)
            manifest["animated"] = True
            with open(path, "w") as f:
                json.dump(manifest, f)
