"""Run one experiment from a RunConfig JSON file, emitting JSONL progress on stdout.

Invoked as: python -m server.runner <config.json>
Runs in its own process so the API server stays responsive and cancel = SIGTERM.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def emit(obj: dict) -> None:
    print(json.dumps(obj), flush=True)


def main() -> int:
    with open(sys.argv[1]) as f:
        c = json.load(f)

    import Sampling.config as cfg  # heavy import inside the worker process

    out_dir = str(Path(__file__).parent.parent / "Experiments" / c["name"])
    integrator = c["integrator"] if c["sampler"] == "mollmetric" else None
    if integrator in ("auto", "sobol") and c.get("integrator_seed") is not None:
        klass = cfg.AutoIntegrator if integrator == "auto" else cfg.SobolIntegrator
        integrator = klass(n_samples=int(c["n_samples"]), seed=int(c["integrator_seed"]))

    common = dict(
        count=c["count"], steps=c["steps"], step_size=c["step_size"],
        initial=c["initial"], initial_mean=c["initial_mean"], initial_cov=c["initial_cov"],
        sampler=c["sampler"], epsilon=c["epsilon"], n_samples=c["n_samples"],
        integrator=integrator, outer_convolution=c.get("outer_convolution", True),
        output_dir=out_dir, scale=c["scale"],
        warmup_size=c["warmup_size"] if c["warmup_size"] > 0 and c["warmup_steps"] > 0
        else None,
        warmup_steps=c["warmup_steps"],
    )
    if c["target_kind"] == "gaussian":
        exp = cfg.gaussian_experiment(c["dimension"], target_mean=c["target_mean"],
                                      target_cov=c["target_cov"], **common)
    else:
        exp = cfg.mixture_experiment(
            c["dimension"],
            means=[m["mean"] for m in c["components"]],
            covs=[m["cov"] for m in c["components"]],
            weights=[m["weight"] for m in c["components"]],
            **common)

    def on_progress(step: int, total: int, mmd: float) -> None:
        emit({"type": "progress", "step": step, "total": total, "mmd": mmd})

    def on_stage(msg: str) -> None:
        emit({"type": "stage", "msg": msg})

    # --animate: re-render GIFs for an existing run in place, without re-running it.
    if "--animate" in sys.argv[2:]:
        try:
            exp.render_animation(device=c["device"], report=c["report"],
                                 progress_callback=on_progress, stage_callback=on_stage)
        except Exception as e:
            emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
            return 1
        emit({"type": "done", "final_mmd": None})
        return 0

    try:
        runs = exp.run(animate=c["animate"], device=c["device"], report=c["report"],
                       progress_callback=on_progress, stage_callback=on_stage)
    except Exception as e:  # surface the failure to the job manager, exit nonzero
        emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        return 1

    final = runs[0][2][-1] if runs and runs[0][2] else None
    emit({"type": "done", "final_mmd": final})
    return 0


if __name__ == "__main__":
    sys.exit(main())
