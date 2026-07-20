"""Sweep orchestration: expand a param grid × sampler variants into ordinary runs."""
from __future__ import annotations
import itertools
import json
import re
from datetime import datetime
from pathlib import Path

from .jobs import manager
from .schemas import (MAX_SWEEP_MEMBERS, SWEEPABLE_PARAMS, MemberResult, RunConfig,
                      SweepConfig, SweepInfo, SweepListItem, SweepMember, SweepResults)
from .store import EXPERIMENTS_ROOT, load_manifest, slugify

SWEEPS_ROOT = EXPERIMENTS_ROOT / "_sweeps"

INT_PARAMS = {"count", "steps", "n_samples", "dimension", "warmup_steps", "report"}


def _fmt_val(v: float) -> str:
    s = f"{v:g}"
    return re.sub(r"[^A-Za-z0-9.]+", "_", s).replace(".", "p")


def member_name(sweep_slug: str, variant: str, coords: dict[str, float]) -> str:
    parts = [sweep_slug, slugify(variant)]
    parts += [f"{p}-{_fmt_val(v)}" for p, v in coords.items()]
    return "__".join(parts)


class SweepError(ValueError):
    pass


def expand(config: SweepConfig) -> tuple[str, list[SweepMember], list[RunConfig]]:
    """Expand a sweep into member descriptors + fully-resolved run configs."""
    slug = slugify(config.name)
    if not slug:
        raise SweepError("give the sweep a name")
    if (SWEEPS_ROOT / f"{slug}.json").exists():
        raise SweepError(f"sweep {slug!r} already exists")
    for ax in config.axes:
        if ax.param not in SWEEPABLE_PARAMS:
            raise SweepError(f"param {ax.param!r} is not sweepable; "
                             f"choose from {SWEEPABLE_PARAMS}")
    labels = [slugify(v.label) for v in config.variants]
    if len(set(labels)) != len(labels):
        raise SweepError("variant labels must be unique")

    total = len(config.variants)
    for ax in config.axes:
        total *= len(ax.values)
    if total > MAX_SWEEP_MEMBERS:
        raise SweepError(f"sweep expands to {total} runs, above the cap of "
                         f"{MAX_SWEEP_MEMBERS}")

    members: list[SweepMember] = []
    configs: list[RunConfig] = []
    grids = [ax.values for ax in config.axes]
    for variant in config.variants:
        for combo in itertools.product(*grids):
            coords = {ax.param: v for ax, v in zip(config.axes, combo)}
            # variant overrides first, then axis coords win over both
            merged = config.base.model_dump()
            merged.update(variant.overrides)
            for p, v in coords.items():
                merged[p] = int(v) if p in INT_PARAMS else v
            merged["name"] = member_name(slug, variant.label, coords)
            merged["animate"] = False  # never render gifs for grid members
            configs.append(RunConfig(**merged))
            members.append(SweepMember(run=merged["name"], variant=variant.label,
                                       coords=coords))
    return slug, members, configs


def save_index(slug: str, config: SweepConfig, members: list[SweepMember]) -> None:
    SWEEPS_ROOT.mkdir(parents=True, exist_ok=True)
    index = {
        "slug": slug,
        "name": config.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "base": config.base.model_dump(),
        "axes": [a.model_dump() for a in config.axes],
        "variants": [v.model_dump() for v in config.variants],
        "members": [m.model_dump(exclude={"status"}) for m in members],
    }
    (SWEEPS_ROOT / f"{slug}.json").write_text(json.dumps(index, indent=1))


def _index_path(slug: str) -> Path | None:
    p = (SWEEPS_ROOT / f"{slug}.json").resolve()
    return p if SWEEPS_ROOT.resolve() in p.parents and p.exists() else None


def load_index(slug: str) -> dict | None:
    p = _index_path(slug)
    if p is None:
        return None
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _member_status(run_name: str, job_id: str | None) -> str:
    if (EXPERIMENTS_ROOT / run_name / "run.json").exists():
        return "done"
    if job_id is not None:
        job = manager.get(job_id)
        if job is not None:
            return job.status
    return "missing"


def info(slug: str) -> SweepInfo | None:
    idx = load_index(slug)
    if idx is None:
        return None
    members = [SweepMember(**m, status=_member_status(m["run"], m.get("job_id")))
               for m in idx["members"]]
    return SweepInfo(slug=idx["slug"], name=idx["name"], created=idx["created"],
                     axes=idx["axes"], variants=idx["variants"],
                     base=RunConfig(**idx["base"]), members=members)


def list_sweeps() -> list[SweepListItem]:
    out = []
    if not SWEEPS_ROOT.exists():
        return out
    for p in sorted(SWEEPS_ROOT.glob("*.json")):
        idx = load_index(p.stem)
        if idx is None:
            continue
        counts: dict[str, int] = {}
        for m in idx["members"]:
            s = _member_status(m["run"], m.get("job_id"))
            counts[s] = counts.get(s, 0) + 1
        out.append(SweepListItem(slug=idx["slug"], name=idx["name"],
                                 created=idx["created"], total=len(idx["members"]),
                                 counts=counts))
    out.sort(key=lambda s: s.created, reverse=True)
    return out


def cancel(slug: str) -> int:
    idx = load_index(slug)
    if idx is None:
        return -1
    n = 0
    for m in idx["members"]:
        if m.get("job_id") and manager.cancel(m["job_id"]):
            n += 1
    return n


def delete(slug: str) -> tuple[list[str], bool]:
    """Remove the index file; returns (member run names, existed)."""
    p = _index_path(slug)
    if p is None:
        return [], False
    idx = load_index(slug) or {"members": []}
    p.unlink()
    return [m["run"] for m in idx["members"]], True


# ------------------------------------------------------------------- results

def _sustained_threshold_index(history: list[float], threshold: float) -> int | None:
    """Index of the first recorded point at/below threshold that never rises above
    it again (the sustained-convergence rule from Experiments/benchmark.py)."""
    idx = None
    for i, v in enumerate(history):
        if v <= threshold:
            if idx is None:
                idx = i
        else:
            idx = None
    return idx


def results(slug: str, threshold_mult: float | None,
            threshold_abs: float | None) -> SweepResults | None:
    from Sampling.experiment import flow_time_axis

    idx = load_index(slug)
    if idx is None:
        return None

    loaded = []
    for m in idx["members"]:
        man = load_manifest(m["run"])
        if man is None or not man.get("runs"):
            continue
        loaded.append((m, man))

    threshold: float | None = threshold_abs
    if threshold is None and threshold_mult is not None and loaded:
        finals = [man["runs"][0]["metric_history"][-1] for _, man in loaded
                  if man["runs"][0]["metric_history"]]
        if finals:
            threshold = threshold_mult * min(finals)

    out: list[MemberResult] = []
    for m, man in loaded:
        run0 = man["runs"][0]
        hist = run0["metric_history"]
        steps = run0["recorded_steps"]
        times = man.get("step_times_last") or []
        p = man["params"]
        final = hist[-1] if hist else None
        mean_ms = (sum(times) / len(times) * 1000) if times else None

        k_steps = k_flow = k_wall = None
        if threshold is not None and hist:
            i = _sustained_threshold_index(hist, threshold)
            if i is not None:
                k = steps[i]
                k_steps = int(k)
                axis = flow_time_axis(steps, run0["step_size"],
                                      p.get("warmup_size"), p.get("warmup_steps", 0))
                k_flow = float(axis[i])
                if times:
                    k_wall = float(sum(times[:min(k, len(times))]))

        out.append(MemberResult(run=m["run"], variant=m["variant"], coords=m["coords"],
                                final_mmd=final, mean_step_ms=mean_ms,
                                steps_to_threshold=k_steps,
                                flow_time_to_threshold=k_flow,
                                wall_clock_to_threshold=k_wall))
    return SweepResults(slug=slug, threshold=threshold, results=out)
