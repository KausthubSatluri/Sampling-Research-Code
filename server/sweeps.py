"""Sweep orchestration: expand a param grid × sampler variants into ordinary runs."""
from __future__ import annotations
import itertools
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .jobs import manager
from pydantic import ValidationError

from .schemas import (INT_PARAMS, MAX_RUN_STEPS, MAX_SWEEP_MEMBERS, SWEEPABLE_PARAMS,
                      MemberResult, RunConfig, SweepAxis, SweepConfig, SweepInfo,
                      SweepListItem, SweepMember, SweepMode, SweepResults)
from .store import EXPERIMENTS_ROOT, load_manifest, slugify

SWEEPS_ROOT = EXPERIMENTS_ROOT / "_sweeps"


def _fmt_val(v: float) -> str:
    s = f"{v:g}"
    return re.sub(r"[^A-Za-z0-9.]+", "_", s).replace(".", "p")


def member_name(sweep_slug: str, variant: str,
                coords: dict[str, int | float]) -> str:
    parts = [sweep_slug, slugify(variant)]
    parts += [f"{p}-{_fmt_val(v)}" for p, v in coords.items()]
    return "__".join(parts)


class SweepError(ValueError):
    pass


def normalize_param_value(param: str, value: float) -> int | float:
    if not math.isfinite(value):
        raise SweepError(f"{param} requires a finite value; received {value}")
    if param in INT_PARAMS:
        if not float(value).is_integer():
            raise SweepError(f"{param} requires an integer value; received {value}")
        return int(value)
    return float(value)


def _stable_unique(values):
    return list(dict.fromkeys(values))


def coordinate_points(
    config: SweepConfig,
) -> tuple[list[SweepAxis], list[dict[str, int | float]]]:
    if config.mode == "cartesian":
        params = [axis.param for axis in config.axes]
        if len(set(params)) != len(params):
            raise SweepError("sweep parameters must be distinct")
        axes = []
        for axis in config.axes:
            if axis.param not in SWEEPABLE_PARAMS:
                raise SweepError(f"param {axis.param!r} is not sweepable; "
                                 f"choose from {SWEEPABLE_PARAMS}")
            axes.append(SweepAxis(
                param=axis.param,
                values=[normalize_param_value(axis.param, value)
                        for value in axis.values],
            ))
        points = [dict(zip(params, combo))
                  for combo in itertools.product(*(axis.values for axis in axes))]
    else:
        assert config.tuples is not None
        params = list(config.tuples.params)
        if params[0] == params[1]:
            raise SweepError("tuple sweep parameters must be distinct")
        for param in params:
            if param not in SWEEPABLE_PARAMS:
                raise SweepError(f"param {param!r} is not sweepable; "
                                 f"choose from {SWEEPABLE_PARAMS}")
        points = [
            {params[0]: normalize_param_value(params[0], row[0]),
             params[1]: normalize_param_value(params[1], row[1])}
            for row in config.tuples.values
        ]
        axes = [SweepAxis(param=param,
                          values=_stable_unique(point[param] for point in points))
                for param in params]

    keys = [tuple(point.items()) for point in points]
    if len(keys) != len(set(keys)):
        raise SweepError("sweep coordinate points must be unique")
    return axes, points


@dataclass
class SweepExpansion:
    slug: str
    mode: SweepMode
    axes: list[SweepAxis]
    points: list[dict[str, int | float]]
    members: list[SweepMember]
    configs: list[RunConfig]


def expand(config: SweepConfig) -> SweepExpansion:
    """Expand a sweep into member descriptors + fully-resolved run configs."""
    slug = slugify(config.name)
    if not slug:
        raise SweepError("give the sweep a name")
    if (SWEEPS_ROOT / f"{slug}.json").exists():
        raise SweepError(f"sweep {slug!r} already exists")
    labels = [slugify(v.label) for v in config.variants]
    if any(not label for label in labels):
        raise SweepError("variant labels must not be empty")
    if len(set(labels)) != len(labels):
        raise SweepError("variant labels must be unique")

    axes, points = coordinate_points(config)
    total = len(config.variants) * len(points)
    if total > MAX_SWEEP_MEMBERS:
        raise SweepError(f"sweep expands to {total} runs, above the cap of "
                         f"{MAX_SWEEP_MEMBERS}")

    members: list[SweepMember] = []
    configs: list[RunConfig] = []
    for variant in config.variants:
        for coords in points:
            # variant overrides first, then axis coords win over both
            merged = config.base.model_dump()
            merged.update(variant.overrides)
            merged.update(coords)
            # Derived last, so it sees the axis value of step_size rather than the base
            # one: steps and step_size counteract to keep total flow time constant.
            if config.flow_time is not None:
                steps = max(1, round(config.flow_time / merged["step_size"]))
                if steps > MAX_RUN_STEPS:
                    raise SweepError(
                        f"flow_time {config.flow_time:g} at step_size "
                        f"{merged['step_size']:g} needs {steps:,} steps, above the cap "
                        f"of {MAX_RUN_STEPS:,}")
                merged["steps"] = steps
            merged["name"] = member_name(slug, variant.label, coords)
            merged["animate"] = False  # never render gifs for grid members
            try:
                configs.append(RunConfig(**merged))
            except ValidationError as exc:
                raise SweepError(f"invalid sweep member {merged['name']!r}: {exc}") from exc
            members.append(SweepMember(run=merged["name"], variant=variant.label,
                                       coords=coords))
    names = [member.run for member in members]
    if len(names) != len(set(names)):
        raise SweepError("generated sweep member names are not unique")
    return SweepExpansion(slug, config.mode, axes, points, members, configs)


def save_index(config: SweepConfig, expansion: SweepExpansion) -> None:
    SWEEPS_ROOT.mkdir(parents=True, exist_ok=True)
    index = {
        "slug": expansion.slug,
        "name": config.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "mode": expansion.mode,
        "base": config.base.model_dump(),
        "axes": [a.model_dump() for a in expansion.axes],
        "tuples": config.tuples.model_dump() if config.tuples is not None else None,
        "flow_time": config.flow_time,
        "variants": [v.model_dump() for v in config.variants],
        "members": [m.model_dump(exclude={"status"}) for m in expansion.members],
    }
    _write_index(expansion.slug, index)


def _write_index(slug: str, index: dict) -> None:
    """Atomically replace an index so readers never observe a partial sweep."""
    SWEEPS_ROOT.mkdir(parents=True, exist_ok=True)
    path = SWEEPS_ROOT / f"{slug}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(index, indent=1))
    temp.replace(path)


def record_submission(slug: str, run: str, job_id: str | None = None,
                      error: str | None = None) -> None:
    """Persist a member enqueue outcome immediately after it is known."""
    index = load_index(slug)
    if index is None:
        raise SweepError(f"cannot record submission for missing sweep {slug!r}")
    for member in index["members"]:
        if member["run"] == run:
            if job_id is not None:
                member["job_id"] = job_id
            if error is not None:
                member["error"] = error
            _write_index(slug, index)
            return
    raise SweepError(f"cannot record submission for unknown run {run!r}")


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
    if job_id is not None:
        job = manager.get(job_id)
        if job is not None:
            # Do not hide a terminal queue failure merely because a child left a
            # partial manifest behind.
            if job.status in {"failed", "cancelled"}:
                return job.status
            if (EXPERIMENTS_ROOT / run_name / "run.json").exists():
                return "done"
            return job.status
    if (EXPERIMENTS_ROOT / run_name / "run.json").exists():
        return "done"
    return "missing"


def _member_error(member: dict) -> str | None:
    job_id = member.get("job_id")
    if job_id is not None:
        job = manager.get(job_id)
        if job is not None and job.error:
            return job.error
    return member.get("error")


def info(slug: str) -> SweepInfo | None:
    idx = load_index(slug)
    if idx is None:
        return None
    members = [SweepMember(**{**m, "status": _member_status(m["run"], m.get("job_id")),
                              "error": _member_error(m)})
               for m in idx["members"]]
    return SweepInfo(slug=idx["slug"], name=idx["name"], created=idx["created"],
                     mode=idx.get("mode", "cartesian"), axes=idx["axes"],
                     tuples=idx.get("tuples"), variants=idx["variants"],
                     base=RunConfig(**idx["base"]), members=members,
                     flow_time=idx.get("flow_time"))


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


def rename_member_references(old_name: str, new_name: str) -> list[str]:
    """Replace a run identifier in every sweep index, rolling back on failure."""
    if not SWEEPS_ROOT.exists() or old_name == new_name:
        return []

    changes: list[tuple[Path, str, dict]] = []
    for path in sorted(SWEEPS_ROOT.glob("*.json")):
        try:
            original = path.read_text()
            index = json.loads(original)
        except (json.JSONDecodeError, OSError) as exc:
            raise SweepError(f"cannot safely update sweep index {path.name!r}") from exc
        matched = False
        for member in index.get("members", []):
            if member.get("run") == old_name:
                member["run"] = new_name
                matched = True
        if matched:
            changes.append((path, original, index))

    written: list[tuple[Path, str]] = []
    try:
        for path, original, index in changes:
            _write_index(path.stem, index)
            written.append((path, original))
    except Exception:
        rollback_errors = []
        for path, original in reversed(written):
            try:
                temp = path.with_suffix(".tmp")
                temp.write_text(original)
                temp.replace(path)
            except OSError as exc:
                rollback_errors.append(exc)
        if rollback_errors:
            raise RuntimeError("failed to restore sweep indexes after rename failure") \
                from rollback_errors[0]
        raise
    return [path.stem for path, _original, _index in changes]


def prune_orphaned(deleted_runs: list[str]) -> list[str]:
    """Drop sweep indices left dangling after their runs were deleted.

    Only sweeps that contained one of ``deleted_runs`` are considered, and a sweep
    is removed only when none of its members survive: no member still has a
    run.json on disk and none is queued or running.  This keeps sweeps that are
    still executing or only partially deleted.  Returns the removed slugs."""
    if not SWEEPS_ROOT.exists():
        return []
    deleted = set(deleted_runs)
    active = manager.active_or_queued_names()
    removed: list[str] = []
    for p in sorted(SWEEPS_ROOT.glob("*.json")):
        idx = load_index(p.stem)
        if idx is None:
            continue
        member_runs = [m["run"] for m in idx["members"]]
        if deleted.isdisjoint(member_runs):
            continue
        survives = any((EXPERIMENTS_ROOT / run / "run.json").exists() or run in active
                       for run in member_runs)
        if not survives:
            p.unlink(missing_ok=True)
            removed.append(idx["slug"])
    return removed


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
