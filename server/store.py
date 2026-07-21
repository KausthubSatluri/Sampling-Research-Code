"""Run store: summaries and curves from Experiments/*/run.json (shared with Streamlit)."""
from __future__ import annotations
import json
import re
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
EXPERIMENTS_ROOT = REPO_ROOT / "Experiments"
PLOT_ARTIFACTS = ("mmd_over_time.png", "flow_landscape_2d.png", "flow_landscape_2d.gif",
                  "coord_morph.png", "coord_morph.gif")

# (path, mtime) -> parsed summary; a new/changed run re-parses one file only
_summary_cache: dict[tuple[str, float], dict | None] = {}


def _load_one(path: Path, mtime: float) -> dict | None:
    key = (str(path), mtime)
    if key in _summary_cache:
        return _summary_cache[key]
    try:
        m = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        _summary_cache[key] = None
        return None
    d = path.parent
    first = m["runs"][0] if m.get("runs") else None
    times = m.get("step_times_last") or []
    _summary_cache[key] = {
        "name": d.name,
        "params": m["params"],
        "created": m.get("created", ""),
        "animated": m.get("animated", False),
        "final_mmd": (first["metric_history"][-1]
                      if first and first["metric_history"] else None),
        "steps_run": len(times),
        "mean_step_ms": (sum(times) / len(times) * 1000) if times else None,
        "artifacts": sorted(f.name for f in d.iterdir() if f.name in PLOT_ARTIFACTS),
    }
    return _summary_cache[key]


def load_summaries() -> list[dict]:
    out = []
    for p in EXPERIMENTS_ROOT.glob("*/run.json"):
        s = _load_one(p, p.stat().st_mtime)
        if s:
            out.append(s)
    out.sort(key=lambda r: r.get("created", ""), reverse=True)
    return out


def legacy_dirs(summaries: list[dict]) -> list[str]:
    with_manifest = {s["name"] for s in summaries}
    return sorted(p.name for p in EXPERIMENTS_ROOT.glob("*/")
                  if p.name not in with_manifest
                  and any((p / a).exists() for a in PLOT_ARTIFACTS))


def load_manifest(name: str) -> dict | None:
    p = _run_dir(name)
    if p is None or not (p / "run.json").exists():
        return None
    try:
        return json.loads((p / "run.json").read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _run_dir(name: str) -> Path | None:
    """Resolve a run name to its directory, refusing anything outside Experiments/."""
    d = (EXPERIMENTS_ROOT / name).resolve()
    if EXPERIMENTS_ROOT.resolve() not in d.parents:
        return None
    return d


def artifact_path(name: str, filename: str) -> Path | None:
    if filename not in PLOT_ARTIFACTS:
        return None
    d = _run_dir(name)
    if d is None:
        return None
    f = d / filename
    return f if f.exists() else None


def delete_runs(names: list[str]) -> list[str]:
    deleted = []
    for n in names:
        d = _run_dir(n)
        if d is not None and d.exists():
            shutil.rmtree(d)
            deleted.append(n)
    return deleted


def rename_run(old_name: str, new_name: str) -> None:
    """Atomically move a completed run directory to a new identifier."""
    source = _run_dir(old_name)
    target = _run_dir(new_name)
    if source is None or not (source / "run.json").exists():
        raise FileNotFoundError(old_name)
    if target is None:
        raise ValueError(f"invalid run name {new_name!r}")
    if source == target:
        return
    if target.exists():
        raise FileExistsError(new_name)
    source.rename(target)

    # The cache is path-keyed, so stale entries are harmless, but evicting the old
    # path keeps repeated renames from retaining unreachable summaries.
    old_prefix = str(source / "run.json")
    for key in [key for key in _summary_cache if key[0] == old_prefix]:
        _summary_cache.pop(key, None)


def slugify(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")


def name_taken(slug: str) -> bool:
    d = EXPERIMENTS_ROOT / slug
    return (d / "run.json").exists() or any((d / a).exists() for a in PLOT_ARTIFACTS)


def next_free_name(base: str) -> str:
    base = re.sub(r"_v\d+$", "", base)
    n = 2
    while (EXPERIMENTS_ROOT / f"{base}_v{n}").exists():
        n += 1
    return f"{base}_v{n}"
