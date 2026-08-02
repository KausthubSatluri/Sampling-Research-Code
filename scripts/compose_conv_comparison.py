"""Splice the already-computed sweeps into one three-variant view per dimension.

Usage (no server needed -- this only reads and writes sweep indices):

    .venv/bin/python scripts/compose_conv_comparison.py
    .venv/bin/python scripts/compose_conv_comparison.py --dry-run
    .venv/bin/python scripts/compose_conv_comparison.py --force   # replace existing

Nothing is executed.  A sweep member is only a pointer: sweeps.results() resolves
member["run"] straight to Experiments/<run>/run.json, and _member_status reports "done"
from that file existing, with no job_id and no requirement that the run name match the
sweep slug.  So a hand-composed index can reference runs produced by *other* sweeps, which
is what lets the three variants share one grid without recomputing 150 runs.

Sources, per dimension (see scripts/make_moll_blob_sweeps.py for how each was produced):

    moll_v_blob_T100_d<N>   mollmetric + blob,  eps <= 1
    moll_noconv_T100_d<N>   mollmetric_noconv,  eps <= 1        (--noconv)
    higheps_T100_d<N>       all three variants, eps >= 2.5      (--high-eps)

The composed index is marked "composed": true, which server.main.delete_sweep refuses to
delete with_runs=true -- those runs belong to the sources.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from server import sweeps
from server.store import EXPERIMENTS_ROOT

DIMENSIONS = [2, 3, 4]
FLOW_TIME = 100
# label -> the variant labels in each source sweep that feed it.  The two mollmetric
# labels differ between sources only because the high-eps sweep names all three
# explicitly, so the mapping is identity except where a source omits a variant.
VARIANT_LABELS = ["mollmetric", "mollmetric_noconv", "blob"]


def sources(dimension: int) -> list[str]:
    return [f"moll_v_blob_T{FLOW_TIME:g}_d{dimension}",
            f"moll_noconv_T{FLOW_TIME:g}_d{dimension}",
            f"higheps_T{FLOW_TIME:g}_d{dimension}"]


def compose(dimension: int) -> tuple[dict, list[str]]:
    """Build one composed index; returns (index, missing run names)."""
    slugs = sources(dimension)
    indices = {}
    for slug in slugs:
        index = sweeps.load_index(slug)
        if index is None:
            raise SystemExit(f"missing source sweep {slug!r}; run the stage that "
                             f"produces it first (see this file's docstring)")
        indices[slug] = index

    members: list[dict] = []
    seen: set[tuple[str, float, float]] = set()
    missing: list[str] = []
    epsilons: set[float] = set()
    step_sizes: set[float] = set()

    for slug in slugs:
        for member in indices[slug]["members"]:
            label = member["variant"]
            if label not in VARIANT_LABELS:
                raise SystemExit(f"{slug!r} has unexpected variant {label!r}")
            coords = member["coords"]
            key = (label, coords["epsilon"], coords["step_size"])
            if key in seen:
                raise SystemExit(
                    f"duplicate cell {key} appears in more than one source sweep; the "
                    f"stages are meant to cover disjoint epsilon ranges")
            seen.add(key)
            if not (EXPERIMENTS_ROOT / member["run"] / "run.json").exists():
                missing.append(member["run"])
                continue
            # job_id is deliberately dropped: the composed view must not be able to
            # cancel, or report the status of, jobs it does not own.
            members.append({"run": member["run"], "variant": label, "coords": coords})
            epsilons.add(coords["epsilon"])
            step_sizes.add(coords["step_size"])

    base = dict(indices[slugs[0]]["base"])
    index = {
        "slug": f"conv_vs_noconv_T{FLOW_TIME:g}_d{dimension}",
        "name": f"conv_vs_noconv_T{FLOW_TIME:g}_d{dimension}",
        "created": indices[slugs[-1]]["created"],
        "mode": "cartesian",
        "composed": True,
        "composed_from": slugs,
        "base": base,
        # The heatmap takes its rows and columns from these, so they must be the union
        # across sources rather than any single source's list.
        "axes": [{"param": "epsilon", "values": sorted(epsilons)},
                 {"param": "step_size", "values": sorted(step_sizes)}],
        "tuples": None,
        "flow_time": float(FLOW_TIME),
        "variants": [{"label": "mollmetric", "overrides": {"outer_convolution": True}},
                     {"label": "mollmetric_noconv",
                      "overrides": {"outer_convolution": False}},
                     {"label": "blob", "overrides": {"sampler": "blob"}}],
        "members": members,
    }
    return index, missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--dimensions", type=int, nargs="+", default=DIMENSIONS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="replace a composed index that already exists")
    args = parser.parse_args()

    for dimension in args.dimensions:
        index, missing = compose(dimension)
        if missing:
            raise SystemExit(
                f"d={dimension}: {len(missing)} referenced runs have no run.json, so the "
                f"view would be full of holes. Wait for the sweeps to finish. "
                f"First few: {missing[:3]}")
        slug = index["slug"]
        counts = {label: sum(1 for m in index["members"] if m["variant"] == label)
                  for label in VARIANT_LABELS}
        print(f"{slug}: {len(index['members'])} members "
              + ", ".join(f"{k}={v}" for k, v in counts.items()))
        print(f"  epsilon axis: {index['axes'][0]['values']}")
        print(f"  step_size axis: {index['axes'][1]['values']}")
        if args.dry_run:
            continue
        if sweeps.load_index(slug) is not None and not args.force:
            print(f"  {slug} already exists; pass --force to replace", file=sys.stderr)
            return 1
        # reuse the atomic temp-then-replace so a concurrent reader never sees a
        # partially written index
        sweeps._write_index(slug, index)
        print(f"  wrote Experiments/_sweeps/{slug}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
