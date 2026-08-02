"""Create the Blob vs MollMetric epsilon x step-size sweeps, one per dimension.

Usage (server must already be running on --api):

    .venv/bin/python scripts/make_moll_blob_sweeps.py            # d = 2, 3, 4
    .venv/bin/python scripts/make_moll_blob_sweeps.py --dry-run  # print, enqueue nothing
    .venv/bin/python scripts/make_moll_blob_sweeps.py -d 5       # add a dimension later
    .venv/bin/python scripts/make_moll_blob_sweeps.py --noconv   # stage A (see below)
    .venv/bin/python scripts/make_moll_blob_sweeps.py --high-eps # stage B (see below)

Stages.  The canonical epsilon ladder is the union EPSILONS | HIGH_EPSILONS.  Runs are
split so that nothing is ever computed twice:

    (default)   mollmetric + blob,  eps <= 1     -- already on disk
    --noconv    mollmetric_noconv,  eps <= 1
    --high-eps  all three variants, eps >= 2.5

scripts/compose_conv_comparison.py then splices the stages into one three-variant view per
dimension without re-running anything.

Design notes that are easy to get wrong if this is rebuilt by hand:

* target_cov is 1, not the old default of 10.  Both samplers satisfy an exact scaling
  law -- (target_cov, epsilon, step_size) = (s, e, h) behaves identically to
  (1, e/s, h/s) -- so a target_cov of 10 silently turns an epsilon cap of 1 into 0.1
  and pushes every run into the under-smoothed corner.
* flow_time holds steps * step_size constant, so each cell simulates the same interval
  and the step-size axis measures discretization error rather than run length.
* n_samples is nodes *per dimension*: auto uses n_samples ** dimension of them.  5 is
  625 nodes at d=4 (~1.1 h for that sweep) but 390,625 at d=8, which is why the high
  dimensions are not in DIMENSIONS yet.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

DIMENSIONS = [2, 3, 4]
EPSILONS = [1, 0.5, 0.25, 0.1, 0.05]
STEP_SIZES = [1, 0.5, 0.25, 0.1, 0.05]
FLOW_TIME = 100.0
N_SAMPLES = 5

BASE = {
    "name": "",
    "target_kind": "gaussian",
    "target_mean": 0.0,
    "target_cov": 1.0,
    "components": [],
    "count": 1000,
    "steps": 100,          # overridden per member via flow_time
    "step_size": 1.0,      # overridden per member by the step_size axis
    "initial": "lognormal",
    "initial_mean": 0.0,
    "initial_cov": 1.0,
    "sampler": "mollmetric",
    "epsilon": 1.0,
    "integrator": "auto",
    "n_samples": N_SAMPLES,
    "integrator_seed": None,
    "scale": "log-lin",    # MMD spans ~1e-12 to 1e-2; a linear y axis hides all of it
    "warmup_size": 0.0,
    "warmup_steps": 0,
    "report": 1,
    "device": "mps",
    "animate": False,
}

# epsilon values added by --high-eps.  The union with EPSILONS is the canonical ladder;
# 0.5 and 1 are deliberately absent so the two stages splice instead of overlapping.
HIGH_EPSILONS = [2.5, 5, 10]

MOLL = {"label": "mollmetric",
        "overrides": {"sampler": "mollmetric", "integrator": "auto",
                      "n_samples": N_SAMPLES}}
# Identical to MOLL except for outer_convolution, so any measured difference is
# attributable to exactly one field.  n_samples/integrator are inert when it is off --
# MollMetric._velocity returns the center evaluation without consulting the integrator --
# but they are kept so the two configs differ by that one field alone.
MOLL_NOCONV = {"label": "mollmetric_noconv",
               "overrides": {**MOLL["overrides"], "outer_convolution": False}}
BLOB = {"label": "blob", "overrides": {"sampler": "blob"}}

VARIANTS = [MOLL, BLOB]


def stage(noconv: bool, high_eps: bool) -> tuple[str, list[float], list[dict]]:
    """(name prefix, epsilon values, variants) for the requested stage."""
    if noconv and high_eps:
        raise SystemExit("--noconv and --high-eps are separate stages; run them one at a time")
    if noconv:
        return "moll_noconv", EPSILONS, [MOLL_NOCONV]
    if high_eps:
        return "higheps", HIGH_EPSILONS, [MOLL, MOLL_NOCONV, BLOB]
    return "moll_v_blob", EPSILONS, VARIANTS


def sweep_config(dimension: int, prefix: str, epsilons: list[float],
                 variants: list[dict]) -> dict:
    return {
        "name": f"{prefix}_T{FLOW_TIME:g}_d{dimension}",
        "base": {**BASE, "dimension": dimension},
        "mode": "cartesian",
        "axes": [{"param": "epsilon", "values": epsilons},
                 {"param": "step_size", "values": STEP_SIZES}],
        "tuples": None,
        "variants": variants,
        "flow_time": FLOW_TIME,
    }


def post(api: str, config: dict) -> dict:
    request = urllib.request.Request(
        f"{api}/api/sweeps", data=json.dumps(config).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--dimensions", type=int, nargs="+", default=DIMENSIONS)
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--noconv", action="store_true",
                        help="stage A: mollmetric with outer_convolution off, original eps")
    parser.add_argument("--high-eps", action="store_true",
                        help="stage B: all three variants at eps 2.5/5/10")
    args = parser.parse_args()

    prefix, epsilons, variants = stage(args.noconv, args.high_eps)
    steps_each = [max(1, round(FLOW_TIME / h)) for h in STEP_SIZES]
    print(f"flow time {FLOW_TIME:g} held constant; steps per step size: "
          + ", ".join(f"h={h:g} -> {n:,}" for h, n in zip(STEP_SIZES, steps_each)))
    print(f"epsilon values: {', '.join(f'{e:g}' for e in epsilons)}")
    print(f"variants: {', '.join(v['label'] for v in variants)}")

    for dimension in args.dimensions:
        config = sweep_config(dimension, prefix, epsilons, variants)
        members = len(epsilons) * len(STEP_SIZES) * len(variants)
        uses_integrator = any(v["overrides"].get("sampler") == "mollmetric"
                              and v["overrides"].get("outer_convolution", True)
                              for v in variants)
        nodes = (f"{N_SAMPLES ** dimension:,} integration nodes per with-conv mollmetric step"
                 if uses_integrator else
                 "no integration nodes: the sampler evaluates at the particles")
        print(f"\n{config['name']}: {members} members, {nodes}")
        if args.dry_run:
            print(json.dumps(config, indent=1))
            continue
        try:
            result = post(args.api, config)
        except urllib.error.HTTPError as exc:
            print(f"  failed ({exc.code}): {exc.read().decode()}", file=sys.stderr)
            return 1
        except urllib.error.URLError as exc:
            print(f"  cannot reach {args.api}: {exc.reason}\n"
                  f"  start it with: .venv/bin/uvicorn server.main:app --port 8000",
                  file=sys.stderr)
            return 1
        print(f"  queued {result['members']} runs as {result['slug']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
