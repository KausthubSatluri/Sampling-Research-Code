# Gradient Flow Lab

Particle-based sampling experiments (ULA / Blob / MollMetric) with a web dashboard.

## Web app (FastAPI + React)

Daily use — one command, everything at http://localhost:8000:

```sh
.venv/bin/uvicorn server.main:app --port 8000
```

Runs launched from the app execute as background jobs (one at a time, cancellable);
you can close the tab and come back. Results land in `Experiments/<name>/run.json`
plus the usual plots/gifs.

After changing frontend code, rebuild once:

```sh
npm --prefix web run build
```

Frontend development (hot reload at http://localhost:5173, API proxied to :8000):

```sh
npm --prefix web run dev
```

### Parameter sweeps

The sweep builder supports two combination modes:

- **Full grid** (the default) runs the Cartesian product of one or two parameter
  axes. For example, three `epsilon` values and four `step_size` values produce
  `3 x 4 x number of variants` runs.
- **Paired tuple sweep** runs only the explicitly entered pairs. For example,
  `(0.1, 0.001)`, `(0.25, 0.005)`, and `(0.5, 0.01)` produce
  `3 x number of variants` runs. Tuple order does not interpolate values or add
  combinations between rows.

Every configured variant is evaluated at every selected grid point or tuple.
Tuple sweeps may therefore leave gaps in the two-dimensional heatmap; blank
cells are combinations that were not run and cannot be opened.

The API continues to interpret sweep requests without a `mode` field as full
grids. A paired tuple request uses `"mode": "tuples"`, an empty `axes` list,
and an explicit tuple specification:

```json
{
  "name": "epsilon_step_pairs",
  "mode": "tuples",
  "axes": [],
  "tuples": {
    "params": ["epsilon", "step_size"],
    "values": [[0.1, 0.001], [0.25, 0.005], [0.5, 0.01]]
  },
  "base": { "...": "existing run configuration" },
  "variants": [
    { "label": "baseline", "overrides": {} },
    { "label": "modified", "overrides": {} }
  ]
}
```

## Legacy Streamlit dashboard

Still works, same data: `.venv/bin/streamlit run dashboard.py`

## Library

`Sampling/` — samplers, targets, metrics, integrators, experiment runner.
Script entry points: `Experiments/tests.py`, `Experiments/benchmark.py`.
