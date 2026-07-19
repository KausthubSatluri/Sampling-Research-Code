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

## Legacy Streamlit dashboard

Still works, same data: `.venv/bin/streamlit run dashboard.py`

## Library

`Sampling/` — samplers, targets, metrics, integrators, experiment runner.
Script entry points: `Experiments/tests.py`, `Experiments/benchmark.py`.
