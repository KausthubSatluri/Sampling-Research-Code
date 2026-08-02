"""FastAPI app: experiment browsing, background run jobs, static SPA hosting.

Dev:   .venv/bin/uvicorn server.main:app --reload --port 8000  (+ vite dev on 5173)
Daily: npm --prefix web run build, then the same uvicorn command serves everything
       at http://localhost:8000.
"""
from __future__ import annotations
import asyncio
import json
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
from Sampling.integrators import select_auto_integrator

from . import store, sweeps
from .jobs import manager
from .prefill import manifest_to_config
from .schemas import (MAX_INTEGRATION_NODES, SWEEP_PARAMS, SWEEPABLE_PARAMS,
                      DeleteRequest, JobsResponse, PrefillResponse, RenameRequest, RunConfig,
                      RunsResponse, SweepConfig, SweepInfo, SweepListItem, SweepResults)

app = FastAPI(title="Gradient Flow Lab API")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])


def _available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def integration_budget(integrator: str, n_samples: int, dimension: int) -> int:
    return n_samples if integrator == "mc" else n_samples ** dimension


# ------------------------------------------------------------------ meta

@app.get("/api/meta")
def meta(n_samples: int = 3, dimension: int = 2):
    return {
        "devices": _available_devices(),
        "samplers": ["mollmetric", "blob", "ula"],
        "integrators": ["auto", "mc", "gh", "sobol"],
        "initials": ["lognormal", "gaussian"],
        "scales": ["lin-lin", "lin-log", "log-lin", "log-log"],
        "max_integration_nodes": MAX_INTEGRATION_NODES,
        "sweepable_params": list(SWEEPABLE_PARAMS),
        "sweep_params": [p.model_dump() for p in SWEEP_PARAMS],
        "auto_resolves_to": select_auto_integrator(max(1, n_samples), max(1, dimension)),
        "defaults": RunConfig(name="").model_dump(),
    }


# ------------------------------------------------------------------ runs

@app.get("/api/runs", response_model=RunsResponse)
def list_runs():
    summaries = store.load_summaries()
    return {"runs": summaries, "legacy": store.legacy_dirs(summaries)}


@app.get("/api/runs/{name}/curves")
def run_curves(name: str):
    m = store.load_manifest(name)
    if m is None:
        raise HTTPException(404, f"no run named {name!r}")
    return {"params": m["params"], "runs": m.get("runs", [])}


@app.get("/api/runs/{name}/prefill", response_model=PrefillResponse)
def run_prefill(name: str):
    m = store.load_manifest(name)
    if m is None:
        raise HTTPException(404, f"no run named {name!r}")
    config, notes = manifest_to_config(name, m)
    return {"config": config, "notes": notes}


@app.get("/api/runs/{name}")
def run_manifest(name: str):
    m = store.load_manifest(name)
    if m is None:
        raise HTTPException(404, f"no run named {name!r}")
    return m


@app.patch("/api/runs/{old_name}")
def rename_run(old_name: str, req: RenameRequest):
    new_name = store.slugify(req.name)
    if not new_name:
        raise HTTPException(422, "give the run a name")
    if store.load_manifest(old_name) is None:
        raise HTTPException(404, f"no run named {old_name!r}")

    busy = manager.active_or_queued_names()
    if old_name in busy or new_name in busy:
        raise HTTPException(409, "source or destination run is currently executing or queued")
    if new_name != old_name and store.name_taken(new_name):
        raise HTTPException(409, f"Experiments/{new_name} already holds a run")
    if new_name == old_name:
        return {"old_name": old_name, "name": new_name}

    try:
        store.rename_run(old_name, new_name)
        try:
            sweeps.rename_member_references(old_name, new_name)
        except Exception:
            store.rename_run(new_name, old_name)
            raise
    except FileNotFoundError:
        raise HTTPException(404, f"no run named {old_name!r}")
    except FileExistsError:
        raise HTTPException(409, f"Experiments/{new_name} already exists")
    except (OSError, RuntimeError, sweeps.SweepError) as exc:
        raise HTTPException(500, f"could not rename run: {exc}") from exc
    return {"old_name": old_name, "name": new_name}


@app.delete("/api/runs")
def delete_runs(req: DeleteRequest):
    busy = manager.active_or_queued_names() & set(req.names)
    if busy:
        raise HTTPException(409, f"run(s) currently executing or queued: {sorted(busy)}")
    deleted = store.delete_runs(req.names)
    deleted_sweeps = sweeps.prune_orphaned(deleted)
    return {"deleted": deleted, "deleted_sweeps": deleted_sweeps}


@app.post("/api/runs/{name}/animate")
def animate_run(name: str):
    """Re-render flow-animation GIFs for an already-completed run, in place.

    The trajectory is not persisted, so this re-simulates from the stored config as a
    background job (deterministic under SEED). Skips _validate on purpose: the run dir
    already exists and the config already ran once, so name-taken / budget / device
    checks would be wrong here.
    """
    manifest = store.load_manifest(name)
    if manifest is None:
        raise HTTPException(404, f"no run named {name!r} (needs a run.json manifest)")
    if name in manager.active_or_queued_names():
        raise HTTPException(409, "run is currently executing or queued")
    config, _notes = manifest_to_config(name, manifest)
    config = config.model_copy(update={"name": name, "animate": True})
    if config.dimension < 2:
        raise HTTPException(422, "animations project two coordinates; need dimension >= 2")
    job = manager.submit(config, mode="animate")
    return {"id": job.id}


@app.get("/api/artifacts/{name}/{filename}")
def artifact(name: str, filename: str):
    f = store.artifact_path(name, filename)
    if f is None:
        raise HTTPException(404, "no such artifact")
    return FileResponse(f)


# ------------------------------------------------------------------ jobs

def _validate(config: RunConfig) -> RunConfig:
    slug = store.slugify(config.name)
    if not slug:
        raise HTTPException(422, "give the run a name")
    if store.name_taken(slug) or slug in manager.active_or_queued_names():
        raise HTTPException(409, f"Experiments/{slug} already holds or will hold a run")
    if config.device not in _available_devices():
        raise HTTPException(422, f"device {config.device!r} not available on this machine")
    if (config.sampler == "mollmetric" and config.outer_convolution
            and config.integrator != "mc"):
        nodes = integration_budget(config.integrator, config.n_samples, config.dimension)
        if nodes > MAX_INTEGRATION_NODES:
            raise HTTPException(422, f"integration requires {nodes:,} nodes, above the "
                                     f"limit of {MAX_INTEGRATION_NODES:,}")
    if config.target_kind == "mixture" and not config.components:
        raise HTTPException(422, "mixture target needs at least one component")
    return config.model_copy(update={"name": slug})


@app.post("/api/jobs")
def create_job(config: RunConfig):
    job = manager.submit(_validate(config))
    return {"id": job.id}


@app.get("/api/jobs", response_model=JobsResponse)
def list_jobs():
    return manager.snapshot()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    if not manager.cancel(job_id):
        raise HTTPException(409, "job not found or already finished")
    return {"cancelled": job_id}


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str):
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")

    async def stream():
        last_version = -1
        while True:
            if job.version != last_version:
                last_version = job.version
                yield f"data: {job.info().model_dump_json()}\n\n"
                if job.status in ("done", "failed", "cancelled"):
                    return
            await asyncio.sleep(0.25)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


# ------------------------------------------------------------------ sweeps

@app.post("/api/sweeps")
def create_sweep(config: SweepConfig):
    try:
        expansion = sweeps.expand(config)
    except sweeps.SweepError as e:
        raise HTTPException(422, str(e))
    # all-or-nothing validation before any enqueue; name the offending member so a
    # rejected sweep (e.g. an over-budget integration node count) is actionable.
    validated = []
    for member, rc in zip(expansion.members, expansion.configs):
        try:
            validated.append(_validate(rc))
        except HTTPException as exc:
            raise HTTPException(exc.status_code, f"member {member.run!r}: {exc.detail}")
    # Persist descriptors before the first enqueue.  A fast child can otherwise
    # finish before its sweep (and job id) is visible to API readers.
    sweeps.save_index(config, expansion)
    for offset, (member, rc) in enumerate(zip(expansion.members, validated)):
        try:
            job_id = manager.submit(rc).id
            member.job_id = job_id
            sweeps.record_submission(expansion.slug, member.run, job_id=job_id)
        except Exception as exc:
            message = f"enqueue failed: {type(exc).__name__}: {exc}"
            sweeps.record_submission(expansion.slug, member.run, error=message)
            for remaining in expansion.members[offset + 1:]:
                sweeps.record_submission(expansion.slug, remaining.run,
                                         error="not enqueued because an earlier member failed")
            raise HTTPException(500, message)
    return {"slug": expansion.slug, "members": len(expansion.members)}


@app.get("/api/sweeps", response_model=list[SweepListItem])
def list_sweeps():
    return sweeps.list_sweeps()


@app.get("/api/sweeps/{slug}", response_model=SweepInfo)
def sweep_info(slug: str):
    s = sweeps.info(slug)
    if s is None:
        raise HTTPException(404, f"no sweep named {slug!r}")
    return s


@app.get("/api/sweeps/{slug}/results", response_model=SweepResults)
def sweep_results(slug: str, threshold_mult: float | None = 2.0,
                  threshold_abs: float | None = None):
    r = sweeps.results(slug, threshold_mult, threshold_abs)
    if r is None:
        raise HTTPException(404, f"no sweep named {slug!r}")
    return r


@app.post("/api/sweeps/{slug}/cancel")
def cancel_sweep(slug: str):
    n = sweeps.cancel(slug)
    if n < 0:
        raise HTTPException(404, f"no sweep named {slug!r}")
    return {"cancelled_members": n}


@app.delete("/api/sweeps/{slug}")
def delete_sweep(slug: str, with_runs: bool = False):
    # A composed sweep only points at runs owned by other sweeps, so deleting "with runs"
    # here would destroy those sweeps' data too.  Refuse before anything is dropped.
    if with_runs:
        index = sweeps.load_index(slug)
        if index is not None and index.get("composed"):
            raise HTTPException(422,
                f"{slug!r} is a composed view whose runs belong to other sweeps; "
                f"deleting them here would break those. Delete the index alone "
                f"(with_runs=false), or delete the source sweeps directly.")
    # Cancel member jobs before dropping the index. sweeps.cancel reads the index
    # to find each member's job id, so it must run first; otherwise queued/running
    # members outlive the deleted sweep as orphaned jobs in the shared queue.
    cancelled = sweeps.cancel(slug)
    member_runs, existed = sweeps.delete(slug)
    if not existed:
        raise HTTPException(404, f"no sweep named {slug!r}")
    deleted_runs: list[str] = []
    if with_runs:
        busy = manager.active_or_queued_names() & set(member_runs)
        deleted_runs = store.delete_runs([n for n in member_runs if n not in busy])
    return {"deleted_sweep": slug, "deleted_runs": deleted_runs,
            "cancelled_members": max(cancelled, 0)}


# ------------------------------------------------------------------ SPA

DIST = REPO_ROOT / "web" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        # client-side routes (e.g. /sweeps/foo) all resolve to the SPA shell
        f = DIST / path
        if path and f.is_file():
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
