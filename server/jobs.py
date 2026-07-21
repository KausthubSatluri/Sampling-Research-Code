"""Depth-1 background job queue running server.runner subprocesses."""
from __future__ import annotations
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path

from .schemas import RunConfig, JobInfo
from .store import EXPERIMENTS_ROOT

REPO_ROOT = Path(__file__).parent.parent
RECENT_LIMIT = 20


from typing import Literal

JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]


class Job:
    def __init__(self, config: RunConfig, mode: str = "run"):
        self.id = uuid.uuid4().hex[:12]
        self.config = config
        self.mode = mode            # "run" or "animate" (re-render GIFs for an existing run)
        self.status: JobStatus = "queued"
        self.step = 0
        self.total = config.steps
        self.mmd: float | None = None
        self.stage: str | None = None
        self.error: str | None = None
        self.created = datetime.now().isoformat(timespec="seconds")
        self.curve_steps: list[int] = []
        self.curve_mmd: list[float] = []
        self.proc: subprocess.Popen | None = None
        self.cancel_requested = False
        self.version = 0            # bumped on every update; SSE clients poll this
        self.cond = threading.Condition()

    def update(self, **kw) -> None:
        with self.cond:
            for k, v in kw.items():
                setattr(self, k, v)
            self.version += 1
            self.cond.notify_all()

    def info(self) -> JobInfo:
        return JobInfo(id=self.id, name=self.config.name, status=self.status,
                       config=self.config, step=self.step, total=self.total,
                       mmd=self.mmd, stage=self.stage, error=self.error,
                       created=self.created, curve_steps=self.curve_steps,
                       curve_mmd=self.curve_mmd)


class JobManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.queue: deque[Job] = deque()
        self.current: Job | None = None
        self.recent: deque[Job] = deque(maxlen=RECENT_LIMIT)
        self.jobs: dict[str, Job] = {}
        self.wake = threading.Event()
        threading.Thread(target=self._worker, daemon=True).start()

    # ------------------------------------------------------------- public API
    def submit(self, config: RunConfig, mode: str = "run") -> Job:
        job = Job(config, mode=mode)
        with self.lock:
            self.jobs[job.id] = job
            self.queue.append(job)
        self.wake.set()
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        with self.lock:
            if job.status == "queued":
                self.queue.remove(job)
                job.update(status="cancelled")
                self.recent.appendleft(job)
                return True
        if job.status == "running":
            job.cancel_requested = True
            if job.proc is not None:
                job.proc.terminate()
            return True
        return False

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "current": self.current.info() if self.current else None,
                "queued": [j.info() for j in self.queue],
                "recent": [j.info() for j in self.recent],
            }

    def active_or_queued_names(self) -> set[str]:
        with self.lock:
            names = {j.config.name for j in self.queue}
            if self.current is not None:
                names.add(self.current.config.name)
        return names

    # ---------------------------------------------------------------- worker
    def _worker(self) -> None:
        while True:
            self.wake.wait()
            while True:
                with self.lock:
                    if not self.queue:
                        self.wake.clear()
                        break
                    job = self.queue.popleft()
                    self.current = job
                try:
                    self._run(job)
                except Exception as exc:
                    # Keep this serial worker alive: one unexpected job-manager
                    # failure must not strand every later queued run.
                    job.update(status="failed", stage=None,
                               error=f"{type(exc).__name__}: {exc}")
                finally:
                    with self.lock:
                        self.current = None
                        self.recent.appendleft(job)

    def _run(self, job: Job) -> None:
        job.update(status="running")
        fd, cfg_name = tempfile.mkstemp(suffix=".json", prefix="runcfg_")
        # mkstemp returns an open descriptor.  Closing it before write_text is
        # required on Windows, where the second open otherwise can fail.
        os.close(fd)
        cfg_file = Path(cfg_name)
        cfg_file.write_text(job.config.model_dump_json())
        out_dir = EXPERIMENTS_ROOT / job.config.name
        cmd = [sys.executable, "-m", "server.runner", str(cfg_file)]
        if job.mode == "animate":
            cmd.append("--animate")
        try:
            job.proc = subprocess.Popen(
                cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True)
            assert job.proc.stdout is not None and job.proc.stderr is not None
            stderr_lines: list[str] = []

            def read_stdout() -> None:
                for line in job.proc.stdout:
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # library prints (e.g. "Starting Run") ride the same pipe
                    if msg.get("type") == "progress":
                        job.curve_steps.append(msg["step"])
                        job.curve_mmd.append(msg["mmd"])
                        job.update(step=msg["step"], total=msg["total"], mmd=msg["mmd"])
                    elif msg.get("type") == "stage":
                        job.update(stage=msg["msg"])
                    elif msg.get("type") == "error":
                        job.update(error=msg["message"])

            def read_stderr() -> None:
                stderr_lines.extend(job.proc.stderr)

            stdout_reader = threading.Thread(target=read_stdout, daemon=True)
            stderr_reader = threading.Thread(target=read_stderr, daemon=True)
            stdout_reader.start()
            stderr_reader.start()
            code = job.proc.wait()
            stdout_reader.join()
            stderr_reader.join()
            stderr = "".join(stderr_lines)
            if job.cancel_requested:
                # a terminated run leaves no manifest; remove the partial dir
                if out_dir.exists() and not (out_dir / "run.json").exists():
                    shutil.rmtree(out_dir, ignore_errors=True)
                job.update(status="cancelled", stage=None)
            elif code == 0:
                job.update(status="done", stage=None)
            else:
                err = job.error or stderr.strip().splitlines()[-1:] or "runner failed"
                job.update(status="failed", stage=None,
                           error=err if isinstance(err, str) else " ".join(err))
        except Exception as e:
            job.update(status="failed", error=f"{type(e).__name__}: {e}")
        finally:
            if job.proc is not None:
                if job.proc.stdout is not None:
                    job.proc.stdout.close()
                if job.proc.stderr is not None:
                    job.proc.stderr.close()
            job.proc = None
            cfg_file.unlink(missing_ok=True)


manager = JobManager()
