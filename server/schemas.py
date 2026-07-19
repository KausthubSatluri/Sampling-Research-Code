from __future__ import annotations
from typing import Literal, Optional

from pydantic import BaseModel, Field

MAX_INTEGRATION_NODES = 390_625


class MixtureComponent(BaseModel):
    mean: float
    cov: float = Field(gt=0)
    weight: float = Field(gt=0)


class RunConfig(BaseModel):
    """Exactly the factory kwargs plus run() options — the job contract."""
    name: str
    target_kind: Literal["gaussian", "mixture"] = "gaussian"
    target_mean: float = 0.0
    target_cov: float = Field(default=10.0, gt=0)
    components: list[MixtureComponent] = []
    dimension: int = Field(default=2, ge=1, le=100)
    count: int = Field(default=10_000, ge=10, le=100_000)
    steps: int = Field(default=100, ge=1, le=100_000)
    step_size: float = Field(default=1.0, gt=0)
    initial: Literal["lognormal", "gaussian"] = "lognormal"
    initial_mean: float = 0.0
    initial_cov: float = Field(default=1.0, gt=0)
    sampler: Literal["mollmetric", "blob", "ula"] = "mollmetric"
    epsilon: float = Field(default=1.0, gt=0)
    integrator: Literal["auto", "mc", "gh", "sobol"] = "auto"
    n_samples: int = Field(default=3, ge=1, le=100_000)
    integrator_seed: Optional[int] = None
    scale: Literal["lin-lin", "lin-log", "log-lin", "log-log"] = "lin-lin"
    warmup_size: float = 0.0
    warmup_steps: int = 0
    report: int = Field(default=1, ge=1)
    device: str = "cpu"
    animate: bool = False


class RunSummary(BaseModel):
    name: str
    params: dict
    created: str
    animated: bool
    final_mmd: float | None
    steps_run: int
    mean_step_ms: float | None
    artifacts: list[str]


class RunsResponse(BaseModel):
    runs: list[RunSummary]
    legacy: list[str]


class PrefillResponse(BaseModel):
    config: RunConfig
    notes: list[str]


class DeleteRequest(BaseModel):
    names: list[str]


class JobInfo(BaseModel):
    id: str
    name: str
    status: Literal["queued", "running", "done", "failed", "cancelled"]
    config: RunConfig
    step: int = 0
    total: int = 0
    mmd: float | None = None
    stage: str | None = None
    error: str | None = None
    created: str
    curve_steps: list[int] = []
    curve_mmd: list[float] = []


class JobsResponse(BaseModel):
    current: JobInfo | None
    queued: list[JobInfo]
    recent: list[JobInfo]
