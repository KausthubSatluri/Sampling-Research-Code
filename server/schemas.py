from __future__ import annotations
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

MAX_INTEGRATION_NODES = 390_625
MAX_RUN_STEPS = 100_000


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
    steps: int = Field(default=100, ge=1, le=MAX_RUN_STEPS)
    step_size: float = Field(default=1.0, gt=0)
    initial: Literal["lognormal", "gaussian"] = "lognormal"
    initial_mean: float = 0.0
    initial_cov: float = Field(default=1.0, gt=0)
    sampler: Literal["mollmetric", "blob", "ula"] = "mollmetric"
    epsilon: float = Field(default=1.0, gt=0)
    outer_convolution: bool = True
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


class RenameRequest(BaseModel):
    name: str


class SweepParamSpec(BaseModel):
    key: str
    label: str
    kind: Literal["int", "float"]  # future: add "categorical" for typed axis values


# Single source of truth for which RunConfig params can be swept and how their axis
# values are typed. Frontends read this via /api/meta; the backend derives the flat
# name tuple and the integer-valued set from it, so the two never drift apart.
SWEEP_PARAMS: tuple[SweepParamSpec, ...] = (
    SweepParamSpec(key="epsilon", label="epsilon", kind="float"),
    SweepParamSpec(key="step_size", label="step size", kind="float"),
    SweepParamSpec(key="count", label="particles", kind="int"),
    SweepParamSpec(key="steps", label="steps", kind="int"),
    SweepParamSpec(key="n_samples", label="integration samples", kind="int"),
    SweepParamSpec(key="dimension", label="dimension", kind="int"),
    SweepParamSpec(key="target_cov", label="target covariance", kind="float"),
    SweepParamSpec(key="target_mean", label="target mean", kind="float"),
    SweepParamSpec(key="initial_cov", label="initial covariance", kind="float"),
    SweepParamSpec(key="initial_mean", label="initial mean", kind="float"),
    SweepParamSpec(key="warmup_size", label="warmup step size", kind="float"),
    SweepParamSpec(key="warmup_steps", label="warmup steps", kind="int"),
    SweepParamSpec(key="report", label="MMD report interval", kind="int"),
)

SWEEPABLE_PARAMS = tuple(p.key for p in SWEEP_PARAMS)
INT_PARAMS = frozenset(p.key for p in SWEEP_PARAMS if p.kind == "int")
MAX_SWEEP_MEMBERS = 200


class SweepAxis(BaseModel):
    param: str
    values: list[float] = Field(min_length=1)


class SweepVariant(BaseModel):
    label: str
    overrides: dict = Field(default_factory=dict)


SweepMode = Literal["cartesian", "tuples"]


class SweepTupleSpec(BaseModel):
    params: tuple[str, str]
    values: list[tuple[float, float]] = Field(min_length=1)


class SweepConfig(BaseModel):
    name: str
    base: RunConfig
    mode: SweepMode = "cartesian"
    axes: list[SweepAxis] = Field(default_factory=list, max_length=2)
    tuples: SweepTupleSpec | None = None
    variants: list[SweepVariant] = Field(min_length=1, max_length=4)
    # Hold total flow time constant across a step_size axis: each member gets
    # steps = flow_time / step_size, so every cell simulates the same interval.
    flow_time: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_shape(self) -> "SweepConfig":
        if self.mode == "cartesian":
            if not 1 <= len(self.axes) <= 2:
                raise ValueError("cartesian sweeps require one or two axes")
            if self.tuples is not None:
                raise ValueError("cartesian sweeps cannot include tuples")
        else:
            if self.axes:
                raise ValueError("tuple sweeps require axes to be empty")
            if self.tuples is None:
                raise ValueError("tuple sweeps require a tuple specification")
        return self


class SweepMember(BaseModel):
    run: str
    variant: str
    coords: dict[str, int | float]
    job_id: str | None = None
    status: str = "missing"
    error: str | None = None


class SweepInfo(BaseModel):
    slug: str
    name: str
    created: str
    mode: SweepMode = "cartesian"
    axes: list[SweepAxis]
    tuples: SweepTupleSpec | None = None
    variants: list[SweepVariant]
    base: RunConfig
    members: list[SweepMember]
    flow_time: float | None = None


class SweepListItem(BaseModel):
    slug: str
    name: str
    created: str
    total: int
    counts: dict[str, int]


class MemberResult(BaseModel):
    run: str
    variant: str
    coords: dict[str, int | float]
    final_mmd: float | None
    mean_step_ms: float | None
    steps_to_threshold: int | None
    flow_time_to_threshold: float | None
    wall_clock_to_threshold: float | None


class SweepResults(BaseModel):
    slug: str
    threshold: float | None
    results: list[MemberResult]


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
