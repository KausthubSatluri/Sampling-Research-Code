"""Manifest -> RunConfig mapping for the Clone & edit flow."""
from __future__ import annotations

from .schemas import RunConfig, MixtureComponent
from .store import next_free_name

SAMPLER_NAMES = {"ULA": "ula", "Blob": "blob", "MollMetric": "mollmetric"}
INTEGRATOR_NAMES = {"MonteCarloIntegrator": "mc", "GaussHermiteIntegrator": "gh",
                    "SobolIntegrator": "sobol", "AutoIntegrator": "auto"}
INITIAL_NAMES = {"GaussianInitial": "gaussian", "LogNormalInitial": "lognormal"}


def _scalar(vec, notes: list[str], what: str) -> float:
    """Recover the scalar a mean vector / isotropic cov matrix was broadcast from."""
    if isinstance(vec, (int, float)):
        return float(vec)
    flat = vec
    if isinstance(vec[0], list):                      # covariance matrix -> diagonal
        flat = [row[i] for i, row in enumerate(vec)]
    if len(set(flat)) > 1:
        notes.append(f"{what} is a non-constant vector; using its first component")
    return float(flat[0])


def legacy_sobol_per_dimension(total_samples: int, dimension: int) -> tuple[int, int]:
    """Convert a legacy total Sobol budget to its nearest per-dimension count."""
    q = max(1, round(total_samples ** (1 / dimension)))
    return q, q ** dimension


def manifest_to_config(name: str, manifest: dict) -> tuple[RunConfig, list[str]]:
    p = manifest["params"]
    notes: list[str] = []
    cfg: dict = {
        "name": next_free_name(name),
        "dimension": p["dimension"], "count": p["count"], "steps": p["steps"],
        "step_size": float(p["step_size"][0] if isinstance(p["step_size"], list)
                           else p["step_size"]),
        "scale": p.get("scale", "lin-lin"),
        "warmup_size": p.get("warmup_size") or 0.0,
        "warmup_steps": p.get("warmup_steps") or 0,
        "report": int(p.get("report", 1)),
        "animate": bool(manifest.get("animated")),
    }
    if isinstance(p["step_size"], list) and len(p["step_size"]) > 1:
        notes.append("original run swept several step sizes; keeping the first")

    s = p["sampler"]
    cfg["sampler"] = SAMPLER_NAMES.get(s["type"], "mollmetric")
    cfg["epsilon"] = float(s.get("epsilon", 1.0))
    cfg["outer_convolution"] = bool(s.get("outer_convolution", True))
    integ = s.get("integrator")
    if isinstance(integ, dict):
        integ_name = INTEGRATOR_NAMES.get(integ["type"], "mc")
        samples = int(integ.get("n_samples") or integ.get("n_nodes") or 1)
        cfg["integrator"] = integ_name
        if integ_name == "sobol" and integ.get("sample_scope") != "per_dimension":
            q, converted = legacy_sobol_per_dimension(samples, int(p["dimension"]))
            cfg["n_samples"] = q
            if converted != samples:
                notes.append(f"legacy Sobol budget had {samples:,} total samples; using "
                             f"q={q} points per dimension ({converted:,} total nodes)")
        else:
            cfg["n_samples"] = samples
        if integ_name in {"auto", "sobol"} and integ.get("seed") is not None:
            cfg["integrator_seed"] = int(integ["seed"])
    else:
        cfg["integrator"], cfg["n_samples"] = "mc", int(s.get("n_samples", 1))

    init = p["initial"]
    cfg["initial"] = INITIAL_NAMES.get(init["type"], "lognormal")
    cfg["initial_mean"] = _scalar(init["mean"], notes, "initial mean")
    cfg["initial_cov"] = _scalar(init["cov_matrix"], notes, "initial cov")

    t = p["target"]
    if t["type"] == "GaussianMixtureTarget":
        cfg["target_kind"] = "mixture"
        cfg["components"] = [
            MixtureComponent(
                mean=_scalar(t["means"][k], notes, f"component {k+1} mean"),
                cov=_scalar(t["covs"][k], notes, f"component {k+1} cov"),
                weight=float(t["weights"][k]))
            for k in range(len(t["weights"]))]
    else:
        cfg["target_kind"] = "gaussian"
        cfg["target_mean"] = _scalar(t["mean"], notes, "target mean")
        cfg["target_cov"] = _scalar(t["cov_matrix"], notes, "target cov")

    return RunConfig(**cfg), notes
