"""Fast assertion coverage for per-dimension and automatic integrators.

Run from the repository root with::

    .venv/bin/python Experiments/test_integrator_auto.py

The dashboard checks deliberately avoid importing Streamlit: its AppTest startup can
exceed this script's 20-second runtime budget.  Pure helpers are executed from their
source AST, while UI wiring is checked structurally.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Sampling.experiment import _describe  # noqa: E402
from Sampling.factories import _build_integrator  # noqa: E402
from Sampling.integrators import (  # noqa: E402
    AUTO_GH_MAX_DIMENSION,
    AutoIntegrator,
    GaussHermiteIntegrator,
    MonteCarloIntegrator,
    SobolIntegrator,
    select_auto_integrator,
)


def expect_value_error(call, contains: str) -> None:
    try:
        call()
    except ValueError as exc:
        assert contains in str(exc), (contains, str(exc))
    else:
        raise AssertionError(f"expected ValueError containing {contains!r}")


def test_explicit_integrators() -> None:
    n_particles, dimension, q = 4, 3, 3

    mc_z, mc_w = MonteCarloIntegrator(n_samples=q).nodes(
        n_particles, dimension, dtype=torch.float64
    )
    assert mc_z.shape == (q, n_particles, dimension)
    assert mc_w.shape == (q,)
    assert torch.allclose(mc_w.sum(), torch.tensor(1.0, dtype=torch.float64))
    assert not hasattr(MonteCarloIntegrator(n_samples=q), "sample_scope")

    gh = GaussHermiteIntegrator(n_nodes=q)
    gh_z, gh_w = gh.nodes(n_particles, dimension, dtype=torch.float64)
    assert gh_z.shape == (q**dimension, dimension)
    assert gh_w.shape == (q**dimension,)
    assert torch.allclose(gh_w.sum(), torch.tensor(1.0, dtype=torch.float64))
    assert gh.nodes(n_particles, dimension, dtype=torch.float64)[0] is gh_z

    sobol = SobolIntegrator(n_samples=q, seed=1729)
    first_z, first_w = sobol.nodes(n_particles, dimension, dtype=torch.float64)
    second_z, _ = sobol.nodes(n_particles, dimension, dtype=torch.float64)
    assert first_z.shape == (q**dimension, dimension)
    assert first_w.shape == (q**dimension,)
    assert sobol.sample_scope == "per_dimension"
    assert torch.allclose(first_w.sum(), torch.tensor(1.0, dtype=torch.float64))
    assert not torch.equal(first_z, second_z), "Sobol engine should advance between draws"
    sobol.reset()
    reset_z, reset_w = sobol.nodes(n_particles, dimension, dtype=torch.float64)
    assert torch.equal(first_z, reset_z)
    assert torch.equal(first_w, reset_w)


def test_validation() -> None:
    expect_value_error(lambda: GaussHermiteIntegrator(n_nodes=0), "at least 1")
    expect_value_error(lambda: SobolIntegrator(n_samples=0), "at least 1")
    expect_value_error(lambda: AutoIntegrator(n_samples=0), "at least 1")
    expect_value_error(lambda: select_auto_integrator(0, 1), "n_samples")
    expect_value_error(lambda: select_auto_integrator(2, 0), "dimension")


def test_auto_policy() -> None:
    calibration_path = ROOT / "Experiments" / "auto_integrator_calibration.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    assert calibration["metadata"]["sample_scope"] == "per_dimension"
    orders = calibration["metadata"]["orders"]
    assert orders == [2, 3, 4, 5]

    rows_by_q = {q: [] for q in orders}
    for row in calibration["rows"]:
        q, dimension, winner = row["q"], row["dimension"], row["winner"]
        rows_by_q[q].append(row)
        measured_winner = (
            "gh" if row["gh_median_relative_l2_error"]
            <= row["sobol_median_relative_l2_error"] else "sobol"
        )
        assert winner == measured_winner
        assert select_auto_integrator(q, dimension) == winner

    derived_cutoffs = {}
    for q, rows in rows_by_q.items():
        rows.sort(key=lambda row: row["dimension"])
        max_dimension = calibration["metadata"]["max_dimension_by_order"][str(q)]
        assert [row["dimension"] for row in rows] == list(range(1, max_dimension + 1))
        winners = [row["winner"] for row in rows]
        assert winners == sorted(winners, key={"gh": 0, "sobol": 1}.__getitem__)
        derived_cutoffs[q] = max(
            (row["dimension"] for row in rows if row["winner"] == "gh"), default=0
        )
    assert AUTO_GH_MAX_DIMENSION == derived_cutoffs

    for q, cutoff in derived_cutoffs.items():
        assert select_auto_integrator(q, cutoff) == "gh"
        assert select_auto_integrator(q, cutoff + 1) == "sobol"
        assert select_auto_integrator(q, 20) == "sobol"

    # Values outside the calibrated q range clamp to the nearest endpoint.
    for dimension in range(1, 9):
        assert select_auto_integrator(1, dimension) == select_auto_integrator(2, dimension)
        assert select_auto_integrator(6, dimension) == select_auto_integrator(5, dimension)
        assert select_auto_integrator(10_000, dimension) == select_auto_integrator(5, dimension)

    # Extended q=2 calibration and the general high-dimensional policy use Sobol.
    for dimension in (9, 16, 20):
        assert select_auto_integrator(2, dimension) == "sobol"
        for q in range(2, 6):
            assert select_auto_integrator(q, dimension) == "sobol"


def test_auto_delegate_and_serialization() -> None:
    auto_gh = AutoIntegrator(n_samples=3, seed=41)
    gh_z, gh_w = auto_gh.nodes(2, 2, dtype=torch.float64)
    gh_delegate = auto_gh._delegate
    assert gh_z.shape == (3**2, 2) and gh_w.shape == (3**2,)
    assert auto_gh.resolved_integrator == "gh"
    assert isinstance(gh_delegate, GaussHermiteIntegrator)
    auto_gh.nodes(5, 2, dtype=torch.float64)
    assert auto_gh._delegate is gh_delegate, "delegate should be cached for a fixed rule/d"

    described = _describe(auto_gh)
    assert described["type"] == "AutoIntegrator"
    assert described["n_samples"] == 3
    assert described["sample_scope"] == "per_dimension"
    assert described["resolved_integrator"] == "gh"

    auto_gh.reset()
    assert auto_gh._delegate is None
    assert auto_gh._delegate_key is None
    assert auto_gh.resolved_integrator is None

    auto_sobol = AutoIntegrator(n_samples=3, seed=41)
    first_z, first_w = auto_sobol.nodes(2, 7, dtype=torch.float64)
    sobol_delegate = auto_sobol._delegate
    assert first_z.shape == (3**7, 7) and first_w.shape == (3**7,)
    assert auto_sobol.resolved_integrator == "sobol"
    assert isinstance(sobol_delegate, SobolIntegrator)
    auto_sobol.nodes(3, 7, dtype=torch.float64)
    assert auto_sobol._delegate is sobol_delegate
    auto_sobol.reset()
    reset_z, reset_w = auto_sobol.nodes(2, 7, dtype=torch.float64)
    assert torch.equal(first_z, reset_z)
    assert torch.equal(first_w, reset_w)


def test_factory_aliases() -> None:
    for alias in ("auto", "automatic", "AUTO", "Automatic"):
        built = _build_integrator(alias, 4)
        assert isinstance(built, AutoIntegrator)
        assert built.n_samples == 4
    expect_value_error(lambda: _build_integrator("not-a-rule", 3), "unknown integrator")


def dashboard_definitions() -> tuple[dict, ast.Module, str]:
    source = (ROOT / "dashboard.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="dashboard.py")
    namespace: dict = {}
    wanted = {
        "integration_budget", "legacy_sobol_per_dimension", "_scalar",
        "manifest_to_prefill",
    }
    definitions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in wanted
    ]
    assert {node.name for node in definitions} == wanted
    namespace.update({
        "SAMPLER_NAMES": {"ULA": "ula", "Blob": "blob", "MollMetric": "mollmetric"},
        "INTEGRATOR_NAMES": {
            "MonteCarloIntegrator": "mc", "GaussHermiteIntegrator": "gh",
            "SobolIntegrator": "sobol", "AutoIntegrator": "auto",
        },
        "INITIAL_NAMES": {
            "GaussianInitial": "gaussian", "LogNormalInitial": "lognormal",
        },
        "next_free_name": lambda name: f"{name}_v2",
    })
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "dashboard.py", "exec"), namespace)
    return namespace, tree, source


def manifest(integrator: dict, dimension: int = 2) -> dict:
    return {
        "_name": "source-run",
        "animated": False,
        "params": {
            "dimension": dimension,
            "count": 100,
            "steps": 5,
            "step_size": 0.1,
            "sampler": {
                "type": "MollMetric", "epsilon": 1.0, "integrator": integrator,
            },
            "initial": {
                "type": "GaussianInitial", "mean": [0.0] * dimension,
                "cov_matrix": [[1.0 if i == j else 0.0 for j in range(dimension)]
                               for i in range(dimension)],
            },
            "target": {
                "type": "GaussianTarget", "mean": [0.0] * dimension,
                "cov_matrix": [[1.0 if i == j else 0.0 for j in range(dimension)]
                               for i in range(dimension)],
            },
        },
    }


def test_dashboard_helpers_and_wiring() -> None:
    namespace, tree, source = dashboard_definitions()
    budget = namespace["integration_budget"]
    legacy = namespace["legacy_sobol_per_dimension"]
    prefill = namespace["manifest_to_prefill"]
    assert budget("mc", 5, 8) == 5
    for name in ("gh", "sobol", "auto"):
        assert budget(name, 5, 8) == 5**8
    assert legacy(1_000, 3) == (10, 1_000)
    assert legacy(100, 3) == (5, 125)
    assert legacy(1, 8) == (1, 1)

    direct, direct_notes = prefill(manifest({
        "type": "SobolIntegrator", "n_samples": 8,
        "sample_scope": "per_dimension", "seed": 1729,
    }))
    assert (direct["f_integrator"], direct["f_n_samples"]) == ("sobol", 8)
    assert direct["f_integrator_seed"] == "1729"
    assert direct["f_outer_convolution"] is True
    assert direct_notes == []

    disabled_manifest = manifest({
        "type": "SobolIntegrator", "n_samples": 8,
        "sample_scope": "per_dimension", "seed": 1729,
    })
    disabled_manifest["params"]["sampler"]["outer_convolution"] = False
    disabled, _ = prefill(disabled_manifest)
    assert disabled["f_outer_convolution"] is False

    unseeded_sobol, _ = prefill(manifest({
        "type": "SobolIntegrator", "n_samples": 8,
        "sample_scope": "per_dimension", "seed": None,
    }))
    assert unseeded_sobol["f_integrator_seed"] == ""

    legacy_exact, exact_notes = prefill(manifest({
        "type": "SobolIntegrator", "n_samples": 64, "seed": 23,
    }))
    assert (legacy_exact["f_integrator"], legacy_exact["f_n_samples"]) == ("sobol", 8)
    assert legacy_exact["f_integrator_seed"] == "23"
    assert exact_notes == []

    legacy_rounded, rounded_notes = prefill(manifest({
        "type": "SobolIntegrator", "n_samples": 100,
    }, dimension=3))
    assert (legacy_rounded["f_integrator"], legacy_rounded["f_n_samples"]) == ("sobol", 5)
    assert len(rounded_notes) == 1
    assert "100 total samples" in rounded_notes[0] and "125 total nodes" in rounded_notes[0]

    auto, auto_notes = prefill(manifest({
        "type": "AutoIntegrator", "n_samples": 3,
        "sample_scope": "per_dimension", "resolved_integrator": "gh", "seed": 41,
    }))
    assert (auto["f_integrator"], auto["f_n_samples"]) == ("auto", 3)
    assert auto["f_integrator_seed"] == "41"
    assert auto_notes == []

    unseeded_auto, _ = prefill(manifest({
        "type": "AutoIntegrator", "n_samples": 3,
        "sample_scope": "per_dimension", "resolved_integrator": None,
    }))
    assert unseeded_auto["f_integrator_seed"] == ""

    assignments = {
        target.id: ast.literal_eval(node.value)
        for node in tree.body if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
        if target.id in {"FORM_DEFAULTS", "MAX_INTEGRATION_NODES"}
    }
    assert assignments["FORM_DEFAULTS"]["f_integrator"] == "auto"
    assert assignments["FORM_DEFAULTS"]["f_n_samples"] == 3
    assert assignments["FORM_DEFAULTS"]["f_outer_convolution"] is True
    assert assignments["MAX_INTEGRATION_NODES"] == 390_625

    integrator_selectors = [
        call for call in ast.walk(tree) if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute) and call.func.attr == "selectbox"
        and call.args and isinstance(call.args[0], ast.Constant)
        and call.args[0].value == "integrator (mollmetric)"
    ]
    assert len(integrator_selectors) == 1
    assert ast.literal_eval(integrator_selectors[0].args[1]) == ["auto", "mc", "gh", "sobol"]
    string_constants = {
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert "n_samples (total draws)" in string_constants
    assert "n_samples (points per dimension)" in string_constants
    assert any("Integration budget:" in value for value in string_constants)
    assert any("Auto resolves to" in value for value in string_constants)
    assert "Sobol seed (blank = random)" in string_constants
    assert source.count("total_nodes > MAX_INTEGRATION_NODES") >= 2
    assert "integrator != \"mc\"" in source
    assert "cfg.AutoIntegrator" in source and "cfg.SobolIntegrator" in source
    assert "n_samples=int(f[\"f_n_samples\"]), seed=integration_seed" in source
    assert "outer_convolution=bool(f[\"f_outer_convolution\"])" in source


def main() -> None:
    tests = (
        test_explicit_integrators,
        test_validation,
        test_auto_policy,
        test_auto_delegate_and_serialization,
        test_factory_aliases,
        test_dashboard_helpers_and_wiring,
    )
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"PASS all {len(tests)} integrator-auto assertion groups")


if __name__ == "__main__":
    main()
