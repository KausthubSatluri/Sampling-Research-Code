"""Streamlit dashboard for browsing, comparing, and launching sampling experiments.

Run with: .venv/bin/streamlit run dashboard.py
"""
import json
import re
import shutil
import sys
import traceback
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import streamlit as st
import plotly.graph_objects as go
import torch

import Sampling.config as cfg
from Sampling.experiment import flow_time_axis

EXPERIMENTS_ROOT = Path(__file__).parent / "Experiments"
PARTICLE = "#e8783f"   # flow_viz orange, brightened for dark bg
TARGET = "#4da3e8"     # flow_viz blue, brightened for dark bg
COLORWAY = [PARTICLE, TARGET, "#3fbfae", "#b07fd6", "#e0c04a", "#8a9aa5",
            "#ef8a6e", "#6db4d8", "#8fc46e", "#d6a0ab"]
GIFS = [("flow_landscape_2d.gif", "2D landscape flow"),
        ("coord_morph.gif", "Coordinate-0 density morph")]

SAMPLER_NAMES = {"ULA": "ula", "Blob": "blob", "MollMetric": "mollmetric"}
INTEGRATOR_NAMES = {"MonteCarloIntegrator": "mc", "GaussHermiteIntegrator": "gh",
                    "SobolIntegrator": "sobol", "AutoIntegrator": "auto"}
INITIAL_NAMES = {"GaussianInitial": "gaussian", "LogNormalInitial": "lognormal"}
MAX_INTEGRATION_NODES = 390_625

# Widget-key defaults for the New Run form; prefill overwrites these in session state.
FORM_DEFAULTS = {
    "f_name": "", "f_target_kind": "gaussian", "f_K": 3,
    "f_dimension": 2, "f_count": 10_000, "f_steps": 100, "f_step_size": 1.0,
    "f_target_mean": 0.0, "f_target_cov": 10.0,
    "f_initial": "lognormal", "f_initial_mean": 0.0, "f_initial_cov": 1.0,
    "f_sampler": "mollmetric", "f_epsilon": 1.0, "f_scale": "lin-lin",
    "f_outer_convolution": True, "f_integrator": "auto", "f_n_samples": 3,
    "f_integrator_seed": "",
    "f_warmup_size": 0.0, "f_warmup_steps": 0, "f_report": 1, "f_device": "cpu",
    "f_animate": False,
}
MIX_ROW_DEFAULTS = [(-4.0, 1.0, 1.0), (4.0, 1.0, 1.0), (0.0, 1.0, 1.0),
                    (2.0, 1.0, 1.0), (-2.0, 1.0, 1.0)]

st.set_page_config(page_title="Gradient Flow Lab", layout="wide", page_icon="🌀")


def _available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def dark(fig: go.Figure, **layout) -> go.Figure:
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", **layout)
    return fig


def integration_budget(integrator: str, n_samples: int, dimension: int) -> int:
    """Return the total integration nodes represented by dashboard inputs."""
    return n_samples if integrator == "mc" else n_samples ** dimension


def legacy_sobol_per_dimension(total_samples: int, dimension: int) -> tuple[int, int]:
    """Convert a legacy total Sobol budget to its nearest per-dimension count."""
    q = max(1, round(total_samples ** (1 / dimension)))
    return q, q ** dimension


def _auto_integrator_label(n_samples: int, dimension: int) -> str:
    """Normalize the auto policy result for a short dashboard preview."""
    resolved = cfg.select_auto_integrator(n_samples, dimension)
    if isinstance(resolved, str):
        name = resolved
    elif isinstance(resolved, type):
        name = resolved.__name__
    else:
        name = type(resolved).__name__
    return INTEGRATOR_NAMES.get(name, name).upper()


# ---------------------------------------------------------------- data loading

@st.cache_data(show_spinner=False)
def _load_one(path: str, mtime: float) -> dict | None:
    """Light per-run summary: full params kept, per-step arrays reduced to scalars."""
    try:
        m = json.loads(Path(path).read_text())
    except (json.JSONDecodeError, OSError):
        return None
    d = Path(path).parent
    first = m["runs"][0] if m.get("runs") else None
    times = m.get("step_times_last") or []
    return {
        "params": m["params"],
        "created": m.get("created", ""),
        "animated": m.get("animated", False),
        "final_mmd": (first["metric_history"][-1]
                      if first and first["metric_history"] else None),
        "steps_run": len(times),
        "mean_step_ms": (sum(times) / len(times) * 1000) if times else None,
        "_dir": str(d),
        "_name": d.name,
    }


def load_summaries() -> list[dict]:
    # Per-file cache keyed on (path, mtime): a new/changed run re-parses one file only.
    out = []
    for p in EXPERIMENTS_ROOT.glob("*/run.json"):
        s = _load_one(str(p), p.stat().st_mtime)
        if s:
            out.append(s)
    out.sort(key=lambda r: r.get("created", ""), reverse=True)  # newest first
    return out


@st.cache_data(show_spinner=False)
def load_curves(path: str, mtime: float) -> dict | None:
    """Full metric curves for one run — loaded only when that run is plotted."""
    try:
        m = json.loads(Path(path).read_text())
    except (json.JSONDecodeError, OSError):
        return None
    return {"params": m["params"], "runs": m.get("runs", [])}


def curves_for(summary: dict) -> dict | None:
    p = Path(summary["_dir"]) / "run.json"
    return load_curves(str(p), p.stat().st_mtime) if p.exists() else None


def _clear_caches() -> None:
    _load_one.clear()
    load_curves.clear()


def legacy_dirs(runs: list[dict]) -> list[Path]:
    with_manifest = {r["_dir"] for r in runs}
    return [p for p in sorted(EXPERIMENTS_ROOT.glob("*/"))
            if str(p).rstrip("/") not in with_manifest
            and any((p / a).exists() for a in cfg.PLOT_ARTIFACTS)]


def summarize(r: dict) -> dict:
    p = r["params"]
    final = r["final_mmd"]
    return {
        "name": r["_name"],
        "sampler": p["sampler"]["type"],
        "target": p["target"]["type"].replace("Target", ""),
        "d": p["dimension"],
        "N": p["count"],
        "steps": p["steps"],
        "step_size": str(p["step_size"]),
        "epsilon": p["sampler"].get("epsilon"),
        "final MMD²": final,
        "gifs": "🎞️" if r.get("animated") else "",
        "created": r.get("created", ""),
    }


# ---------------------------------------------------------------- prefill (clone)

def _scalar(vec, notes: list[str], what: str):
    """Recover the scalar a mean vector / isotropic cov matrix was broadcast from."""
    if isinstance(vec, (int, float)):
        return float(vec)
    flat = vec
    if isinstance(vec[0], list):                      # covariance matrix -> diagonal
        flat = [row[i] for i, row in enumerate(vec)]
    if len(set(flat)) > 1:
        notes.append(f"{what} is a non-constant vector; using its first component")
    return float(flat[0])


def next_free_name(base: str) -> str:
    base = re.sub(r"_v\d+$", "", base)
    n = 2
    while (EXPERIMENTS_ROOT / f"{base}_v{n}").exists():
        n += 1
    return f"{base}_v{n}"


def manifest_to_prefill(r: dict) -> tuple[dict, list[str]]:
    """Map a run.json manifest back onto New Run form widget keys."""
    p = r["params"]
    notes: list[str] = []
    pre: dict = {
        "f_name": next_free_name(r["_name"]),
        "f_dimension": p["dimension"], "f_count": p["count"], "f_steps": p["steps"],
        "f_step_size": float(p["step_size"][0] if isinstance(p["step_size"], list)
                             else p["step_size"]),
        "f_scale": p.get("scale", "lin-lin"),
        "f_warmup_size": p.get("warmup_size") or 0.0,
        "f_warmup_steps": p.get("warmup_steps") or 0,
        "f_report": int(p.get("report", 1)),
        "f_animate": bool(r.get("animated")),
        "f_integrator_seed": "",
    }
    if isinstance(p["step_size"], list) and len(p["step_size"]) > 1:
        notes.append("original run swept several step sizes; keeping the first")

    s = p["sampler"]
    pre["f_sampler"] = SAMPLER_NAMES.get(s["type"], "mollmetric")
    pre["f_epsilon"] = float(s.get("epsilon", 1.0))
    pre["f_outer_convolution"] = bool(s.get("outer_convolution", True))
    integ = s.get("integrator")
    if isinstance(integ, dict):
        integrator_name = INTEGRATOR_NAMES.get(integ["type"], "mc")
        samples = int(integ.get("n_samples") or integ.get("n_nodes") or 1)
        pre["f_integrator"] = integrator_name
        if integrator_name == "sobol" and integ.get("sample_scope") != "per_dimension":
            q, converted_total = legacy_sobol_per_dimension(samples, int(p["dimension"]))
            pre["f_n_samples"] = q
            if converted_total != samples:
                notes.append(
                    f"legacy Sobol budget had {samples:,} total samples; using q={q} "
                    f"points per dimension ({converted_total:,} total nodes)"
                )
        else:
            pre["f_n_samples"] = samples
        if integrator_name in {"auto", "sobol"} and integ.get("seed") is not None:
            pre["f_integrator_seed"] = str(integ["seed"])
    else:
        pre["f_integrator"], pre["f_n_samples"] = "mc", int(s.get("n_samples", 1))

    init = p["initial"]
    pre["f_initial"] = INITIAL_NAMES.get(init["type"], "lognormal")
    pre["f_initial_mean"] = _scalar(init["mean"], notes, "initial mean")
    pre["f_initial_cov"] = _scalar(init["cov_matrix"], notes, "initial cov")

    t = p["target"]
    if t["type"] == "GaussianMixtureTarget":
        pre["f_target_kind"] = "mixture"
        pre["f_K"] = len(t["weights"])
        for k in range(len(t["weights"])):
            pre[f"f_mm{k}"] = _scalar(t["means"][k], notes, f"component {k+1} mean")
            pre[f"f_mc{k}"] = _scalar(t["covs"][k], notes, f"component {k+1} cov")
            pre[f"f_mw{k}"] = float(t["weights"][k])
    else:
        pre["f_target_kind"] = "gaussian"
        pre["f_target_mean"] = _scalar(t["mean"], notes, "target mean")
        pre["f_target_cov"] = _scalar(t["cov_matrix"], notes, "target cov")
    return pre, notes


def stage_clone(r: dict | None) -> None:
    if r is None:
        return
    pre, notes = manifest_to_prefill(r)
    st.session_state["prefill"] = pre
    st.session_state["prefill_from"] = r["_name"]
    st.session_state["prefill_notes"] = notes
    st.session_state["page"] = "New run"


# ---------------------------------------------------------------- compare plot

def compare_figure(selected: list[dict], yscale: str, xscale: str) -> go.Figure:
    fig = go.Figure()
    ci = 0
    for r in selected:
        c = curves_for(r)
        if c is None:
            continue
        p = c["params"]
        for run in c["runs"]:
            t = flow_time_axis(run["recorded_steps"], run["step_size"],
                               p.get("warmup_size"), p.get("warmup_steps", 0))
            label = r["_name"] if len(c["runs"]) == 1 \
                else f'{r["_name"]} (h={run["step_size"]})'
            fig.add_trace(go.Scatter(
                x=list(t), y=run["metric_history"], mode="lines", name=label,
                line=dict(width=2, color=COLORWAY[ci % len(COLORWAY)]),
                hovertemplate="t=%{x:.3g}<br>MMD²=%{y:.3e}<extra>" + label + "</extra>"))
            ci += 1
    return dark(fig,
                xaxis_title="flow time (step × step size)", yaxis_title="MMD² to target",
                xaxis_type="log" if xscale == "log" else "linear",
                yaxis_type="log" if yscale == "log" else "linear",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                margin=dict(l=10, r=10, t=10, b=10), height=450,
                hovermode="x unified")


# ---------------------------------------------------------------- experiments page

def experiments_page():
    runs = load_summaries()
    legacy = legacy_dirs(runs)

    if not runs and not legacy:
        st.info("No experiments yet — launch one from the **New run** page.")
        return

    names = [r["_name"] for r in runs]
    sel_names: list[str] = []

    if runs:
        st.subheader("All runs")
        st.caption("Select rows, then act on them below. Click column headers to sort.")
        event = st.dataframe(
            [summarize(r) for r in runs], width="stretch", hide_index=True,
            on_select="rerun", selection_mode="multi-row", key="runs_table",
            column_config={"final MMD²": st.column_config.NumberColumn(format="%.3e")})
        sel_rows = getattr(getattr(event, "selection", None), "rows", None) or []
        # selection indices can be stale right after a delete shrinks the list
        sel_runs = [runs[i] for i in sel_rows if i < len(runs)]
        sel_names = [r["_name"] for r in sel_runs]

        b1, b2, b3, b4, _ = st.columns([1.1, 1.2, 1.2, 1, 3])
        if b1.button("↻ Refresh"):
            _clear_caches()
            st.rerun()
        b2.button("⧉ Clone & edit", disabled=len(sel_runs) != 1,
                  help="Open the New run form prefilled with this run's parameters",
                  on_click=stage_clone, args=(sel_runs[0],) if len(sel_runs) == 1 else (None,))
        if b3.button("⇄ Compare selected", disabled=not sel_runs):
            st.session_state["compare_sel"] = sel_names
            st.rerun()
        if b4.button("🗑 Delete…", disabled=not sel_runs, type="secondary"):
            st.session_state["confirm_delete"] = sel_names
            st.rerun()

        pending = st.session_state.get("confirm_delete")
        if pending:
            st.warning(f"Permanently delete **{len(pending)}** run(s): "
                       + ", ".join(f"`{n}`" for n in pending) + "?")
            c1, c2, _ = st.columns([1, 1, 5])
            if c1.button("Yes, delete", type="primary"):
                for n in pending:
                    d = (EXPERIMENTS_ROOT / n).resolve()
                    if EXPERIMENTS_ROOT.resolve() in d.parents and d.exists():
                        shutil.rmtree(d)
                st.session_state.pop("confirm_delete", None)
                st.session_state["compare_sel"] = [
                    n for n in st.session_state.get("compare_sel", []) if n not in pending]
                _clear_caches()
                st.toast(f"Deleted {len(pending)} run(s)", icon="🗑")
                st.rerun()
            if c2.button("Cancel"):
                st.session_state.pop("confirm_delete", None)
                st.rerun()

    if legacy:
        with st.expander(f"Legacy runs — artifacts only, no run.json ({len(legacy)})"):
            st.caption("These predate the manifest format. Re-run them to get comparable curves.")
            for p in legacy:
                st.text(p.name)

    if not runs:
        return

    st.subheader("Compare convergence")
    # drop names of deleted runs before the widget instantiates; no auto-seed —
    # curves are only ever loaded for runs the user explicitly picks
    st.session_state["compare_sel"] = [n for n in st.session_state.get("compare_sel", [])
                                       if n in names]
    picked = st.multiselect("Runs to overlay", names, key="compare_sel")
    if not picked:
        st.caption("Select rows above and press **⇄ Compare selected**, "
                   "or pick runs from the dropdown.")
    else:
        c1, c2, _ = st.columns([1, 1, 4])
        yscale = c1.segmented_control("MMD² axis", ["lin", "log"], default="lin")
        xscale = c2.segmented_control("time axis", ["lin", "log"], default="lin")
        if len(picked) > 12:
            st.warning(f"Overlaying {len(picked)} runs — expect slower renders.")
        sel = [r for r in runs if r["_name"] in picked]
        st.plotly_chart(compare_figure(sel, yscale or "lin", xscale or "lin"),
                        width="stretch")

    st.subheader("Run details")
    if len(sel_names) == 1 and st.session_state.get("_last_table_sel") != sel_names:
        st.session_state["detail_sel"] = sel_names[0]  # table selection drives detail
    st.session_state["_last_table_sel"] = sel_names
    if st.session_state.get("detail_sel") not in names:
        st.session_state.pop("detail_sel", None)
    detail = st.selectbox("Inspect a run", names, key="detail_sel")
    r = next(x for x in runs if x["_name"] == detail)
    show_detail(r)


def show_detail(r: dict):
    p = r["params"]
    d = Path(r["_dir"])

    final = r["final_mmd"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Final MMD²", f"{final:.3e}" if final is not None else "—")
    m2.metric("Steps run", r["steps_run"] or p["steps"])
    m3.metric("Mean step time",
              f"{r['mean_step_ms']:.1f} ms" if r["mean_step_ms"] else "—")
    m4.metric("Particles", p["count"])

    st.button(f"⧉ Clone & edit {r['_name']}", key="clone_detail",
              on_click=stage_clone, args=(r,))

    with st.expander("Full parameters"):
        st.json(p)

    png = d / "mmd_over_time.png"
    if png.exists():
        st.image(str(png), caption="Convergence (as rendered at run time)")

    gif_cols = st.columns(2)
    shown = False
    for col, (fname, caption) in zip(gif_cols, GIFS):
        f = d / fname
        if f.exists():
            col.image(str(f), caption=caption)
            shown = True
    if not shown:
        st.caption("No flow animations for this run (launch with the animation "
                   "checkbox to render them).")


# ---------------------------------------------------------------- new run page

def new_run_page():
    st.subheader("Launch a new experiment")

    # Apply a staged clone before any form widget instantiates.
    pre = st.session_state.pop("prefill", None)
    if pre:
        for k, v in pre.items():
            st.session_state[k] = v
    for k, v in FORM_DEFAULTS.items():
        st.session_state.setdefault(k, v)
    available_devices = _available_devices()
    if st.session_state["f_device"] not in available_devices:
        st.session_state["f_device"] = "cpu"

    if st.session_state.get("prefill_from"):
        c1, c2 = st.columns([5, 1])
        c1.info(f"⧉ Cloned from **{st.session_state['prefill_from']}** — tweak and launch.")
        for note in st.session_state.get("prefill_notes", []):
            c1.caption(f"⚠️ {note}")
        if c2.button("Clear"):
            for k in list(FORM_DEFAULTS) + [k for k in st.session_state
                                            if re.match(r"f_m[mcw]\d+$", str(k))]:
                st.session_state.pop(k, None)
            st.session_state.pop("prefill_from", None)
            st.session_state.pop("prefill_notes", None)
            st.rerun()

    target_kind = st.radio("Target", ["gaussian", "mixture"], horizontal=True,
                           key="f_target_kind")

    K = 0
    if target_kind == "mixture":
        K = int(st.number_input("Mixture components", 1, 5, key="f_K"))
        st.caption("Scalar mean/cov are broadcast: mean m → (m, …, m), cov c → c·I.")
        for k in range(K):
            dm, dc, dw = MIX_ROW_DEFAULTS[k % len(MIX_ROW_DEFAULTS)]
            st.session_state.setdefault(f"f_mm{k}", dm)
            st.session_state.setdefault(f"f_mc{k}", dc)
            st.session_state.setdefault(f"f_mw{k}", dw)
            c1, c2, c3 = st.columns(3)
            c1.number_input(f"mean {k+1}", key=f"f_mm{k}")
            c2.number_input(f"cov {k+1}", min_value=1e-6, key=f"f_mc{k}")
            c3.number_input(f"weight {k+1}", min_value=1e-6, key=f"f_mw{k}")

    with st.form("new_run"):
        st.text_input("Run name", placeholder="e.g. mixture_mollmetric_h05", key="f_name")

        c1, c2, c3, c4 = st.columns(4)
        dimension = int(c1.number_input("dimension", 1, 100, key="f_dimension"))
        c2.number_input("particles", 10, 100_000, step=500, key="f_count")
        c3.number_input("steps", 1, 100_000, key="f_steps")
        c4.number_input("step size", min_value=1e-6, format="%.4f", key="f_step_size")

        if target_kind == "gaussian":
            c1, c2 = st.columns(2)
            c1.number_input("target mean", key="f_target_mean")
            c2.number_input("target cov", min_value=1e-6, key="f_target_cov")

        c1, c2, c3 = st.columns(3)
        c1.selectbox("initial distribution", ["lognormal", "gaussian"], key="f_initial")
        c2.number_input("initial mean", key="f_initial_mean")
        c3.number_input("initial cov", min_value=1e-6, key="f_initial_cov")

        c1, c2, c3 = st.columns(3)
        sampler = c1.selectbox("sampler", ["mollmetric", "blob", "ula"], key="f_sampler")
        c2.number_input("epsilon (blob/mollmetric)", min_value=1e-6, key="f_epsilon")
        c3.selectbox("plot scale (y-x)", ["lin-lin", "lin-log", "log-lin", "log-log"],
                     key="f_scale")

        outer_convolution = st.checkbox(
            "Apply outer convolution",
            key="f_outer_convolution",
            disabled=sampler != "mollmetric",
            help="Disable to evolve particles directly with the inner mollified velocity field u(X).",
        )
        integration_disabled = sampler != "mollmetric" or not outer_convolution
        c1, c2, c3, c4 = st.columns(4)
        integrator = c1.selectbox("integrator (mollmetric)", ["auto", "mc", "gh", "sobol"],
                                  key="f_integrator", disabled=integration_disabled)
        sample_label = ("n_samples (total draws)" if integrator == "mc"
                        else "n_samples (points per dimension)")
        n_samples = int(c2.number_input(
            sample_label, 1, 100_000, key="f_n_samples", disabled=integration_disabled
        ))
        c3.number_input("MMD report interval (steps)", 1, 100_000, key="f_report",
                        help="Compute and display MMD every N steps; the final step is always reported.")
        c4.selectbox("device", available_devices, key="f_device",
                     help="CPU often suits small ULA runs; accelerators usually help interaction samplers.")

        if integrator in {"auto", "sobol"}:
            st.text_input("Sobol seed (blank = random)", key="f_integrator_seed",
                          disabled=integration_disabled)

        if sampler == "mollmetric" and outer_convolution:
            total_nodes = integration_budget(integrator, n_samples, dimension)
            preview = f"Integration budget: {total_nodes:,} total nodes"
            if integrator == "auto":
                preview += f"; Auto resolves to {_auto_integrator_label(n_samples, dimension)}"
            st.caption(preview)
            if integrator != "mc" and total_nodes > MAX_INTEGRATION_NODES:
                st.warning(
                    f"This exceeds the dashboard limit of {MAX_INTEGRATION_NODES:,} "
                    "integration nodes and cannot be launched here."
                )

        with st.expander("Step-size warmup (optional)"):
            c1, c2 = st.columns(2)
            c1.number_input("warmup step size (0 = off)", min_value=0.0, key="f_warmup_size")
            c2.number_input("warmup steps", 0, 100_000, key="f_warmup_steps")

        st.checkbox("Render flow animations (slow — adds minutes)", key="f_animate")
        submitted = st.form_submit_button("Launch", type="primary",
                                          disabled=st.session_state.get("running", False))

    if not submitted:
        return
    if st.session_state.get("running"):
        st.warning("A run is already in progress.")
        return

    f = st.session_state
    seed_text = str(f.get("f_integrator_seed", "")).strip()
    integration_seed = None
    if (f["f_sampler"] == "mollmetric" and f["f_outer_convolution"]
            and f["f_integrator"] in {"auto", "sobol"} and seed_text):
        try:
            integration_seed = int(seed_text)
        except ValueError:
            st.error("Sobol seed must be an integer or left blank for a random seed.")
            return
    if (f["f_sampler"] == "mollmetric" and f["f_outer_convolution"]
            and f["f_integrator"] != "mc"):
        total_nodes = integration_budget(
            f["f_integrator"], int(f["f_n_samples"]), int(f["f_dimension"])
        )
        if total_nodes > MAX_INTEGRATION_NODES:
            st.error(
                f"Integration requires {total_nodes:,} nodes, above the dashboard limit "
                f"of {MAX_INTEGRATION_NODES:,}; lower the points per dimension or dimension."
            )
            return
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", f["f_name"].strip()).strip("_")
    if not slug:
        st.error("Give the run a name.")
        return
    out_dir = EXPERIMENTS_ROOT / slug
    if (out_dir / "run.json").exists() or any((out_dir / a).exists() for a in cfg.PLOT_ARTIFACTS):
        st.error(f"`Experiments/{slug}` already holds a run — pick a new name or delete it first.")
        return

    integrator_config = f["f_integrator"] if f["f_sampler"] == "mollmetric" else None
    if integration_seed is not None:
        integrator_class = (cfg.AutoIntegrator if f["f_integrator"] == "auto"
                            else cfg.SobolIntegrator)
        integrator_config = integrator_class(
            n_samples=int(f["f_n_samples"]), seed=integration_seed
        )

    common = dict(
        count=int(f["f_count"]), steps=int(f["f_steps"]), step_size=f["f_step_size"],
        initial=f["f_initial"], initial_mean=f["f_initial_mean"],
        initial_cov=f["f_initial_cov"],
        sampler=f["f_sampler"], epsilon=f["f_epsilon"], n_samples=int(f["f_n_samples"]),
        integrator=integrator_config,
        outer_convolution=bool(f["f_outer_convolution"]),
        output_dir=str(out_dir), scale=f["f_scale"],
        warmup_size=f["f_warmup_size"] if f["f_warmup_size"] > 0 and f["f_warmup_steps"] > 0
        else None,
        warmup_steps=int(f["f_warmup_steps"]),
    )
    try:
        if target_kind == "gaussian":
            exp = cfg.gaussian_experiment(int(f["f_dimension"]),
                                          target_mean=f["f_target_mean"],
                                          target_cov=f["f_target_cov"], **common)
        else:
            exp = cfg.mixture_experiment(
                int(f["f_dimension"]),
                means=[f[f"f_mm{k}"] for k in range(K)],
                covs=[f[f"f_mc{k}"] for k in range(K)],
                weights=[f[f"f_mw{k}"] for k in range(K)],
                **common)
    except (ValueError, AssertionError) as err:
        st.error(f"Invalid configuration: {err}")
        return

    execute_run(exp, slug, bool(f["f_animate"]), int(f["f_report"]), str(f["f_device"]))


def _goto_run(name: str) -> None:
    st.session_state["page"] = "Experiments"
    st.session_state["detail_sel"] = name
    st.session_state["compare_sel"] = [name]  # visualize the new run alone
    _clear_caches()


def _next_variation(name: str) -> None:
    st.session_state["f_name"] = next_free_name(name)
    st.session_state["prefill_from"] = name
    _clear_caches()


def execute_run(exp, slug: str, animate: bool, report: int, device: str):
    st.session_state["running"] = True
    try:
        with st.status(f"Running **{slug}** on **{device}**…", expanded=True) as status:
            bar = st.progress(0.0, text="starting…")
            chart_slot = st.empty()
            steps_hist: list[int] = []
            mmd_hist: list[float] = []
            chart_every = max(1, exp.steps // 40)

            def on_progress(step, total, mmd):
                steps_hist.append(step)
                mmd_hist.append(mmd)
                bar.progress(step / total, text=f"step {step}/{total}  ·  MMD² {mmd:.3e}")
                if step % chart_every == 0 or step == total:
                    fig = go.Figure(go.Scatter(x=steps_hist, y=mmd_hist, mode="lines",
                                               line=dict(color=PARTICLE, width=2)))
                    dark(fig, height=260, margin=dict(l=10, r=10, t=10, b=10),
                         xaxis_title="step", yaxis_title="MMD²")
                    chart_slot.plotly_chart(fig, width="stretch",
                                            key=f"live_{slug}_{step}")

            def on_stage(msg):
                st.write(f"🎞️ {msg}…")

            exp.run(animate=animate, progress_callback=on_progress,
                    stage_callback=on_stage, report=report, device=device)
            st.write("💾 convergence plot and run manifest saved")
            status.update(label=f"**{slug}** complete", state="complete")

        final = mmd_hist[-1] if mmd_hist else float("nan")
        st.metric("Final MMD²", f"{final:.3e}")
        st.toast(f"{slug} finished — MMD² {final:.3e}", icon="✅")
        c1, c2, _ = st.columns([1, 1.4, 3])
        c1.button("View run →", on_click=_goto_run, args=(slug,))
        c2.button("⧉ Run another variation", on_click=_next_variation, args=(slug,),
                  help="Keeps every field as-is and bumps the run name")
        _clear_caches()
    except Exception:
        st.error("Run failed:")
        st.code(traceback.format_exc())
    finally:
        st.session_state["running"] = False


# ---------------------------------------------------------------- entry point

st.title("🌀 Gradient Flow Lab")
st.session_state.setdefault("page", "Experiments")
page = st.segmented_control("nav", ["Experiments", "New run"], key="page",
                            label_visibility="collapsed")
if page == "New run":
    new_run_page()
else:
    experiments_page()
