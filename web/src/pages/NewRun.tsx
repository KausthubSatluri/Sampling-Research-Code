import { useEffect, useMemo, useState } from "react";
import { useLocation } from "react-router-dom";
import { api, type JobInfo, type Meta, type RunConfig } from "../api";
import JobPanel from "../components/JobPanel";

const MIX_DEFAULTS = [
  { mean: -4, cov: 1, weight: 1 }, { mean: 4, cov: 1, weight: 1 },
  { mean: 0, cov: 1, weight: 1 }, { mean: 2, cov: 1, weight: 1 },
  { mean: -2, cov: 1, weight: 1 },
];

function bumpName(name: string): string {
  const m = name.match(/^(.*)_v(\d+)$/);
  return m ? `${m[1]}_v${Number(m[2]) + 1}` : `${name}_v2`;
}

export default function NewRun() {
  const loc = useLocation();
  const cloneFrom: string | undefined = (loc.state as any)?.cloneFrom;

  const [meta, setMeta] = useState<Meta | null>(null);
  const [cfg, setCfg] = useState<RunConfig | null>(null);
  const [notes, setNotes] = useState<string[]>([]);
  const [clonedFrom, setClonedFrom] = useState<string | null>(null);
  const [autoLabel, setAutoLabel] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);

  // initial load: meta + (clone prefill | defaults | reattach to active job)
  useEffect(() => {
    (async () => {
      const m = await api.meta();
      setMeta(m);
      if (cloneFrom) {
        try {
          const p = await api.prefill(cloneFrom);
          setCfg(p.config);
          setNotes(p.notes);
          setClonedFrom(cloneFrom);
          return;
        } catch (e: any) {
          setError(`prefill failed: ${e.message}`);
        }
      }
      setCfg({ ...m.defaults });
      const snap = await api.jobs();
      const active = snap.current ?? snap.queued[0];
      if (active) setJobId(active.id);   // reattach after navigation/reload
    })().catch((e) => setError(e.message));
  }, [cloneFrom]);

  // auto-integrator resolution preview (server owns the policy)
  useEffect(() => {
    if (!cfg || cfg.integrator !== "auto") { setAutoLabel(""); return; }
    const t = setTimeout(() => {
      api.meta(cfg.n_samples, cfg.dimension)
        .then((m) => setAutoLabel(m.auto_resolves_to.toUpperCase()))
        .catch(() => {});
    }, 250);
    return () => clearTimeout(t);
  }, [cfg?.n_samples, cfg?.dimension, cfg?.integrator]);  // eslint-disable-line react-hooks/exhaustive-deps

  const budget = useMemo(() => {
    if (!cfg) return 0;
    return cfg.integrator === "mc" ? cfg.n_samples : cfg.n_samples ** cfg.dimension;
  }, [cfg]);

  if (!meta || !cfg) return <p className="muted">loading…</p>;

  const set = (patch: Partial<RunConfig>) => setCfg({ ...cfg, ...patch });
  const overBudget = cfg.sampler === "mollmetric" && cfg.integrator !== "mc"
    && budget > meta.max_integration_nodes;

  const num = (key: keyof RunConfig, label: string, opts: { min?: number; step?: number } = {}) => (
    <label>
      <span className="lbl">{label}</span>
      <input type="number" value={cfg[key] as number} min={opts.min} step={opts.step ?? "any"}
        onChange={(e) => set({ [key]: Number(e.target.value) } as any)} />
    </label>
  );
  const sel = (key: keyof RunConfig, label: string, options: string[]) => (
    <label>
      <span className="lbl">{label}</span>
      <select value={cfg[key] as string} onChange={(e) => set({ [key]: e.target.value } as any)}>
        {options.map((o) => <option key={o}>{o}</option>)}
      </select>
    </label>
  );

  const submit = async () => {
    setError(null);
    try {
      const { id } = await api.submitJob(cfg);
      setJobId(id);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const runAgain = (job: JobInfo) => {
    setCfg({ ...job.config, name: bumpName(job.config.name) });
    setJobId(null);
    setClonedFrom(job.config.name);
    setNotes([]);
  };

  return (
    <div>
      <h1>New run</h1>

      <JobPanel jobId={jobId} onRunAgain={runAgain} />

      {clonedFrom && (
        <div className="note">
          ⧉ Cloned from <b>{clonedFrom}</b> — tweak and launch.
          {notes.map((n) => <div className="muted" key={n}>⚠️ {n}</div>)}
        </div>
      )}
      {error && <div className="note error">{error}</div>}

      <div className="card">
        <div className="grid c2" style={{ marginBottom: 12 }}>
          <label>
            <span className="lbl">Run name</span>
            <input value={cfg.name} placeholder="e.g. mixture_mollmetric_h05"
              onChange={(e) => set({ name: e.target.value })} />
          </label>
          <label>
            <span className="lbl">Target</span>
            <select value={cfg.target_kind}
              onChange={(e) => set({
                target_kind: e.target.value as RunConfig["target_kind"],
                components: e.target.value === "mixture" && cfg.components.length === 0
                  ? MIX_DEFAULTS.slice(0, 3) : cfg.components,
              })}>
              <option>gaussian</option>
              <option>mixture</option>
            </select>
          </label>
        </div>

        {cfg.target_kind === "gaussian" ? (
          <div className="grid c2">
            {num("target_mean", "target mean")}
            {num("target_cov", "target cov", { min: 1e-6 })}
          </div>
        ) : (
          <>
            <p className="muted">Scalar mean/cov are broadcast: mean m → (m, …, m), cov c → c·I.</p>
            {cfg.components.map((comp, k) => (
              <div className="grid c4" key={k} style={{ marginBottom: 8 }}>
                <label><span className="lbl">mean {k + 1}</span>
                  <input type="number" step="any" value={comp.mean} onChange={(e) => {
                    const cs = [...cfg.components];
                    cs[k] = { ...comp, mean: Number(e.target.value) };
                    set({ components: cs });
                  }} /></label>
                <label><span className="lbl">cov {k + 1}</span>
                  <input type="number" step="any" min={1e-6} value={comp.cov} onChange={(e) => {
                    const cs = [...cfg.components];
                    cs[k] = { ...comp, cov: Number(e.target.value) };
                    set({ components: cs });
                  }} /></label>
                <label><span className="lbl">weight {k + 1}</span>
                  <input type="number" step="any" min={1e-6} value={comp.weight} onChange={(e) => {
                    const cs = [...cfg.components];
                    cs[k] = { ...comp, weight: Number(e.target.value) };
                    set({ components: cs });
                  }} /></label>
                <div style={{ alignSelf: "end" }}>
                  <button onClick={() => set({ components: cfg.components.filter((_, i) => i !== k) })}
                          disabled={cfg.components.length <= 1}>✕</button>
                </div>
              </div>
            ))}
            <button disabled={cfg.components.length >= 5}
              onClick={() => set({
                components: [...cfg.components,
                             MIX_DEFAULTS[cfg.components.length % MIX_DEFAULTS.length]],
              })}>
              + component
            </button>
          </>
        )}

        <div className="grid c4" style={{ marginTop: 14 }}>
          {num("dimension", "dimension", { min: 1, step: 1 })}
          {num("count", "particles", { min: 10, step: 500 })}
          {num("steps", "steps", { min: 1, step: 1 })}
          {num("step_size", "step size", { min: 1e-6 })}
        </div>

        <div className="grid c3" style={{ marginTop: 12 }}>
          {sel("initial", "initial distribution", meta.initials)}
          {num("initial_mean", "initial mean")}
          {num("initial_cov", "initial cov", { min: 1e-6 })}
        </div>

        <div className="grid c3" style={{ marginTop: 12 }}>
          {sel("sampler", "sampler", meta.samplers)}
          {num("epsilon", "epsilon (blob/mollmetric)", { min: 1e-6 })}
          {sel("scale", "plot scale (y-x)", meta.scales)}
        </div>

        <div className="grid c4" style={{ marginTop: 12 }}>
          {sel("integrator", "integrator (mollmetric)", meta.integrators)}
          {num("n_samples",
               cfg.integrator === "mc" ? "n_samples (total draws)" : "n_samples (points / dimension)",
               { min: 1, step: 1 })}
          {num("report", "MMD report interval", { min: 1, step: 1 })}
          {sel("device", "device", meta.devices)}
        </div>

        {["auto", "sobol"].includes(cfg.integrator) && (
          <div className="grid c4" style={{ marginTop: 12 }}>
            <label>
              <span className="lbl">Sobol seed (blank = random)</span>
              <input value={cfg.integrator_seed ?? ""} onChange={(e) => set({
                integrator_seed: e.target.value.trim() === "" ? null : Number(e.target.value),
              })} />
            </label>
          </div>
        )}

        {cfg.sampler === "mollmetric" && (
          <p className="muted" style={{ marginTop: 10 }}>
            Integration budget: {budget.toLocaleString()} total nodes
            {cfg.integrator === "auto" && autoLabel && <> · Auto resolves to <b>{autoLabel}</b></>}
          </p>
        )}
        {overBudget && (
          <div className="note warn">
            This exceeds the limit of {meta.max_integration_nodes.toLocaleString()} integration
            nodes and cannot be launched.
          </div>
        )}

        <details style={{ margin: "12px 0" }}>
          <summary className="muted">Step-size warmup (optional)</summary>
          <div className="grid c2" style={{ marginTop: 8 }}>
            {num("warmup_size", "warmup step size (0 = off)", { min: 0 })}
            {num("warmup_steps", "warmup steps", { min: 0, step: 1 })}
          </div>
        </details>

        <label style={{ display: "flex", gap: 8, alignItems: "center", margin: "10px 0" }}>
          <input type="checkbox" style={{ width: "auto" }} checked={cfg.animate}
            onChange={(e) => set({ animate: e.target.checked })} />
          Render flow animations (slow — adds minutes)
        </label>

        <button className="primary" onClick={submit} disabled={overBudget || !cfg.name.trim()}>
          Launch
        </button>
        <span className="muted" style={{ marginLeft: 10 }}>
          Runs execute in the background — you can navigate away and come back.
        </span>
      </div>
    </div>
  );
}
