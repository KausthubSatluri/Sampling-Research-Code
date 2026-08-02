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
    if (!cfg || !cfg.outer_convolution || cfg.integrator !== "auto") {
      setAutoLabel("");
      return;
    }
    const t = setTimeout(() => {
      api.meta(cfg.n_samples, cfg.dimension)
        .then((m) => setAutoLabel(m.auto_resolves_to.toUpperCase()))
        .catch(() => {});
    }, 250);
    return () => clearTimeout(t);
  }, [cfg?.n_samples, cfg?.dimension, cfg?.integrator, cfg?.outer_convolution]);  // eslint-disable-line react-hooks/exhaustive-deps

  const budget = useMemo(() => {
    if (!cfg) return 0;
    return cfg.integrator === "mc" ? cfg.n_samples : cfg.n_samples ** cfg.dimension;
  }, [cfg]);

  if (!meta || !cfg) return <p className="muted">loading…</p>;

  const set = (patch: Partial<RunConfig>) => setCfg({ ...cfg, ...patch });
  const overBudget = cfg.sampler === "mollmetric" && cfg.outer_convolution
    && cfg.integrator !== "mc" && budget > meta.max_integration_nodes;
  const isMoll = cfg.sampler === "mollmetric";

  const num = (
    key: keyof RunConfig,
    label: string,
    opts: { min?: number; step?: number; disabled?: boolean } = {},
  ) => (
    <label>
      <span className="lbl">{label}</span>
      <input type="number" value={cfg[key] as number} min={opts.min} step={opts.step ?? "any"}
        disabled={opts.disabled}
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
  const seg = (
    label: string,
    value: string,
    options: string[],
    onPick: (v: string) => void,
    disabled = false,
  ) => (
    <div>
      <span className="lbl">{label}</span>
      <div className="toggle-group seg" role="radiogroup" aria-label={label}>
        {options.map((o) => (
          <button key={o} type="button" className={value === o ? "on" : ""}
            disabled={disabled}
            onClick={() => onPick(o)}>{o}</button>
        ))}
      </div>
    </div>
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

  const budgetPct = Math.min(100, (100 * budget) / meta.max_integration_nodes);

  return (
    <div>
      <h1>New run</h1>

      <JobPanel jobId={jobId} onRunAgain={runAgain} />

      {clonedFrom && (
        <div className="note">
          ⧉ Cloned from <b className="mono">{clonedFrom}</b> — tweak and launch.
          {notes.map((n) => <div className="muted" key={n}>⚠️ {n}</div>)}
        </div>
      )}
      {error && <div className="note error">{error}</div>}

      <div className="card">
        <section className="fsec">
          <h3>Identity</h3>
          <div className="grid c2">
            <label>
              <span className="lbl">Run name</span>
              <input className="mono" value={cfg.name} placeholder="e.g. mixture_mollmetric_h05"
                onChange={(e) => set({ name: e.target.value })} />
            </label>
          </div>
        </section>

        <section className="fsec">
          <h3>Target</h3>
          <div className="grid c2" style={{ marginBottom: 12 }}>
            {seg("Target kind", cfg.target_kind, ["gaussian", "mixture"], (v) => set({
              target_kind: v as RunConfig["target_kind"],
              components: v === "mixture" && cfg.components.length === 0
                ? MIX_DEFAULTS.slice(0, 3) : cfg.components,
            }))}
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
                <div className="comp" key={k}>
                  <span className="idx">{k + 1}</span>
                  <label><span className="lbl">mean</span>
                    <input type="number" step="any" value={comp.mean} onChange={(e) => {
                      const cs = [...cfg.components];
                      cs[k] = { ...comp, mean: Number(e.target.value) };
                      set({ components: cs });
                    }} /></label>
                  <label><span className="lbl">cov</span>
                    <input type="number" step="any" min={1e-6} value={comp.cov} onChange={(e) => {
                      const cs = [...cfg.components];
                      cs[k] = { ...comp, cov: Number(e.target.value) };
                      set({ components: cs });
                    }} /></label>
                  <label><span className="lbl">weight</span>
                    <input type="number" step="any" min={1e-6} value={comp.weight} onChange={(e) => {
                      const cs = [...cfg.components];
                      cs[k] = { ...comp, weight: Number(e.target.value) };
                      set({ components: cs });
                    }} /></label>
                  <button onClick={() => set({ components: cfg.components.filter((_, i) => i !== k) })}
                          disabled={cfg.components.length <= 1}>✕</button>
                </div>
              ))}
              <button className="ghost-add" disabled={cfg.components.length >= 5}
                onClick={() => set({
                  components: [...cfg.components,
                               MIX_DEFAULTS[cfg.components.length % MIX_DEFAULTS.length]],
                })}>
                + component
              </button>
            </>
          )}
        </section>

        <section className="fsec">
          <h3>Dynamics</h3>
          <div className="grid c4">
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
          <details style={{ marginTop: 12 }}>
            <summary className="muted">Step-size warmup (optional)</summary>
            <div className="grid c2" style={{ marginTop: 8 }}>
              {num("warmup_size", "warmup step size (0 = off)", { min: 0 })}
              {num("warmup_steps", "warmup steps", { min: 0, step: 1 })}
            </div>
          </details>
        </section>

        <section className="fsec">
          <h3>Sampler &amp; integration</h3>
          <div className="grid c2" style={{ marginBottom: 12 }}>
            {seg("Sampler", cfg.sampler, meta.samplers, (v) => set({ sampler: v as RunConfig["sampler"] }))}
            <div className={cfg.sampler === "ula" ? "dim" : ""}>
              {num("epsilon", "epsilon (blob/mollmetric)", { min: 1e-6 })}
            </div>
          </div>
          <div className={isMoll ? "" : "dim"}>
            <div className="grid c2" style={{ marginBottom: 12 }}>
              {seg("Outer convolution", cfg.outer_convolution ? "enabled" : "disabled",
                   ["enabled", "disabled"],
                   (v) => set({ outer_convolution: v === "enabled" }),
                   !isMoll)}
              <div />
            </div>
            <div className={cfg.outer_convolution ? "" : "dim"}>
              <div className="grid c2" style={{ marginBottom: 12 }}>
                {seg("Integrator", cfg.integrator, meta.integrators,
                     (v) => set({ integrator: v as RunConfig["integrator"] }),
                     !isMoll || !cfg.outer_convolution)}
                <div className="grid c2">
                  {num("n_samples",
                       cfg.integrator === "mc" ? "n_samples (total draws)" : "n_samples (points / dimension)",
                       { min: 1, step: 1, disabled: !isMoll || !cfg.outer_convolution })}
                  {["auto", "sobol"].includes(cfg.integrator) ? (
                    <label>
                      <span className="lbl">Sobol seed (blank = random)</span>
                      <input className="mono" value={cfg.integrator_seed ?? ""} placeholder="random"
                        disabled={!isMoll || !cfg.outer_convolution}
                        onChange={(e) => set({
                          integrator_seed: e.target.value.trim() === "" ? null : Number(e.target.value),
                        })} />
                    </label>
                  ) : <div />}
                </div>
              </div>
              {isMoll && cfg.outer_convolution && (
                <div className={`budget${overBudget ? " over" : ""}`}>
                  <div>
                    <div className="lab">Integration budget</div>
                    <div className="val">{budget.toLocaleString()} nodes</div>
                  </div>
                  <div className="track"><div className="fill" style={{ width: `${budgetPct}%` }} /></div>
                  <div className="resolve">
                    {cfg.integrator === "auto" && autoLabel && <>auto resolves to <b>{autoLabel}</b> · </>}
                    limit {meta.max_integration_nodes.toLocaleString()}
                  </div>
                </div>
              )}
            </div>
            {overBudget && (
              <div className="note warn">
                This exceeds the limit of {meta.max_integration_nodes.toLocaleString()} integration
                nodes and cannot be launched.
              </div>
            )}
          </div>
        </section>

        <section className="fsec">
          <h3>Output</h3>
          <div className="grid c4">
            {sel("scale", "plot scale (y-x)", meta.scales)}
            {num("report", "MMD report interval", { min: 1, step: 1 })}
            {sel("device", "device", meta.devices)}
            <label style={{ display: "flex", gap: 8, alignItems: "center", marginTop: 20 }}>
              <input type="checkbox" style={{ width: "auto" }} checked={cfg.animate}
                onChange={(e) => set({ animate: e.target.checked })} />
              <span style={{ fontSize: 13 }}>Render flow animations (slow)</span>
            </label>
          </div>
        </section>
      </div>

      <div className="launchbar">
        <button className="primary" onClick={submit} disabled={overBudget || !cfg.name.trim()}>
          Launch run
        </button>
        <span className="muted">
          Runs execute in the background — you can navigate away and come back.
        </span>
      </div>
    </div>
  );
}
