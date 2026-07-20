import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type Meta, type RunConfig, type SweepAxis, type SweepVariant } from "../api";

interface AxisDraft { param: string; text: string }

function parseValues(text: string): number[] {
  return [...new Set(text.split(",").map((s) => Number(s.trim()))
    .filter((v) => Number.isFinite(v)))];
}

function spaced(min: number, max: number, count: number, log: boolean): number[] {
  if (count < 2) return [min];
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    const t = i / (count - 1);
    out.push(log ? Math.exp(Math.log(min) + t * (Math.log(max) - Math.log(min)))
                 : min + t * (max - min));
  }
  return out.map((v) => Number(v.toPrecision(4)));
}

const VARIANT_FIELDS = ["sampler", "epsilon", "integrator", "n_samples"] as const;

export default function NewSweep() {
  const nav = useNavigate();
  const [meta, setMeta] = useState<Meta | null>(null);
  const [runNames, setRunNames] = useState<string[]>([]);
  const [name, setName] = useState("");
  const [base, setBase] = useState<RunConfig | null>(null);
  const [baseFrom, setBaseFrom] = useState<string>("");
  const [axes, setAxes] = useState<AxisDraft[]>([{ param: "epsilon", text: "0.25, 0.5, 1" }]);
  const [variants, setVariants] = useState<SweepVariant[]>([
    { label: "mollmetric", overrides: { sampler: "mollmetric", epsilon: 1, integrator: "auto", n_samples: 3 } },
    { label: "blob", overrides: { sampler: "blob", epsilon: 1 } },
  ]);
  const [gen, setGen] = useState({ min: 0.1, max: 1, count: 5, log: true, axis: 0 });
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.meta().then((m) => { setMeta(m); setBase({ ...m.defaults }); })
      .catch((e) => setError(e.message));
    api.runs().then((d) => setRunNames(d.runs.map((r) => r.name))).catch(() => {});
  }, []);

  const loadBaseFrom = async (runName: string) => {
    setBaseFrom(runName);
    if (!runName) return;
    try {
      const p = await api.prefill(runName);
      setBase({ ...p.config, name: "" });
    } catch (e: any) {
      setError(`prefill failed: ${e.message}`);
    }
  };

  const parsedAxes: SweepAxis[] = useMemo(
    () => axes.map((a) => ({ param: a.param, values: parseValues(a.text) })), [axes]);
  const memberCount = useMemo(
    () => variants.length * parsedAxes.reduce((n, a) => n * Math.max(a.values.length, 0), 1),
    [variants, parsedAxes]);
  const valid = !!name.trim() && parsedAxes.every((a) => a.values.length > 0)
    && memberCount >= 2 && memberCount <= 200;

  if (!meta || !base) return <p className="muted">loading…</p>;

  const setB = (patch: Partial<RunConfig>) => setBase({ ...base, ...patch });
  const num = (key: keyof RunConfig, label: string, step?: number) => (
    <label>
      <span className="lbl">{label}</span>
      <input type="number" step={step ?? "any"} value={base[key] as number}
        onChange={(e) => setB({ [key]: Number(e.target.value) } as any)} />
    </label>
  );
  const sel = (key: keyof RunConfig, label: string, options: string[]) => (
    <label>
      <span className="lbl">{label}</span>
      <select value={base[key] as string} onChange={(e) => setB({ [key]: e.target.value } as any)}>
        {options.map((o) => <option key={o}>{o}</option>)}
      </select>
    </label>
  );

  const setVariant = (i: number, patch: Partial<SweepVariant>) =>
    setVariants(variants.map((v, k) => (k === i ? { ...v, ...patch } : v)));
  const setOverride = (i: number, key: string, value: any) =>
    setVariant(i, { overrides: { ...variants[i].overrides, [key]: value } });

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      const { slug } = await api.createSweep({ name, base, axes: parsedAxes, variants });
      nav(`/sweeps/${slug}`);
    } catch (e: any) {
      setError(e.message);
      setBusy(false);
    }
  };

  const sweptParams = new Set(parsedAxes.map((a) => a.param));

  return (
    <div>
      <h1>New sweep</h1>
      {error && <div className="note error">{error}</div>}

      <div className="card">
        <section className="fsec">
          <h3>Identity &amp; base config</h3>
          <div className="grid c2">
            <label>
              <span className="lbl">Sweep name</span>
              <input className="mono" value={name} placeholder="e.g. eps_vs_h_moll_blob"
                onChange={(e) => setName(e.target.value)} />
            </label>
            <label>
              <span className="lbl">Start from existing run (optional)</span>
              <select value={baseFrom} onChange={(e) => loadBaseFrom(e.target.value)}>
                <option value="">— defaults —</option>
                {runNames.map((n) => <option key={n}>{n}</option>)}
              </select>
            </label>
          </div>
          <p className="muted" style={{ margin: "12px 0 8px" }}>
            Shared settings for every member (swept params and variant overrides win):
          </p>
          <div className="grid c4">
            {num("dimension", "dimension", 1)}
            {num("count", "particles", 500)}
            {num("steps", "steps", 1)}
            {num("step_size", "step size")}
          </div>
          <div className="grid c4" style={{ marginTop: 10 }}>
            {num("target_cov", "target cov")}
            {sel("initial", "initial", meta.initials)}
            {num("report", "report interval", 1)}
            {sel("device", "device", meta.devices)}
          </div>
        </section>

        <section className="fsec">
          <h3>Variants (head to head)</h3>
          <div className="grid c2">
            {variants.map((v, i) => (
              <div className="comp" key={i}
                   style={{ gridTemplateColumns: "1fr", alignItems: "stretch" }}>
                <label>
                  <span className="lbl">label</span>
                  <input className="mono" value={v.label}
                    onChange={(e) => setVariant(i, { label: e.target.value })} />
                </label>
                <div className="grid c2">
                  <label>
                    <span className="lbl">sampler</span>
                    <select value={(v.overrides.sampler as string) ?? "mollmetric"}
                      onChange={(e) => setOverride(i, "sampler", e.target.value)}>
                      {meta.samplers.map((s) => <option key={s}>{s}</option>)}
                    </select>
                  </label>
                  <label className={sweptParams.has("epsilon") ? "dim" : ""}>
                    <span className="lbl">epsilon</span>
                    <input type="number" step="any" value={(v.overrides.epsilon as number) ?? 1}
                      onChange={(e) => setOverride(i, "epsilon", Number(e.target.value))} />
                  </label>
                  <label>
                    <span className="lbl">integrator</span>
                    <select value={(v.overrides.integrator as string) ?? "auto"}
                      onChange={(e) => setOverride(i, "integrator", e.target.value)}>
                      {meta.integrators.map((s) => <option key={s}>{s}</option>)}
                    </select>
                  </label>
                  <label className={sweptParams.has("n_samples") ? "dim" : ""}>
                    <span className="lbl">n_samples</span>
                    <input type="number" step={1} value={(v.overrides.n_samples as number) ?? 3}
                      onChange={(e) => setOverride(i, "n_samples", Number(e.target.value))} />
                  </label>
                </div>
                {variants.length > 2 && (
                  <button onClick={() => setVariants(variants.filter((_, k) => k !== i))}>
                    ✕ remove variant
                  </button>
                )}
              </div>
            ))}
          </div>
          <button className="ghost-add" disabled={variants.length >= 4}
            onClick={() => setVariants([...variants,
              { label: `variant_${variants.length + 1}`, overrides: { sampler: "ula" } }])}>
            + variant
          </button>
        </section>

        <section className="fsec">
          <h3>Swept axes</h3>
          {axes.map((a, i) => (
            <div className="grid c3" key={i} style={{ marginBottom: 10 }}>
              <label>
                <span className="lbl">parameter</span>
                <select value={a.param}
                  onChange={(e) => setAxes(axes.map((x, k) => k === i ? { ...x, param: e.target.value } : x))}>
                  {(meta as any).sweepable_params.map((p: string) => <option key={p}>{p}</option>)}
                </select>
              </label>
              <label>
                <span className="lbl">values (comma-separated) — {parseValues(a.text).length} value(s)</span>
                <input className="mono" value={a.text}
                  onChange={(e) => setAxes(axes.map((x, k) => k === i ? { ...x, text: e.target.value } : x))} />
              </label>
              <div style={{ alignSelf: "end" }}>
                {axes.length > 1 && (
                  <button onClick={() => setAxes(axes.filter((_, k) => k !== i))}>✕ remove axis</button>
                )}
              </div>
            </div>
          ))}
          {axes.length < 2 && (
            <button className="ghost-add"
              onClick={() => setAxes([...axes, { param: "step_size", text: "0.5, 1" }])}>
              + second axis
            </button>
          )}

          <div className="budget" style={{ marginTop: 14 }}>
            <span className="lab">Generate values</span>
            <input type="number" step="any" style={{ width: 90 }} value={gen.min}
              onChange={(e) => setGen({ ...gen, min: Number(e.target.value) })} />
            <span className="muted">to</span>
            <input type="number" step="any" style={{ width: 90 }} value={gen.max}
              onChange={(e) => setGen({ ...gen, max: Number(e.target.value) })} />
            <span className="muted">×</span>
            <input type="number" step={1} style={{ width: 70 }} value={gen.count}
              onChange={(e) => setGen({ ...gen, count: Number(e.target.value) })} />
            <span className="toggle-group">
              <button className={gen.log ? "" : "on"} onClick={() => setGen({ ...gen, log: false })}>lin</button>
              <button className={gen.log ? "on" : ""} onClick={() => setGen({ ...gen, log: true })}>log</button>
            </span>
            {axes.length > 1 && (
              <span className="toggle-group">
                {axes.map((a, i) => (
                  <button key={i} className={gen.axis === i ? "on" : ""}
                    onClick={() => setGen({ ...gen, axis: i })}>axis {i + 1}</button>
                ))}
              </span>
            )}
            <button onClick={() => {
              const vals = spaced(gen.min, gen.max, gen.count, gen.log);
              const i = Math.min(gen.axis, axes.length - 1);
              setAxes(axes.map((x, k) => k === i ? { ...x, text: vals.join(", ") } : x));
            }}>Fill</button>
          </div>
        </section>
      </div>

      <div className="launchbar">
        <button className="primary" disabled={!valid || busy} onClick={submit}>
          Launch sweep
        </button>
        <span className={`muted mono ${memberCount > 200 ? "mmd-bad" : ""}`}>
          {memberCount} runs = {variants.length} variant(s)
          {parsedAxes.map((a) => ` × ${a.values.length} ${a.param}`)}
        </span>
        {memberCount > 50 && memberCount <= 200 && (
          <span className="muted">large sweep — this will take a while (runs are serial)</span>
        )}
        {memberCount > 200 && <span className="mmd-bad">above the 200-run cap</span>}
      </div>
    </div>
  );
}
