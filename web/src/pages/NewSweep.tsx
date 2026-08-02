import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type Meta, type RunConfig, type SweepAxis, type SweepMode, type SweepVariant } from "../api";

interface AxisDraft { param: string; text: string }
interface TupleRow { id: string; first: string; second: string }
// UI-only starter values, keyed by param. Switching an axis to a new param reseeds its
// values from here when the field is still untouched (see the param <select> below).
const SUGGESTED_VALUES: Record<string, string> = {
  epsilon: "0.25, 0.5, 1", step_size: "0.1, 0.5, 1", count: "1000, 5000, 10000",
  steps: "50, 100, 200", n_samples: "3, 5, 10", dimension: "2, 5, 8",
  target_cov: "1, 5, 10", target_mean: "-2, 0, 2", initial_cov: "0.5, 1, 2",
  initial_mean: "-2, 0, 2", warmup_size: "0.5, 1", warmup_steps: "10, 50", report: "1, 5, 10",
};
const MIX_DEFAULTS = [
  { mean: -4, cov: 1, weight: 1 }, { mean: 4, cov: 1, weight: 1 },
  { mean: 0, cov: 1, weight: 1 }, { mean: 2, cov: 1, weight: 1 },
  { mean: -2, cov: 1, weight: 1 },
];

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

export default function NewSweep() {
  const nav = useNavigate();
  const [meta, setMeta] = useState<Meta | null>(null);
  const [runNames, setRunNames] = useState<string[]>([]);
  const [name, setName] = useState("");
  const [base, setBase] = useState<RunConfig | null>(null);
  const [baseFrom, setBaseFrom] = useState<string>("");
  const [axes, setAxes] = useState<AxisDraft[]>([{ param: "epsilon", text: "0.25, 0.5, 1" }]);
  const [mode, setMode] = useState<SweepMode>("cartesian");
  const [tupleParams, setTupleParams] = useState<[string, string]>(["epsilon", "step_size"]);
  const [tupleRows, setTupleRows] = useState<TupleRow[]>([
    { id: crypto.randomUUID(), first: "", second: "" },
  ]);
  const [variants, setVariants] = useState<SweepVariant[]>([
    { label: "mollmetric", overrides: {
      sampler: "mollmetric", epsilon: 1, outer_convolution: true,
      integrator: "auto", n_samples: 3, integrator_seed: null,
    } },
    { label: "blob", overrides: { sampler: "blob", epsilon: 1 } },
  ]);
  const [gen, setGen] = useState({ min: 0.1, max: 1, count: 5, log: true, axis: 0 });
  // empty = off; when set, every member gets steps = flow_time / step_size
  const [flowTime, setFlowTime] = useState("");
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

  const intParams = useMemo(
    () => new Set((meta?.sweep_params ?? []).filter((p) => p.kind === "int").map((p) => p.key)),
    [meta]);
  const parsedAxes: SweepAxis[] = useMemo(
    () => axes.map((a) => ({ param: a.param, values: parseValues(a.text) })), [axes]);
  const tupleValidation = useMemo(() => {
    if (tupleParams[0] === tupleParams[1]) return { error: "Tuple parameters must be different.", values: [] as [number, number][] };
    if (tupleRows.length === 0) return { error: "Add at least one pair.", values: [] as [number, number][] };
    const values: [number, number][] = [];
    const seen = new Set<string>();
    for (let i = 0; i < tupleRows.length; i++) {
      const row = tupleRows[i];
      if (!row.first.trim() || !row.second.trim()) return { error: `Pair ${i + 1} is incomplete.`, values };
      const pair: [number, number] = [Number(row.first), Number(row.second)];
      if (!pair.every(Number.isFinite)) return { error: `Pair ${i + 1} contains a nonnumeric or nonfinite value.`, values };
      for (let j = 0; j < 2; j++) {
        if (intParams.has(tupleParams[j]) && !Number.isInteger(pair[j]))
          return { error: `${tupleParams[j]} requires an integer value (pair ${i + 1}).`, values };
        if (Object.is(pair[j], -0)) pair[j] = 0;
      }
      const key = JSON.stringify(pair);
      if (seen.has(key)) return { error: `Pair ${i + 1} duplicates an earlier pair.`, values };
      seen.add(key);
      values.push(pair);
    }
    return { error: null, values };
  }, [tupleParams, tupleRows, intParams]);
  const memberCount = useMemo(
    () => variants.length * (mode === "tuples" ? tupleValidation.values.length
      : parsedAxes.reduce((n, a) => n * Math.max(a.values.length, 0), 1)),
    [mode, variants, parsedAxes, tupleValidation.values.length]);
  // null = feature off; NaN = the user typed something unusable
  const flowTimeValue = useMemo(
    () => (flowTime.trim() === "" ? null : Number(flowTime)), [flowTime]);
  // steps each step_size on the grid would get, for the preview under the input
  const derivedSteps = useMemo(() => {
    if (flowTimeValue === null || !Number.isFinite(flowTimeValue) || flowTimeValue <= 0) return [];
    const sizes = mode === "tuples"
      ? (tupleParams[0] === "step_size" ? tupleValidation.values.map((v) => v[0])
        : tupleParams[1] === "step_size" ? tupleValidation.values.map((v) => v[1]) : [])
      : parsedAxes.find((a) => a.param === "step_size")?.values ?? [];
    const unique = [...new Set(sizes.length ? sizes : [base?.step_size ?? 1])];
    return unique.map((h) => ({ h, steps: Math.max(1, Math.round(flowTimeValue / h)) }));
  }, [flowTimeValue, mode, parsedAxes, tupleParams, tupleValidation.values, base?.step_size]);
  const validationError = flowTimeValue !== null
    && (!Number.isFinite(flowTimeValue) || flowTimeValue <= 0)
      ? "Total flow time must be a positive number, or blank to leave steps alone."
    : derivedSteps.some((d) => d.steps > 100_000)
      ? "Total flow time needs more than 100,000 steps at the smallest step size."
    : mode === "tuples" ? tupleValidation.error
    : axes.some((a) => a.text.split(",").some((s) => !s.trim() || !Number.isFinite(Number(s.trim()))))
      ? "Axis values must be complete, finite numbers separated by commas."
    : axes.some((a) => intParams.has(a.param) && parseValues(a.text).some((v) => !Number.isInteger(v)))
      ? "Integer-valued sweep parameters cannot contain fractional values."
    : parsedAxes.some((a) => a.values.length === 0) ? "Every axis needs at least one valid value."
    : new Set(parsedAxes.map((a) => a.param)).size !== parsedAxes.length ? "Sweep parameters must be different."
    : null;
  // Preflight the mollmetric integration-node budget (n_samples ** dimension) across every
  // variant × grid point, so an over-cap sweep is caught here instead of a backend 422.
  // Iterates the swept params generically, so adding a 3rd axis later needs no change.
  const budgetWarning = useMemo<string | null>(() => {
    if (!meta || !base) return null;
    const cap = meta.max_integration_nodes;
    const swept: Record<string, number[]> = mode === "tuples" ? {}
      : Object.fromEntries(parsedAxes.map((a) => [a.param, a.values]));
    const pointsFor = (variantN: number): Array<[number, number]> => {
      if (mode === "tuples") {
        return tupleValidation.values.map((row) => {
          const pick = (p: string, fallback: number) =>
            tupleParams[0] === p ? row[0] : tupleParams[1] === p ? row[1] : fallback;
          return [pick("n_samples", variantN), pick("dimension", base.dimension)];
        });
      }
      const nVals = swept["n_samples"]?.length ? swept["n_samples"] : [variantN];
      const dVals = swept["dimension"]?.length ? swept["dimension"] : [base.dimension];
      return [[Math.max(...nVals), Math.max(...dVals)]];  // budget grows in both → worst case
    };
    let worst: { label: string; n: number; d: number; nodes: number } | null = null;
    for (const v of variants) {
      const sampler = (v.overrides.sampler as string) ?? base.sampler;
      if (sampler !== "mollmetric") continue;
      const outerConvolution = (v.overrides.outer_convolution as boolean | undefined)
        ?? base.outer_convolution;
      if (!outerConvolution) continue;
      const integrator = (v.overrides.integrator as string) ?? base.integrator ?? "auto";
      if (integrator === "mc") continue;  // Monte Carlo is never node-capped
      const variantN = (v.overrides.n_samples as number) ?? base.n_samples;
      for (const [n, d] of pointsFor(variantN)) {
        if (!Number.isFinite(n) || !Number.isFinite(d)) continue;
        const nodes = Math.pow(n, d);
        if (nodes > cap && (!worst || nodes > worst.nodes)) worst = { label: v.label, n, d, nodes };
      }
    }
    if (!worst) return null;
    return `Variant "${worst.label}" at integration samples=${worst.n}, dimension=${worst.d} needs `
      + `${worst.nodes.toExponential(2)} integration nodes, above the limit of ${cap.toLocaleString()}. `
      + `Lower integration samples/dimension or use the "mc" integrator for that variant.`;
  }, [meta, base, variants, mode, parsedAxes, tupleParams, tupleValidation.values]);
  const valid = !!name.trim() && !validationError && !budgetWarning
    && memberCount >= 2 && memberCount <= 200
    && (base?.target_kind !== "mixture" || base.components.length > 0);

  if (!meta || !base) return <p className="muted">loading…</p>;

  const labelFor = (key: string) => meta.sweep_params.find((p) => p.key === key)?.label ?? key;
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
  const setVariantSampler = (i: number, sampler: RunConfig["sampler"]) => {
    const current = variants[i].overrides;
    const next: Partial<RunConfig> = { sampler };
    if (sampler !== "ula") next.epsilon = current.epsilon ?? 1;
    if (sampler === "mollmetric") {
      next.outer_convolution = current.outer_convolution ?? true;
      next.integrator = current.integrator ?? "auto";
      next.n_samples = current.n_samples ?? 3;
      next.integrator_seed = current.integrator_seed ?? null;
    }
    setVariant(i, { overrides: next });
  };

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      if (validationError) throw new Error(validationError);
      const flow_time = flowTimeValue;
      const { slug } = await api.createSweep(mode === "tuples"
        ? { name, base, mode, axes: [], tuples: { params: tupleParams, values: tupleValidation.values }, variants, flow_time }
        : { name, base, mode, axes: parsedAxes, tuples: null, variants, flow_time });
      nav(`/sweeps/${slug}`);
    } catch (e: any) {
      setError(e.message);
      setBusy(false);
    }
  };

  const sweptParams = new Set(mode === "tuples" ? tupleParams : parsedAxes.map((a) => a.param));

  return (
    <div>
      <h1>New sweep</h1>
      {error && <div className="note error">{error}</div>}

      <div className="card">
        <section className="fsec">
          <h3>Identity</h3>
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
            Start from defaults or an existing run, then set the shared configuration below.
            Swept parameters and variant settings take precedence.
          </p>
        </section>

        <section className="fsec">
          <h3>Final (target) distribution</h3>
          <div className="grid c2" style={{ marginBottom: 12 }}>
            <label>
              <span className="lbl">distribution</span>
              <select value={base.target_kind} onChange={(e) => {
                const target_kind = e.target.value as RunConfig["target_kind"];
                setB({
                  target_kind,
                  components: target_kind === "mixture" && base.components.length === 0
                    ? MIX_DEFAULTS.slice(0, 3) : base.components,
                });
              }}>
                <option value="gaussian">gaussian</option>
                <option value="mixture">mixture</option>
              </select>
            </label>
          </div>
          {base.target_kind === "gaussian" ? (
            <div className="grid c2">
              {num("target_mean", "final mean")}
              {num("target_cov", "final covariance")}
            </div>
          ) : (
            <>
              <p className="muted">Each scalar mean and covariance is broadcast across all dimensions.</p>
              {base.components.map((comp, k) => (
                <div className="comp" key={k}>
                  <span className="idx">{k + 1}</span>
                  <label><span className="lbl">mean</span>
                    <input type="number" step="any" value={comp.mean} onChange={(e) => {
                      const components = [...base.components];
                      components[k] = { ...comp, mean: Number(e.target.value) };
                      setB({ components });
                    }} /></label>
                  <label><span className="lbl">covariance</span>
                    <input type="number" step="any" min={1e-6} value={comp.cov} onChange={(e) => {
                      const components = [...base.components];
                      components[k] = { ...comp, cov: Number(e.target.value) };
                      setB({ components });
                    }} /></label>
                  <label><span className="lbl">weight</span>
                    <input type="number" step="any" min={1e-6} value={comp.weight} onChange={(e) => {
                      const components = [...base.components];
                      components[k] = { ...comp, weight: Number(e.target.value) };
                      setB({ components });
                    }} /></label>
                  <button onClick={() => setB({ components: base.components.filter((_, j) => j !== k) })}
                    disabled={base.components.length <= 1}>remove</button>
                </div>
              ))}
              <button className="ghost-add" disabled={base.components.length >= 5}
                onClick={() => setB({
                  components: [...base.components, MIX_DEFAULTS[base.components.length % MIX_DEFAULTS.length]],
                })}>+ component</button>
            </>
          )}
        </section>

        <section className="fsec">
          <h3>Initial distribution &amp; dynamics</h3>
          <div className="grid c4">
            {num("dimension", "dimension", 1)}
            {num("count", "particles", 500)}
            <label className={flowTimeValue !== null ? "dim" : ""}>
              <span className="lbl">steps</span>
              <input type="number" step={1} value={base.steps}
                disabled={flowTimeValue !== null}
                onChange={(e) => setB({ steps: Number(e.target.value) })} />
            </label>
            {num("step_size", "step size")}
          </div>
          <div className="grid c2" style={{ marginTop: 12 }}>
            <label>
              <span className="lbl">hold total flow time (blank = off)</span>
              <input type="number" step="any" value={flowTime} placeholder="e.g. 100"
                onChange={(e) => setFlowTime(e.target.value)} />
            </label>
            {derivedSteps.length > 0 && (
              <p className="muted" style={{ alignSelf: "end", margin: 0 }}>
                steps = flow time / step size, so every cell simulates the same interval:{" "}
                {derivedSteps.map((d) => `h=${d.h} → ${d.steps.toLocaleString()}`).join(", ")}
              </p>
            )}
          </div>
          <div className="grid c3" style={{ marginTop: 12 }}>
            {sel("initial", "initial distribution", meta.initials)}
            {num("initial_mean", "initial mean")}
            {num("initial_cov", "initial covariance")}
          </div>
          <details style={{ marginTop: 12 }}>
            <summary className="muted">Step-size warmup (optional)</summary>
            <div className="grid c2" style={{ marginTop: 8 }}>
              {num("warmup_size", "warmup step size (0 = off)")}
              {num("warmup_steps", "warmup steps", 1)}
            </div>
          </details>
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
                      onChange={(e) => setVariantSampler(i, e.target.value as RunConfig["sampler"])}>
                      {meta.samplers.map((s) => <option key={s}>{s}</option>)}
                    </select>
                  </label>
                  {v.overrides.sampler !== "ula" && (
                    <label className={sweptParams.has("epsilon") ? "dim" : ""}>
                      <span className="lbl">epsilon</span>
                      <input type="number" step="any" value={(v.overrides.epsilon as number) ?? 1}
                        onChange={(e) => setOverride(i, "epsilon", Number(e.target.value))} />
                    </label>
                  )}
                  {v.overrides.sampler === "mollmetric" && <>
                    <label>
                      <span className="lbl">outer convolution</span>
                      <select
                        value={((v.overrides.outer_convolution as boolean | undefined)
                          ?? base.outer_convolution) ? "enabled" : "disabled"}
                        onChange={(e) => setOverride(
                          i, "outer_convolution", e.target.value === "enabled"
                        )}>
                        <option value="enabled">enabled</option>
                        <option value="disabled">disabled</option>
                      </select>
                    </label>
                    <label className={((v.overrides.outer_convolution as boolean | undefined)
                      ?? base.outer_convolution) ? "" : "dim"}>
                      <span className="lbl">integrator</span>
                      <select value={(v.overrides.integrator as string) ?? "auto"}
                        disabled={!((v.overrides.outer_convolution as boolean | undefined)
                          ?? base.outer_convolution)}
                        onChange={(e) => setOverride(i, "integrator", e.target.value)}>
                        {meta.integrators.map((s) => <option key={s}>{s}</option>)}
                      </select>
                    </label>
                    <label className={sweptParams.has("n_samples")
                      || !((v.overrides.outer_convolution as boolean | undefined)
                        ?? base.outer_convolution) ? "dim" : ""}>
                      <span className="lbl">integration samples</span>
                      <input type="number" step={1} min={1} value={(v.overrides.n_samples as number) ?? 3}
                        disabled={!((v.overrides.outer_convolution as boolean | undefined)
                          ?? base.outer_convolution)}
                        onChange={(e) => setOverride(i, "n_samples", Number(e.target.value))} />
                    </label>
                    {["auto", "sobol"].includes((v.overrides.integrator as string) ?? "auto") && (
                      <label className={((v.overrides.outer_convolution as boolean | undefined)
                        ?? base.outer_convolution) ? "" : "dim"}>
                        <span className="lbl">Sobol seed (blank = random)</span>
                        <input className="mono" value={(v.overrides.integrator_seed as number | null) ?? ""}
                          disabled={!((v.overrides.outer_convolution as boolean | undefined)
                            ?? base.outer_convolution)}
                          placeholder="random" onChange={(e) => setOverride(i, "integrator_seed",
                            e.target.value.trim() === "" ? null : Number(e.target.value))} />
                      </label>
                    )}
                  </>}
                </div>
                {variants.length > 1 && (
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
          <h3>Output &amp; execution</h3>
          <div className="grid c3">
            {sel("scale", "plot scale (y-x)", meta.scales)}
            {num("report", "MMD report interval", 1)}
            {sel("device", "device", meta.devices)}
          </div>
          <p className="muted" style={{ margin: "10px 0 0" }}>
            Sweep members do not render flow animations.
          </p>
        </section>

        <section className="fsec">
          <h3>Sweep combinations</h3>
          <p className="muted" style={{ marginTop: 0 }}>
            Sweep any numeric parameter — dimension, integration samples, particle count and
            more, not just epsilon/step size.
          </p>
          <div className="toggle-group" style={{ marginBottom: 14 }}>
            <button className={mode === "cartesian" ? "on" : ""} onClick={() => setMode("cartesian")}>Full grid</button>
            <button className={mode === "tuples" ? "on" : ""} onClick={() => setMode("tuples")}>Paired tuples</button>
          </div>
          <p className="muted">{mode === "cartesian" ? "Test every combination of the selected values."
            : "Test only the explicitly listed parameter pairs."}</p>
          {mode === "cartesian" ? <>
          {axes.map((a, i) => (
            <div className="grid c3" key={i} style={{ marginBottom: 10 }}>
              <label>
                <span className="lbl">parameter</span>
                <select value={a.param} onChange={(e) => {
                  const param = e.target.value;
                  setAxes(axes.map((x, k) => {
                    if (k !== i) return x;
                    const untouched = x.text.trim() === "" || x.text === SUGGESTED_VALUES[x.param];
                    const text = untouched && SUGGESTED_VALUES[param] ? SUGGESTED_VALUES[param] : x.text;
                    return { param, text };
                  }));
                }}>
                  {meta.sweep_params.map((p) => <option key={p.key} value={p.key}>{p.label}</option>)}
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
              onClick={() => setAxes([...axes, { param: "step_size", text: SUGGESTED_VALUES.step_size }])}>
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
          </> : <>
            <div className="grid c2" style={{ marginBottom: 10 }}>
              {[0, 1].map((i) => (
                <label key={i}><span className="lbl">parameter {i + 1}</span>
                  <select value={tupleParams[i]} onChange={(e) => {
                    const next: [string, string] = [...tupleParams]; next[i] = e.target.value; setTupleParams(next);
                  }}>{meta.sweep_params.map((p) => <option key={p.key} value={p.key}>{p.label}</option>)}</select>
                </label>
              ))}
            </div>
            {tupleRows.map((row, i) => (
              <div className="grid c3" key={row.id} style={{ marginBottom: 10 }}>
                <label><span className="lbl">{labelFor(tupleParams[0])}</span><input className="mono" inputMode="decimal"
                  value={row.first} onChange={(e) => setTupleRows(tupleRows.map((r, k) => k === i ? { ...r, first: e.target.value } : r))} /></label>
                <label><span className="lbl">{labelFor(tupleParams[1])}</span><input className="mono" inputMode="decimal"
                  value={row.second} onChange={(e) => setTupleRows(tupleRows.map((r, k) => k === i ? { ...r, second: e.target.value } : r))} /></label>
                <div style={{ alignSelf: "end" }}><button onClick={() => setTupleRows(tupleRows.filter((_, k) => k !== i))}>remove pair</button></div>
              </div>
            ))}
            <button className="ghost-add" onClick={() => setTupleRows([...tupleRows,
              { id: crypto.randomUUID(), first: "", second: "" }])}>+ add pair</button>
            {tupleValidation.error && <div className="note error" style={{ marginTop: 10 }}>{tupleValidation.error}</div>}
          </>}
        </section>
      </div>

      {budgetWarning && <div className="note error">{budgetWarning}</div>}

      <div className="launchbar">
        <button className="primary" disabled={!valid || busy} onClick={submit}>
          Launch sweep
        </button>
        <span className={`muted mono ${memberCount > 200 ? "mmd-bad" : ""}`}>
          {memberCount} runs = {variants.length} variant(s)
          {mode === "tuples" ? ` × ${tupleValidation.values.length} paired point(s)`
            : parsedAxes.map((a) => ` × ${a.values.length} ${labelFor(a.param)}`)}
        </span>
        {memberCount > 50 && memberCount <= 200 && (
          <span className="muted">large sweep — this will take a while (runs are serial)</span>
        )}
        {memberCount > 200 && <span className="mmd-bad">above the 200-run cap</span>}
      </div>
    </div>
  );
}
