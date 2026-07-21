import { useCallback, useEffect, useMemo, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import type { CSSProperties } from "react";
import { api, jobEvents, type MemberResult, type SweepInfo } from "../api";
import CompareChart from "../components/CompareChart";
import { METRICS, SweepHeatmaps, SweepLineChart, type MetricKey } from "../components/SweepCharts";

export default function SweepDetail() {
  const { slug = "" } = useParams();
  const nav = useNavigate();
  const [sweep, setSweep] = useState<SweepInfo | null>(null);
  const [results, setResults] = useState<MemberResult[]>([]);
  const [metric, setMetric] = useState<MetricKey>("final_mmd");
  const [thresholdMult, setThresholdMult] = useState(2);
  // blank = derive from the best final result; set = an absolute bar every variant is
  // scored against, which is the only fair option when one variant is orders of
  // magnitude more accurate and "mult x best final" is unreachable for the other.
  const [thresholdAbs, setThresholdAbs] = useState("");
  const [threshold, setThreshold] = useState<number | null>(null);
  const [logX, setLogX] = useState(false);
  const [logY, setLogY] = useState(false);
  const [picked, setPicked] = useState<Record<string, number> | null>(null);
  const [confirm, setConfirm] = useState<null | "keep" | "wipe">(null);
  const [error, setError] = useState<string | null>(null);
  const [animating, setAnimating] = useState<Set<string>>(new Set());

  const doneCount = sweep?.members.filter((m) => m.status === "done").length ?? 0;
  const active = sweep?.members.some((m) => ["queued", "running"].includes(m.status)) ?? false;
  const failedMembers = sweep?.members.filter((m) => m.status === "failed") ?? [];

  const refresh = useCallback(() => {
    api.sweep(slug).then(setSweep).catch((e) => setError(e.message));
  }, [slug]);

  const dropAnimating = (run: string) =>
    setAnimating((s) => { const n = new Set(s); n.delete(run); return n; });

  const animateMember = async (run: string) => {
    setAnimating((s) => new Set(s).add(run));
    try {
      const { id } = await api.animateRun(run);
      jobEvents(id, (j) => {
        if (["done", "failed", "cancelled"].includes(j.status)) {
          dropAnimating(run);
          if (j.status !== "done") setError(`animation ${j.status} for ${run}: ${j.error ?? ""}`);
        }
      });
    } catch (e: any) {
      dropAnimating(run);
      setError(e.message);
    }
  };

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 4000);
    return () => clearInterval(t);
  }, [refresh]);

  const absValue = thresholdAbs.trim() === "" ? null : Number(thresholdAbs);
  const absActive = absValue != null && Number.isFinite(absValue) && absValue > 0;

  useEffect(() => {
    if (doneCount === 0) return;
    api.sweepResults(slug, thresholdMult, absActive ? absValue : null)
      .then((r) => { setResults(r.results); setThreshold(r.threshold); })
      .catch((e) => setError(e.message));
  }, [slug, doneCount, thresholdMult, absActive, absValue]);

  const pickedRuns = useMemo(() => {
    if (!sweep || !picked) return [];
    return sweep.members
      .filter((m) => m.status === "done"
        && Object.entries(picked).every(([p, v]) => m.coords[p] === v))
      .map((m) => m.run);
  }, [sweep, picked]);

  if (!sweep) return <p className="muted">{error ?? "loading…"}</p>;

  const counts: Record<string, number> = {};
  for (const m of sweep.members) counts[m.status] = (counts[m.status] ?? 0) + 1;
  const needsThreshold = METRICS.find((m) => m.key === metric)!.threshold;
  // cells that finished but never reached the bar, so the threshold metrics are blank
  const unscored = needsThreshold
    ? results.filter((r) => r.steps_to_threshold == null).length : 0;

  const tiles: [string, string, string][] = [
    ["Done", `${doneCount}/${sweep.members.length}`, "var(--green)"],
    ["Running", String(counts["running"] ?? 0), "var(--blue)"],
    ["Queued", String(counts["queued"] ?? 0), "var(--yellow)"],
    ["Failed / cancelled", String((counts["failed"] ?? 0) + (counts["cancelled"] ?? 0)), "var(--red)"],
  ];

  const doDelete = async (withRuns: boolean) => {
    try {
      await api.deleteSweep(slug, withRuns);
      nav("/sweeps");
    } catch (e: any) {
      setError(e.message);
      setConfirm(null);
    }
  };

  return (
    <div>
      <h1 className="mono">{sweep.name}</h1>
      {error && <div className="note error">{error}</div>}

      <div className="tiles">
        {tiles.map(([k, v, tint]) => (
          <div className="tile" key={k} style={{ "--tint": tint } as CSSProperties}>
            <div className="k">{k}</div><div className="v">{v}</div>
          </div>
        ))}
      </div>

      {failedMembers.length > 0 && (
        <div className="note error">
          <b>{failedMembers.length} sweep member{failedMembers.length === 1 ? "" : "s"} failed.</b>
          {failedMembers.map((m) => (
            <div key={m.run} className="mono" style={{ marginTop: 6 }}>
              {m.run}: {m.error ?? "runner failed without an error message"}
            </div>
          ))}
        </div>
      )}

      <div className="bar">
        {active && (
          <button className="danger"
            onClick={() => api.cancelSweep(slug).then(refresh).catch(() => {})}>
            ✕ Cancel remaining
          </button>
        )}
        <button className="danger" onClick={() => setConfirm("keep")}>🗑 Delete sweep…</button>
        <span className="muted">
          {sweep.variants.map((v) => v.label).join(" vs ")} ·{" "}
          {sweep.mode === "tuples"
            ? `Paired sweep: ${sweep.tuples?.values.length ?? sweep.members.length / sweep.variants.length} selected ${sweep.axes.map((a) => a.param).join("/")} combinations`
            : `Full grid: ${sweep.axes.map((a) => `${a.values.length} ${a.param} values`).join(" × ")}`}
        </span>
      </div>

      <details>
        <summary className="muted">Member status grid ({sweep.members.length})</summary>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6, margin: "10px 0" }}>
          {sweep.members.map((m) => {
            const dim = Number(m.coords.dimension ?? sweep.base.dimension);
            return (
              <span key={m.run} className={`status status-${m.status}`}
                title={m.error ? `${m.run}: ${m.error}` : m.run}>
                {m.variant} {Object.entries(m.coords).map(([p, v]) => `${p}=${v}`).join(" ")}
                {m.status === "done" && dim >= 2 && (
                  <button title="Generate flow animation for this member"
                    disabled={animating.has(m.run)}
                    onClick={() => animateMember(m.run)}
                    style={{ marginLeft: 6, padding: "0 5px", fontSize: "0.85em",
                             lineHeight: 1.4, background: "transparent",
                             border: "1px solid var(--border-hi)", borderRadius: 5 }}>
                    {animating.has(m.run) ? "…" : "🎞"}
                  </button>
                )}
              </span>
            );
          })}
        </div>
      </details>

      {doneCount > 0 && (
        <>
          <h2>Head-to-head</h2>
          <div className="bar">
            <label style={{ width: 260 }}>
              <span className="lbl">metric</span>
              <select value={metric} onChange={(e) => setMetric(e.target.value as MetricKey)}>
                {METRICS.map((m) => <option key={m.key} value={m.key}>{m.label}</option>)}
              </select>
            </label>
            {needsThreshold && (
              <>
                <label style={{ width: 200 }} className={absActive ? "dim" : ""}>
                  <span className="lbl">
                    threshold = mult × best final
                    {!absActive && threshold != null && ` (${threshold.toExponential(2)})`}
                  </span>
                  <input type="number" step="any" min={1} value={thresholdMult} disabled={absActive}
                    onChange={(e) => setThresholdMult(Number(e.target.value) || 2)} />
                </label>
                <label style={{ width: 200 }}>
                  <span className="lbl">or absolute threshold (blank = off)</span>
                  <input type="number" step="any" min={0} value={thresholdAbs} placeholder="e.g. 1e-3"
                    onChange={(e) => setThresholdAbs(e.target.value)} />
                </label>
                {unscored > 0 && (
                  <p className="muted" style={{ alignSelf: "end", margin: 0, maxWidth: 380 }}>
                    {unscored} of {results.length} finished cells never reach this threshold and
                    stay blank{!absActive && " — set an absolute threshold both variants can hit"}.
                  </p>
                )}
              </>
            )}
            {sweep.axes.length === 1 && (
              <>
                <span className="toggle-group">
                  <button className={logX ? "" : "on"} onClick={() => setLogX(false)}>lin x</button>
                  <button className={logX ? "on" : ""} onClick={() => setLogX(true)}>log x</button>
                </span>
                <span className="toggle-group">
                  <button className={logY ? "" : "on"} onClick={() => setLogY(false)}>lin y</button>
                  <button className={logY ? "on" : ""} onClick={() => setLogY(true)}>log y</button>
                </span>
              </>
            )}
          </div>

          <div className="card">
            {sweep.axes.length === 1 ? (
              <SweepLineChart sweep={sweep} results={results} metric={metric}
                              logX={logX} logY={logY} onPick={setPicked} />
            ) : (
              <SweepHeatmaps sweep={sweep} results={results} metric={metric} onPick={setPicked} />
            )}
            <p className="muted" style={{ margin: "6px 0 0" }}>
              Click a point / cell to overlay the convergence curves at those coordinates.
              {sweep.mode === "tuples" && " Blank heatmap cells represent combinations that were not run."}
            </p>
          </div>

          {picked && pickedRuns.length > 0 && (
            <>
              <h2 className="mono">
                curves @ {Object.entries(picked).map(([p, v]) => `${p}=${v}`).join(", ")}
              </h2>
              <div className="card">
                <CompareChart names={pickedRuns} />
              </div>
            </>
          )}
        </>
      )}

      {confirm && (
        <div className="modal-backdrop" onClick={() => setConfirm(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <p>Delete sweep <b className="mono">{sweep.name}</b>?</p>
            <p className="muted">Member runs can be kept (they stay in Experiments) or removed with it.</p>
            <div className="bar">
              <button onClick={() => doDelete(false)}>Delete, keep runs</button>
              <button className="danger" onClick={() => doDelete(true)}>Delete sweep + runs</button>
              <button onClick={() => setConfirm(null)}>Cancel</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
