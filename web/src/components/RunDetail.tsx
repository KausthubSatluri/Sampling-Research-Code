import { useEffect, useRef, useState, type CSSProperties } from "react";
import { useNavigate } from "react-router-dom";
import { api, artifactUrl, jobEvents, type RunSummary } from "../api";

const GIFS: [string, string][] = [
  ["flow_landscape_2d.gif", "2D landscape flow"],
  ["coord_morph.gif", "Coordinate-0 density morph"],
];

export default function RunDetail({ run, onAnimated }: {
  run: RunSummary; onAnimated?: () => void;
}) {
  const nav = useNavigate();
  const [animBusy, setAnimBusy] = useState(false);
  const [animStatus, setAnimStatus] = useState<string | null>(null);
  const [animError, setAnimError] = useState<string | null>(null);
  const unsub = useRef<(() => void) | null>(null);
  useEffect(() => () => unsub.current?.(), []);  // close the SSE stream on unmount

  const tiles: [string, string, string][] = [
    ["Final MMD²", run.final_mmd == null ? "—" : run.final_mmd.toExponential(3), "var(--green)"],
    ["Steps run", String(run.steps_run || run.params.steps), "var(--violet)"],
    ["Mean step time", run.mean_step_ms == null ? "—" : `${run.mean_step_ms.toFixed(1)} ms`, "var(--blue)"],
    ["Particles", run.params.count.toLocaleString(), "var(--orange)"],
  ];
  const gifs = GIFS.filter(([f]) => run.artifacts.includes(f));
  const canAnimate = gifs.length === 0 && Number(run.params.dimension) >= 2;

  const generate = async () => {
    setAnimBusy(true);
    setAnimError(null);
    setAnimStatus("queued…");
    try {
      const { id } = await api.animateRun(run.name);
      unsub.current = jobEvents(id, (j) => {
        if (j.status === "running") {
          setAnimStatus(j.stage ?? (j.total ? `re-simulating… ${j.step}/${j.total}` : "re-simulating…"));
        } else if (j.status === "done") {
          setAnimBusy(false);
          setAnimStatus(null);
          onAnimated?.();  // refresh so the new GIFs surface
        } else if (j.status === "failed" || j.status === "cancelled") {
          setAnimBusy(false);
          setAnimStatus(null);
          setAnimError(j.error ?? `animation ${j.status}`);
        }
      });
    } catch (e: any) {
      setAnimBusy(false);
      setAnimStatus(null);
      setAnimError(e.message);
    }
  };

  return (
    <div className="card">
      <div className="tiles">
        {tiles.map(([k, v, tint]) => (
          <div className="tile" key={k} style={{ "--tint": tint } as CSSProperties}>
            <div className="k">{k}</div><div className="v">{v}</div>
          </div>
        ))}
      </div>
      <div className="bar">
        <button onClick={() => nav("/new", { state: { cloneFrom: run.name } })}>
          ⧉ Clone &amp; edit {run.name}
        </button>
        {canAnimate && (
          <button disabled={animBusy} onClick={generate}>
            🎞 {animBusy ? (animStatus ?? "working…") : "Generate animation"}
          </button>
        )}
      </div>
      {animError && <div className="note error">{animError}</div>}
      <details>
        <summary className="muted">Full parameters</summary>
        <pre>{JSON.stringify(run.params, null, 2)}</pre>
      </details>
      {run.artifacts.includes("mmd_over_time.png") && (
        <img className="fullimg" src={artifactUrl(run.name, "mmd_over_time.png")}
             alt="convergence plot" style={{ marginTop: 12, maxWidth: 640 }} />
      )}
      {gifs.length > 0 ? (
        <div className="imgrow" style={{ marginTop: 12 }}>
          {gifs.map(([f, caption]) => (
            <figure key={f}>
              <img src={artifactUrl(run.name, f)} alt={caption} />
              <figcaption>{caption}</figcaption>
            </figure>
          ))}
        </div>
      ) : (
        <p className="muted">
          No flow animations for this run.{" "}
          {Number(run.params.dimension) >= 2
            ? "Use “Generate animation” above to re-simulate and render them in place."
            : "Animations require dimension ≥ 2."}
        </p>
      )}
    </div>
  );
}
