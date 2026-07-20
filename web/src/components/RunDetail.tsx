import type { CSSProperties } from "react";
import { useNavigate } from "react-router-dom";
import { artifactUrl, type RunSummary } from "../api";

const GIFS: [string, string][] = [
  ["flow_landscape_2d.gif", "2D landscape flow"],
  ["coord_morph.gif", "Coordinate-0 density morph"],
];

export default function RunDetail({ run }: { run: RunSummary }) {
  const nav = useNavigate();
  const tiles: [string, string, string][] = [
    ["Final MMD²", run.final_mmd == null ? "—" : run.final_mmd.toExponential(3), "var(--green)"],
    ["Steps run", String(run.steps_run || run.params.steps), "var(--violet)"],
    ["Mean step time", run.mean_step_ms == null ? "—" : `${run.mean_step_ms.toFixed(1)} ms`, "var(--blue)"],
    ["Particles", run.params.count.toLocaleString(), "var(--orange)"],
  ];
  const gifs = GIFS.filter(([f]) => run.artifacts.includes(f));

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
      </div>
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
        <p className="muted">No flow animations for this run (launch with the animation checkbox to render them).</p>
      )}
    </div>
  );
}
