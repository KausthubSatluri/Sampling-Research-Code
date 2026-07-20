import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, type SweepListItem } from "../api";

export default function Sweeps() {
  const nav = useNavigate();
  const [sweeps, setSweeps] = useState<SweepListItem[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const load = () => api.sweeps().then((s) => alive && setSweeps(s))
      .catch((e) => alive && setError(e.message));
    load();
    const t = setInterval(load, 5000);
    return () => { alive = false; clearInterval(t); };
  }, []);

  return (
    <div>
      <h1>Sweeps</h1>
      {error && <div className="note error">{error}</div>}
      <div className="bar">
        <button className="primary" onClick={() => nav("/sweeps/new")}>+ New sweep</button>
      </div>
      {sweeps.length === 0 && (
        <p className="muted">No sweeps yet — a sweep runs a grid of parameter values across
          two or more sampler variants and compares them head to head.</p>
      )}
      {sweeps.map((s) => {
        const done = s.counts["done"] ?? 0;
        return (
          <Link key={s.slug} to={`/sweeps/${s.slug}`} style={{ textDecoration: "none", color: "inherit" }}>
            <div className="card">
              <div className="bar" style={{ margin: 0, justifyContent: "space-between" }}>
                <b className="mono">{s.name}</b>
                <span className="muted">{s.created}</span>
              </div>
              <div className="progress-track" style={{ margin: "10px 0 6px" }}>
                <div className="progress-fill" style={{ width: `${(100 * done) / s.total}%` }} />
              </div>
              <span className="muted mono">
                {done}/{s.total} done
                {Object.entries(s.counts).filter(([k]) => k !== "done")
                  .map(([k, v]) => ` · ${v} ${k}`).join("")}
              </span>
            </div>
          </Link>
        );
      })}
    </div>
  );
}
