import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type SweepListItem } from "../api";

export default function Sweeps() {
  const nav = useNavigate();
  const [sweeps, setSweeps] = useState<SweepListItem[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [confirm, setConfirm] = useState<SweepListItem | null>(null);
  const [busy, setBusy] = useState(false);

  const refresh = () => api.sweeps().then(setSweeps).catch((e) => setError(e.message));

  useEffect(() => {
    let alive = true;
    const load = () => api.sweeps().then((s) => alive && setSweeps(s))
      .catch((e) => alive && setError(e.message));
    load();
    const t = setInterval(load, 5000);
    return () => { alive = false; clearInterval(t); };
  }, []);

  const doDelete = async (withRuns: boolean) => {
    if (!confirm) return;
    setBusy(true);
    try {
      await api.deleteSweep(confirm.slug, withRuns);
      setConfirm(null);
      await refresh();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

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
          <div key={s.slug} className="card" style={{ cursor: "pointer" }}
            onClick={() => nav(`/sweeps/${s.slug}`)}>
            <div className="bar" style={{ margin: 0, justifyContent: "space-between" }}>
              <b className="mono">{s.name}</b>
              <div className="bar" style={{ margin: 0, gap: 10 }}>
                <span className="muted">{s.created}</span>
                <button className="danger" title="Delete sweep"
                  onClick={(e) => { e.stopPropagation(); setConfirm(s); }}>🗑</button>
              </div>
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
        );
      })}

      {confirm && (
        <div className="modal-backdrop" onClick={() => !busy && setConfirm(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <p>Delete sweep <b className="mono">{confirm.name}</b>?</p>
            <p className="muted">Member runs can be kept (they stay in Experiments) or removed with it.</p>
            <div className="bar">
              <button disabled={busy} onClick={() => doDelete(false)}>Delete, keep runs</button>
              <button className="danger" disabled={busy} onClick={() => doDelete(true)}>Delete sweep + runs</button>
              <button disabled={busy} onClick={() => setConfirm(null)}>Cancel</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
