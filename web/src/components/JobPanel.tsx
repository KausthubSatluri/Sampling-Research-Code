import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import Plot, { darkLayout } from "./Chart";
import { api, jobEvents, type JobInfo } from "../api";

interface Props {
  jobId: string | null;              // job to watch (newly submitted or reattached)
  onRunAgain: (job: JobInfo) => void;
}

export default function JobPanel({ jobId, onRunAgain }: Props) {
  const [job, setJob] = useState<JobInfo | null>(null);
  const unsub = useRef<(() => void) | null>(null);
  const nav = useNavigate();

  useEffect(() => {
    unsub.current?.();
    setJob(null);
    if (jobId) unsub.current = jobEvents(jobId, setJob);
    return () => unsub.current?.();
  }, [jobId]);

  if (!job) return null;

  const pct = job.total > 0 ? (100 * job.step) / job.total : 0;
  const finished = ["done", "failed", "cancelled"].includes(job.status);

  return (
    <div className="card">
      <div className="bar" style={{ justifyContent: "space-between" }}>
        <b style={{ display: "inline-flex", alignItems: "center", gap: 10 }}>
          <span className="mono">{job.name}</span>
          <span className={`status status-${job.status}`}>{job.status}</span>
        </b>
        {!finished && (
          <button className="danger" onClick={() => api.cancelJob(job.id).catch(() => {})}>
            ✕ Cancel
          </button>
        )}
      </div>

      {job.status === "queued" && <p className="muted">Waiting for the current run to finish…</p>}

      {(job.status === "running" || finished) && job.total > 0 && (
        <>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${pct}%` }} />
          </div>
          <p className="muted mono" style={{ margin: "6px 0" }}>
            step {job.step}/{job.total}
            {job.mmd != null && <> · MMD² {job.mmd.toExponential(3)}</>}
          </p>
        </>
      )}

      {job.stage && <div className="note">🎞️ {job.stage}…</div>}
      {job.error && <div className="note error">{job.error}</div>}

      {job.curve_steps.length > 1 && (
        <Plot
          data={[{ x: job.curve_steps, y: job.curve_mmd, mode: "lines",
                   line: { color: "#ef8348", width: 2 } }]}
          layout={darkLayout({ height: 240,
            xaxis: { title: { text: "step" } }, yaxis: { title: { text: "MMD²" } } })}
          config={{ displaylogo: false }}
          style={{ width: "100%" }}
          useResizeHandler
        />
      )}

      {job.status === "done" && (
        <div className="bar">
          <button className="primary"
            onClick={() => nav("/experiments", { state: { detail: job.name, compare: [job.name] } })}>
            View run →
          </button>
          <button onClick={() => onRunAgain(job)}>⧉ Run another variation</button>
        </div>
      )}
    </div>
  );
}
