import { useEffect, useState } from "react";
import Plot, { COLORWAY, darkLayout } from "./Chart";
import { api, flowTimeAxis } from "../api";

type Curves = Awaited<ReturnType<typeof api.curves>>;

export default function CompareChart({ names }: { names: string[] }) {
  const [curves, setCurves] = useState<Record<string, Curves>>({});
  const [yLog, setYLog] = useState(false);
  const [xLog, setXLog] = useState(false);

  useEffect(() => {
    let alive = true;
    // curves are fetched lazily, only for picked runs
    names.forEach((n) => {
      if (curves[n]) return;
      api.curves(n).then((c) => alive && setCurves((prev) => ({ ...prev, [n]: c })))
        .catch(() => {});
    });
    return () => { alive = false; };
  }, [names]);  // eslint-disable-line react-hooks/exhaustive-deps

  if (names.length === 0) {
    return <p className="muted">Select rows in the table and press ⇄ Compare, or nothing is plotted.</p>;
  }

  const traces: any[] = [];
  let ci = 0;
  for (const n of names) {
    const c = curves[n];
    if (!c) continue;
    for (const run of c.runs) {
      const t = flowTimeAxis(run.recorded_steps, run.step_size,
                             c.params.warmup_size ?? null, c.params.warmup_steps ?? 0);
      const label = c.runs.length === 1 ? n : `${n} (h=${run.step_size})`;
      traces.push({
        x: t, y: run.metric_history, mode: "lines", name: label,
        line: { width: 2, color: COLORWAY[ci % COLORWAY.length] },
        hovertemplate: "t=%{x:.3g}<br>MMD²=%{y:.3e}<extra>" + label + "</extra>",
      });
      ci += 1;
    }
  }

  const Toggle = ({ on, set, label }: { on: boolean; set: (v: boolean) => void; label: string }) => (
    <span style={{ marginRight: 16 }}>
      <span className="muted" style={{ marginRight: 6 }}>{label}</span>
      <span className="toggle-group">
        <button className={on ? "" : "on"} onClick={() => set(false)}>lin</button>
        <button className={on ? "on" : ""} onClick={() => set(true)}>log</button>
      </span>
    </span>
  );

  return (
    <div>
      <div className="bar">
        <Toggle on={yLog} set={setYLog} label="MMD² axis" />
        <Toggle on={xLog} set={setXLog} label="time axis" />
      </div>
      {names.length > 12 && (
        <div className="note warn">Overlaying {names.length} runs — expect slower renders.</div>
      )}
      <Plot
        data={traces}
        layout={darkLayout({
          height: 440,
          xaxis: { title: { text: "flow time (step × step size)" }, type: xLog ? "log" : "linear" },
          yaxis: { title: { text: "MMD² to target" }, type: yLog ? "log" : "linear" },
          legend: { orientation: "h", y: 1.05 },
          hovermode: "x unified",
        })}
        config={{ displaylogo: false }}
        style={{ width: "100%" }}
        useResizeHandler
      />
    </div>
  );
}
