import Plot, { COLORWAY, darkLayout } from "./Chart";
import type { MemberResult, SweepInfo } from "../api";

export type MetricKey = "final_mmd" | "steps_to_threshold" | "flow_time_to_threshold"
  | "wall_clock_to_threshold" | "mean_step_ms";

export const METRICS: { key: MetricKey; label: string; threshold: boolean }[] = [
  { key: "final_mmd", label: "final MMD²", threshold: false },
  { key: "steps_to_threshold", label: "steps to threshold", threshold: true },
  { key: "flow_time_to_threshold", label: "flow time to threshold", threshold: true },
  { key: "wall_clock_to_threshold", label: "wall-clock to threshold (s)", threshold: true },
  { key: "mean_step_ms", label: "mean step time (ms)", threshold: false },
];

const byVariant = (results: MemberResult[]) => {
  const m = new Map<string, MemberResult[]>();
  for (const r of results) {
    if (!m.has(r.variant)) m.set(r.variant, []);
    m.get(r.variant)!.push(r);
  }
  return m;
};

interface LineProps {
  sweep: SweepInfo;
  results: MemberResult[];
  metric: MetricKey;
  logX: boolean;
  logY: boolean;
  onPick: (coords: Record<string, number>) => void;
}

/** 1 swept axis: metric vs param, one line per variant. */
export function SweepLineChart({ sweep, results, metric, logX, logY, onPick }: LineProps) {
  const param = sweep.axes[0].param;
  const groups = byVariant(results);
  const traces: any[] = [];
  let ci = 0;
  for (const [variant, rs] of groups) {
    const pts = rs.filter((r) => r[metric] != null)
      .sort((a, b) => a.coords[param] - b.coords[param]);
    traces.push({
      x: pts.map((r) => r.coords[param]),
      y: pts.map((r) => r[metric]),
      customdata: pts.map((r) => r.coords),
      mode: "lines+markers", name: variant,
      marker: { size: 8 }, line: { width: 2, color: COLORWAY[ci % COLORWAY.length] },
      hovertemplate: `${param}=%{x:g}<br>%{y:.4g}<extra>${variant}</extra>`,
    });
    ci += 1;
  }
  return (
    <Plot
      data={traces}
      layout={darkLayout({
        height: 420,
        xaxis: { title: { text: param }, type: logX ? "log" : "linear" },
        yaxis: { title: { text: METRICS.find((m) => m.key === metric)!.label },
                 type: logY ? "log" : "linear" },
        legend: { orientation: "h", y: 1.08 },
      })}
      config={{ displaylogo: false }}
      style={{ width: "100%" }}
      useResizeHandler
      onClick={(ev: any) => {
        const cd = ev?.points?.[0]?.customdata;
        if (cd) onPick(cd);
      }}
    />
  );
}

interface HeatProps {
  sweep: SweepInfo;
  results: MemberResult[];
  metric: MetricKey;
  onPick: (coords: Record<string, number>) => void;
}

/** 2 swept axes: heatmap per variant + log10 ratio difference for the first two. */
export function SweepHeatmaps({ sweep, results, metric, onPick }: HeatProps) {
  const [pX, pY] = [sweep.axes[0].param, sweep.axes[1].param];
  const xs = [...sweep.axes[0].values].sort((a, b) => a - b);
  const ys = [...sweep.axes[1].values].sort((a, b) => a - b);
  const groups = byVariant(results);

  const grid = (rs: MemberResult[]): (number | null)[][] =>
    ys.map((y) => xs.map((x) => {
      const r = rs.find((r) => r.coords[pX] === x && r.coords[pY] === y);
      return r ? (r[metric] as number | null) : null;
    }));

  const variantGrids = [...groups.entries()].map(([variant, rs]) => ({ variant, z: grid(rs) }));
  const flat = variantGrids.flatMap((g) => g.z.flat()).filter((v): v is number => v != null);
  const [zmin, zmax] = flat.length ? [Math.min(...flat), Math.max(...flat)] : [0, 1];

  const heat = (z: (number | null)[][], title: string, colorscale: any, extra: any = {}) => (
    <div key={title} style={{ flex: "1 1 340px", minWidth: 320 }}>
      <p className="muted" style={{ margin: "0 0 4px", textAlign: "center" }}>{title}</p>
      <Plot
        data={[{
          type: "heatmap", x: xs, y: ys, z, colorscale, hoverongaps: false,
          hovertemplate: `${pX}=%{x:g}<br>${pY}=%{y:g}<br>%{z:.4g}<extra>${title}</extra>`,
          colorbar: { thickness: 12, tickfont: { size: 10 } }, ...extra,
        }]}
        layout={darkLayout({
          height: 320,
          xaxis: { title: { text: pX }, type: "category" },
          yaxis: { title: { text: pY }, type: "category" },
          margin: { l: 60, r: 10, t: 5, b: 45 },
        })}
        config={{ displaylogo: false }}
        style={{ width: "100%" }}
        useResizeHandler
        onClick={(ev: any) => {
          const pt = ev?.points?.[0];
          if (!pt || pt.z == null) return;
          onPick({ [pX]: Number(pt.x), [pY]: Number(pt.y) });
        }}
      />
    </div>
  );

  // who-wins-where: log10(A/B) — negative (blue) = A better for lower-is-better metrics
  let diff = null;
  if (variantGrids.length >= 2) {
    const [a, b] = variantGrids;
    const z = ys.map((_, i) => xs.map((_, j) => {
      const va = a.z[i][j], vb = b.z[i][j];
      return va != null && vb != null && va > 0 && vb > 0 ? Math.log10(va / vb) : null;
    }));
    const amp = Math.max(...z.flat().filter((v): v is number => v != null).map(Math.abs), 0.1);
    diff = heat(z, `log₁₀(${a.variant} / ${b.variant}) — blue favors ${a.variant}`,
                "RdBu", { zmin: -amp, zmax: amp, zmid: 0 });
  }

  return (
    <div className="imgrow">
      {variantGrids.map((g) => heat(g.z, g.variant, "Viridis", { zmin, zmax }))}
      {diff}
    </div>
  );
}
