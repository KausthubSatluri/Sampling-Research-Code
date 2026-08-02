export interface MixtureComponent { mean: number; cov: number; weight: number }

export interface RunConfig {
  name: string;
  target_kind: "gaussian" | "mixture";
  target_mean: number;
  target_cov: number;
  components: MixtureComponent[];
  dimension: number;
  count: number;
  steps: number;
  step_size: number;
  initial: "lognormal" | "gaussian";
  initial_mean: number;
  initial_cov: number;
  sampler: "mollmetric" | "blob" | "ula";
  epsilon: number;
  outer_convolution: boolean;
  integrator: "auto" | "mc" | "gh" | "sobol";
  n_samples: number;
  integrator_seed: number | null;
  scale: string;
  warmup_size: number;
  warmup_steps: number;
  report: number;
  device: string;
  animate: boolean;
}

export interface RunSummary {
  name: string;
  params: any;
  created: string;
  animated: boolean;
  final_mmd: number | null;
  steps_run: number;
  mean_step_ms: number | null;
  artifacts: string[];
}

export interface SweepParam {
  key: string;
  label: string;
  kind: "int" | "float";
}

export interface Meta {
  devices: string[];
  samplers: string[];
  integrators: string[];
  initials: string[];
  scales: string[];
  max_integration_nodes: number;
  sweepable_params: string[];
  sweep_params: SweepParam[];
  auto_resolves_to: string;
  defaults: RunConfig;
}

export interface JobInfo {
  id: string;
  name: string;
  status: "queued" | "running" | "done" | "failed" | "cancelled";
  config: RunConfig;
  step: number;
  total: number;
  mmd: number | null;
  stage: string | null;
  error: string | null;
  created: string;
  curve_steps: number[];
  curve_mmd: number[];
}

export interface SweepAxis { param: string; values: number[] }
export interface SweepVariant { label: string; overrides: Partial<RunConfig> }
export type SweepMode = "cartesian" | "tuples";
export interface SweepTupleSpec {
  params: [string, string];
  values: [number, number][];
}

export interface SweepConfig {
  name: string;
  base: RunConfig;
  mode?: SweepMode;
  axes: SweepAxis[];
  tuples?: SweepTupleSpec | null;
  variants: SweepVariant[];
  /** Hold total flow time constant: each member gets steps = flow_time / step_size. */
  flow_time?: number | null;
}

export interface SweepMember {
  run: string;
  variant: string;
  coords: Record<string, number>;
  job_id: string | null;
  status: string;
  error: string | null;
}

export interface SweepInfo {
  slug: string;
  name: string;
  created: string;
  mode?: SweepMode;
  axes: SweepAxis[];
  tuples?: SweepTupleSpec | null;
  variants: SweepVariant[];
  base: RunConfig;
  members: SweepMember[];
  flow_time?: number | null;
}

export interface SweepListItem {
  slug: string;
  name: string;
  created: string;
  total: number;
  counts: Record<string, number>;
}

export interface MemberResult {
  run: string;
  variant: string;
  coords: Record<string, number>;
  final_mmd: number | null;
  mean_step_ms: number | null;
  steps_to_threshold: number | null;
  flow_time_to_threshold: number | null;
  wall_clock_to_threshold: number | null;
}

export interface SweepResults {
  slug: string;
  threshold: number | null;
  results: MemberResult[];
}

export interface JobsSnapshot {
  current: JobInfo | null;
  queued: JobInfo[];
  recent: JobInfo[];
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail ?? detail; } catch { /* keep statusText */ }
    throw new Error(detail);
  }
  return r.json();
}

export const api = {
  meta: (n_samples = 3, dimension = 2) =>
    req<Meta>(`/api/meta?n_samples=${n_samples}&dimension=${dimension}`),
  runs: () => req<{ runs: RunSummary[]; legacy: string[] }>("/api/runs"),
  curves: (name: string) =>
    req<{ params: any; runs: { step_size: number; recorded_steps: number[]; metric_history: number[] }[] }>(
      `/api/runs/${encodeURIComponent(name)}/curves`),
  prefill: (name: string) =>
    req<{ config: RunConfig; notes: string[] }>(`/api/runs/${encodeURIComponent(name)}/prefill`),
  deleteRuns: (names: string[]) =>
    req<{ deleted: string[]; deleted_sweeps: string[] }>("/api/runs", {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ names }),
    }),
  renameRun: (oldName: string, name: string) =>
    req<{ old_name: string; name: string }>(`/api/runs/${encodeURIComponent(oldName)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  submitJob: (config: RunConfig) =>
    req<{ id: string }>("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
    }),
  jobs: () => req<JobsSnapshot>("/api/jobs"),
  cancelJob: (id: string) => req<{ cancelled: string }>(`/api/jobs/${id}/cancel`, { method: "POST" }),
  sweeps: () => req<SweepListItem[]>("/api/sweeps"),
  sweep: (slug: string) => req<SweepInfo>(`/api/sweeps/${encodeURIComponent(slug)}`),
  createSweep: (config: SweepConfig) =>
    req<{ slug: string; members: number }>("/api/sweeps", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
    }),
  // thresholdAbs wins over thresholdMult server-side; use it when the variants differ
  // enough in accuracy that "mult x best final" is out of reach for the weaker one.
  sweepResults: (slug: string, thresholdMult: number, thresholdAbs?: number | null) =>
    req<SweepResults>(`/api/sweeps/${encodeURIComponent(slug)}/results?`
      + (thresholdAbs != null ? `threshold_abs=${thresholdAbs}`
        : `threshold_mult=${thresholdMult}`)),
  cancelSweep: (slug: string) =>
    req<{ cancelled_members: number }>(`/api/sweeps/${encodeURIComponent(slug)}/cancel`, { method: "POST" }),
  deleteSweep: (slug: string, withRuns: boolean) =>
    req<{ deleted_sweep: string; deleted_runs: string[]; cancelled_members: number }>(
      `/api/sweeps/${encodeURIComponent(slug)}?with_runs=${withRuns}`, { method: "DELETE" }),
  animateRun: (name: string) =>
    req<{ id: string }>(`/api/runs/${encodeURIComponent(name)}/animate`, { method: "POST" }),
};

export function artifactUrl(name: string, file: string): string {
  return `/api/artifacts/${encodeURIComponent(name)}/${file}`;
}

/** Subscribe to a job's SSE stream; returns an unsubscribe function. */
export function jobEvents(id: string, onUpdate: (j: JobInfo) => void): () => void {
  const es = new EventSource(`/api/jobs/${id}/events`);
  es.onmessage = (ev) => {
    const job: JobInfo = JSON.parse(ev.data);
    onUpdate(job);
    if (job.status === "done" || job.status === "failed" || job.status === "cancelled") {
      es.close();
    }
  };
  es.onerror = () => es.close();
  return () => es.close();
}

/** Flow time per recorded step, honoring step-size warmup (mirrors Sampling.experiment). */
export function flowTimeAxis(steps: number[], stepSize: number,
                             warmupSize: number | null, warmupSteps: number): number[] {
  if (warmupSize && warmupSteps > 0) {
    return steps.map((s) =>
      warmupSize * Math.min(s, warmupSteps) + stepSize * Math.max(s - warmupSteps, 0));
  }
  return steps.map((s) => s * stepSize);
}
