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

export interface Meta {
  devices: string[];
  samplers: string[];
  integrators: string[];
  initials: string[];
  scales: string[];
  max_integration_nodes: number;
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
    req<{ deleted: string[] }>("/api/runs", {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ names }),
    }),
  submitJob: (config: RunConfig) =>
    req<{ id: string }>("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
    }),
  jobs: () => req<JobsSnapshot>("/api/jobs"),
  cancelJob: (id: string) => req<{ cancelled: string }>(`/api/jobs/${id}/cancel`, { method: "POST" }),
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
