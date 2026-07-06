# flow_viz.py rendering pipeline

`Experiment.run()` drives all visualization. The sampler trajectory is captured
**once during the run** (no separate viz simulation); the views just project it.

```mermaid
flowchart TD
    R["Experiment.run(animate, which, device)<br/><i>seeds once (SEED), loops epsilons</i>"] --> O["optimize(ep, ..., capture=animate and i==0)<br/><i>first epsilon: snapshot c0, c1 → exp.flow_record</i>"]
    O --> AN["Experiment.animate(which, device)"]
    AN --> B["render_all(exp, which, device, record=exp.flow_record)"]
    B --> C["_cfg(exp)<br/><i>steps, dim, eps → cfg</i>"]
    C --> SRC{"record present?"}
    SRC -->|yes, normal path| USE["use captured c0, c1"]
    SRC -->|no, standalone animate| RR["run_record(exp, cfg, device)<br/><i>fallback: re-simulate</i>"]
    USE --> E["build_landscape_2d — view A"]
    USE --> F["build_coord_morph — view C"]
    RR --> E
    RR --> F
    E --> E2["flow_landscape_2d.png / .gif"]
    F --> F2["coord_morph.png / .gif"]
```

## Stages
- `Experiment.run(animate, which, device)` — `Sampling/config.py:92`. Seeds once
  (`torch.manual_seed(SEED)`) so the metric curves and the animation share a
  deterministic initial cloud, loops over the epsilon list, and asks `optimize()`
  to capture on the first epsilon only.
- `Experiment.optimize(ep, device, report, capture)` — `Sampling/config.py:55`.
  Runs the sampler loop. When `capture` is set it snapshots two (T+1, N) arrays
  every step — `c0` (coord 0) and `c1` (coord 1) — into `exp.flow_record`.
- `Experiment.animate(which, device)` — `Sampling/config.py:134`. Passes
  `exp.flow_record` down.
- `render_all(exp, which, device, record)` — `Sampling/flow_viz.py:281`. Builds
  cfg, uses the captured `record` when present (the normal path), and dispatches by
  `which` (`a` / `c` / `all`, or the `ac` combo).
- `_cfg(exp)` — `Sampling/flow_viz.py:58`. Pulls every parameter from the
  Experiment (steps, count, dimension, eps, output_dir, target, mean).
- `run_record(exp, cfg, device)` — `Sampling/flow_viz.py:97`. **Fallback only**,
  used when `animate()` is called standalone with nothing captured yet: seeds,
  samples the initial cloud, steps the sampler, and returns the same two
  (T+1, N) arrays.

## View builders
| View | Function | Consumes | Outputs |
|------|----------|----------|---------|
| A | `build_landscape_2d` (`flow_viz.py:131`) | c0, c1 | flow_landscape_2d.png/.gif |
| C | `build_coord_morph` (`flow_viz.py:180`) | c0 | coord_morph.png/.gif |

## Shared helpers
- `_slice_potential` (`flow_viz.py:75`) — evaluates `target.potential()` on a
  slice through the mean; used by views A and C.
- `_save` (`flow_viz.py:123`) — writes the `.gif` for every view (each builder
  also `savefig`s its static `.png`).
