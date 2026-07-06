### To be able to run the code w/ just the "run" button in the top corner ###
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
#############################################################################

from typing import Any

import torch
import Sampling.config as cfg

d = 2

### Gaussian target: same target and log-normal initial across all three samplers ###

gaussian_common: dict[str, Any] = dict(
    dimension=d,
    target_mean=5.0, target_cov=10.0,
    initial="lognormal", initial_mean=0.0, initial_cov=1.0,
    count=1000, steps=100,
    scale="lin-lin",
)

exp_ula = cfg.gaussian_experiment(
    **gaussian_common,
    step_size=1,
    sampler="ula",
    output_dir="Experiments/gaussian",
)
exp_ula.run(device="cpu", animate=True)

exp_blob = cfg.gaussian_experiment(
    **gaussian_common,
    step_size=0.5,
    sampler="blob", epsilon=1,
    output_dir="Experiments/gaussian_blob",
)
exp_blob.run(device="cpu", animate=True)

# h tuned on this branch: converges (sustained MMD^2 <= 2x iid-sample floor) in
# ~19 steps; stable up to h ~ 2 on this target (see Sampling/OPTIMIZATION_PLAN.md).
exp_moll = cfg.gaussian_experiment(
    **gaussian_common,
    step_size=1.25,
    sampler="mollmetric", epsilon=1,
    output_dir="Experiments/gaussian_mollmetric",
)
exp_moll.run(device="cpu", animate=True)

### Gaussian mixture target: same target and log-normal initial across all three samplers ###

mixture_common: dict[str, Any] = dict(
    dimension=d,
    means=[torch.full((d,), -4.0), torch.full((d,), 4.0), torch.full((d,), 0.0)],
    covs=[1.0, 1.0, 1.0],
    weights=torch.tensor([0.5, 0.1, 0.4]),
    initial="lognormal", initial_mean=0.0, initial_cov=4.0,
    count=1000,
    scale="lin-lin",
)

mix_ula = cfg.mixture_experiment(
    **mixture_common,
    steps=200,
    step_size=0.5,
    sampler="ula",
    output_dir="Experiments/mixture",
)
mix_ula.run(device="cpu", animate=True)

mix_blob = cfg.mixture_experiment(
    **mixture_common,
    steps=200,
    step_size=0.5,
    sampler="blob", epsilon=0.25,
    output_dir="Experiments/mixture_blob",
)
mix_blob.run(device="cpu", animate=True)

# Tuned on the optimize-mollmetric-sampler branch: h=1.25 is near-optimal at
# equilibrium (h=1.5 degrades there), but a warmup of h=2.0 for the first 100 steps
# speeds up inter-mode mass transport (~30% fewer steps to converge; h=2.5 diverges,
# so 2.0 is the ceiling). Median convergence ~156 steps over 8 seeds, worst ~252.
mix_moll = cfg.mixture_experiment(
    **mixture_common,
    steps=260,
    step_size=1.25,
    warmup_size=2.0, warmup_steps=100,
    sampler="mollmetric", epsilon=0.25,
    output_dir="Experiments/mixture_mollmetric",
    n_samples=1
)
mix_moll.run(device="cpu", animate=True)

# Opt-in cleanup: remove plots left behind by experiments no longer defined above.
cfg.prune_orphan_plots()
