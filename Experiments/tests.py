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
    target_mean=0.0, target_cov=10.0,
    initial="lognormal", initial_mean=0.0, initial_cov=1.0,
    count=10000, steps=100,
    scale="lin-lin",
)

exp_ula = cfg.gaussian_experiment(
    **gaussian_common,
    step_size=1,
    sampler="ula",
    output_dir="Experiments/gaussian",
)
#exp_ula.run(device="cpu", animate=True)

exp_blob = cfg.gaussian_experiment(
    **gaussian_common,
    step_size=1.25,
    sampler="blob", epsilon=1,
    output_dir="Experiments/gaussian_blob",
)
#exp_blob.run(device="cpu", animate=True)

# h tuned on this branch: converges (sustained MMD^2 <= 2x iid-sample floor) in
# ~19 steps; stable up to h ~ 2 on this target (see Sampling/OPTIMIZATION_PLAN.md).
exp_moll = cfg.gaussian_experiment(
    **gaussian_common,
    step_size=1.25,
    sampler="mollmetric", epsilon=1,
    output_dir="Experiments/gaussian_mollmetric",
)
#exp_moll.run(device="cpu", animate=True)

### MollMetric integrator variants: same flow, different quadrature for the outer ###
### convolution E_z[u(X + sigma z)]. n_samples is total draws for MC/Sobol and     ###
### nodes per dimension for GH (so gh with n_samples=5 uses 5**d = 25 nodes here). ###

exp_moll_gh = cfg.gaussian_experiment(
    **gaussian_common,
    step_size=1.25,
    sampler="mollmetric", epsilon=1,
    integrator="gh", n_samples=5,
    output_dir="Experiments/gaussian_mollmetric_gh",
)
#exp_moll_gh.run(device="cpu", animate=True)

exp_moll_sobol = cfg.gaussian_experiment(
    **gaussian_common,
    step_size=1.25,
    sampler="mollmetric", epsilon=1,
    integrator="sobol", n_samples=64,
    output_dir="Experiments/gaussian_mollmetric_sobol",
)
#exp_moll_sobol.run(device="cpu", animate=True)

### Gaussian mixture target: same target and log-normal initial across all three samplers ###

mixture_common: dict[str, Any] = dict(
    dimension=d,
    means=[torch.full((d,), -4.0), torch.full((d,), 4.0), torch.full((d,), 0.0)],
    covs=[1.0, 1.0, 1.0],
    weights=torch.tensor([0.5, 0.1, 0.4]),
    initial="lognormal", initial_mean=0.0, initial_cov=4.0,
    count=10000,
    scale="lin-lin",
    steps=500
)

mix_ula = cfg.mixture_experiment(
    **mixture_common,
    step_size=1.25,
    sampler="ula",
    output_dir="Experiments/mixture",
)
#mix_ula.run(device="cpu", animate=True)

mix_blob = cfg.mixture_experiment(
    **mixture_common,
    step_size=0.5,
    sampler="blob", epsilon=0.25,
    output_dir="Experiments/mixture_blob",
)
mix_blob.run(device="cpu", animate=True)

mix_moll = cfg.mixture_experiment(
    **mixture_common,
    step_size=1.25,
    sampler="mollmetric", epsilon=1,
    output_dir="Experiments/mixture_mollmetric",
    n_samples=1000
)
#mix_moll.run(device="cpu", animate=True)

mix_moll_gh = cfg.mixture_experiment(
    **mixture_common,
    step_size=0.5,
    sampler="mollmetric", epsilon=0.25,
    integrator="gh", n_samples=5,
    output_dir="Experiments/mixture_mollmetric_gh",
)
mix_moll_gh.run(device="cpu", animate=True)

mix_moll_sobol = cfg.mixture_experiment(
    **mixture_common,
    step_size=1.25,
    sampler="mollmetric", epsilon=1,
    integrator="sobol", n_samples=64,
    output_dir="Experiments/mixture_mollmetric_sobol",
)
#mix_moll_sobol.run(device="cpu", animate=True)

# Opt-in cleanup: remove plots left behind by experiments no longer defined above.
cfg.prune_orphan_plots()
