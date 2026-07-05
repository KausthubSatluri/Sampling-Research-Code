### To be able to run the code w/ just the "run" button in the top corner ###
from asyncio import coroutines
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
#############################################################################

import torch
import Sampling.config as cfg

exp = cfg.gaussian_experiment(
    dimension=2,
    target_mean=5.0, target_cov=10.0,
    initial="lognormal", count=1000,
    steps=100, step_size=1, output_dir= "Experiments/gaussian",
    scale = "lin-lin"
)

#exp.run(device="cpu", animate=True)

d = 2
mix = cfg.mixture_experiment(
    dimension=d,
    means=[torch.full((d,), -4.0), torch.full((d,), 4.0), torch.full((d,), 0.0)],
    covs=[0.5, 0.5, 0.5],
    weights=torch.tensor([0.5, 0.1, 0.4]),
    initial="lognormal", initial_mean=0.0, initial_cov=4.0,
    count=1000, steps=100, step_size=0.1,
    output_dir="Experiments/mixture",
    scale = "lin-lin"
)
#mix.run(device="cpu", animate=True)

exp_blob = cfg.gaussian_experiment(
    dimension=2,
    target_mean=5.0, target_cov=10.0,
    initial="lognormal", count=1000,
    steps=100, step_size=0.5,
    sampler="blob", epsilon=1,          # epsilon must be > 0
    output_dir="Experiments/gaussian_blob",
    scale = "lin-lin"
)
#exp_blob.run(device="cpu", animate=True)

mix_blob = cfg.mixture_experiment(
    dimension=d,
    means=[torch.full((d,), -4.0), torch.full((d,), 4.0), torch.full((d,), 0.0)],
    covs=[1.0, 1.0, 1.0],
    weights=torch.tensor([0.5, 0.1, 0.4]),
    initial="lognormal", initial_mean=0.0, initial_cov=4.0,
    count=1000, steps=200, step_size=1.99,
    sampler="blob", epsilon=1.99,
    output_dir="Experiments/mixture_blob",
    scale = "lin-lin"
)
mix_blob.run(device="cpu", animate=True)
