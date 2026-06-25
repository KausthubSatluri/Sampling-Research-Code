### To be able to run the code w/ just the "run" button in the top corner ###
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
#############################################################################

import Sampling.config as cfg

exp = cfg.gaussian_experiment(
    dimension=50,
    target_mean=5.0, target_cov=10.0,
    initial="lognormal", count=1000,
    steps=100, epsilon=1,
)

exp.run(device="mps", animate=True)
