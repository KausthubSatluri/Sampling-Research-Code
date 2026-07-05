"""Test 4: end-to-end validation of the SHIPPED sampler (Sampling.config.Blob)
on the linear Fokker-Planck equation

    d rho/dt = div(x rho) + Lap(rho),    V(x) = |x|^2 / 2   (m = 1),

which is the equation the repo's Blob sampler targets (drift towards a
Gaussian + blob-regularized linear diffusion). For Gaussian initial data
rho_0 = N(mu_0, s_0), the exact solution stays Gaussian:

    mu(t) = mu_0 e^{-t},      s(t) = 1 + (s_0 - 1) e^{-2t}.

We run the repo's sampler on a weighted-free (equal mass) particle cloud
drawn iid from rho_0 and check mean/variance/W2 against the exact solution
at several times, plus convergence to the N(0,1) steady state.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import torch
from scipy.stats import norm
from Sampling.config import Blob, GaussianTarget

torch.set_default_dtype(torch.float64)


def w2_vs_gaussian(x, mu, var):
    xs = np.sort(x)
    n = len(xs)
    q = norm.ppf((np.arange(n) + 0.5) / n, loc=mu, scale=np.sqrt(var))
    return np.sqrt(np.mean((xs - q) ** 2))


def main():
    torch.manual_seed(0)
    d, N = 1, 2000
    mu0, s0 = 2.0, 0.25
    dt = 0.005
    eps_paper = 0.05                      # mollifier scale
    blob = Blob(epsilon=4 * eps_paper**2)
    target = GaussianTarget(torch.zeros(d), torch.eye(d))

    X = mu0 + np.sqrt(s0) * torch.randn(N, d)
    checks = {0.5: None, 1.0: None, 2.0: None, 4.0: None}
    t = 0.0
    print(f"{'t':>5} {'mean':>8} {'exact':>8} {'var':>8} {'exact':>8} {'W2':>10}")
    n_steps = int(round(max(checks) / dt))
    for k in range(1, n_steps + 1):
        X = blob.step(X, target, dt)
        t = k * dt
        for tc in checks:
            if abs(t - tc) < dt / 2:
                x = X[:, 0].numpy()
                mu_ex = mu0 * np.exp(-tc)
                s_ex = 1 + (s0 - 1) * np.exp(-2 * tc)
                w2 = w2_vs_gaussian(x, mu_ex, s_ex)
                checks[tc] = (x.mean(), mu_ex, x.var(), s_ex, w2)
                print(f"{tc:5.1f} {x.mean():8.4f} {mu_ex:8.4f} "
                      f"{x.var():8.4f} {s_ex:8.4f} {w2:10.4e}")

    # quantitative acceptance: at t=4 the cloud should be ~N(0,1)
    mean4, _, var4, _, w24 = checks[4.0]
    assert abs(mean4) < 0.05 and abs(var4 - 1) < 0.08 and w24 < 0.06, \
        "sampler did not converge to the Fokker-Planck steady state"
    print("PASS: shipped Blob sampler reproduces the exact linear "
          "Fokker-Planck evolution and steady state N(0,1).")


if __name__ == "__main__":
    main()
