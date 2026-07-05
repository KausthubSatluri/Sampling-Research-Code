"""Test 1: does Sampling.config.Blob.step implement the paper's ODE (23)?

We compare one forward-Euler step of the repo's Blob sampler against the
literal loop-based reference of eq. (23) (m=1, W=0, equal masses 1/N),
in float64, for several dimensions/epsilons, with and without drift.

Expected if the code is correct: agreement to ~1e-12 (fp round-off only).
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import torch
from Sampling.config import Blob, GaussianTarget
from paper_reference import blob_velocity, euler_integrate

torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(0)


class ZeroTarget(GaussianTarget):
    """V = 0 (pure heat equation): zero drift."""
    def gradient(self, x, device="cpu"):
        return torch.zeros_like(x)


def one_case(N, d, eps_paper, dt, with_drift):
    X0 = rng.normal(size=(N, d))
    masses = np.full(N, 1.0 / N)

    if with_drift:
        gradV = lambda X: X            # V = |x|^2/2
        target = GaussianTarget(torch.zeros(d), torch.eye(d))
    else:
        gradV = None
        target = ZeroTarget(torch.zeros(d), torch.eye(d))

    # paper reference: X + dt * v   (explicit loops, normalized mollifier)
    v = blob_velocity(X0, masses, eps_paper, gradV)
    X_ref = X0 + dt * v

    # repo code: Blob.epsilon is the mollifier variance = 4 eps_paper^2
    blob = Blob(epsilon=4 * eps_paper**2)
    X_code = blob.step(torch.tensor(X0), target, dt).numpy()

    err = np.abs(X_code - X_ref).max()
    scale = np.abs(X_ref - X0).max()  # size of the actual update
    print(f"  N={N:4d} d={d} eps={eps_paper:<5g} drift={with_drift!s:5s} "
          f"max|code-ref|={err:.3e}  (update size {scale:.3e})")
    return err


def main():
    print("Single-step equivalence: Blob.step vs paper eq. (23), m=1")
    worst = 0.0
    for (N, d, eps, drift) in [(50, 1, 0.1, False), (50, 1, 0.1, True),
                               (80, 2, 0.3, False), (80, 2, 0.3, True),
                               (40, 3, 0.5, True), (120, 2, 0.05, False)]:
        worst = max(worst, one_case(N, d, eps, dt=1e-3, with_drift=drift))
    print(f"worst-case single-step discrepancy: {worst:.3e}")
    assert worst < 1e-10, "Blob.step does NOT match the paper's ODE"
    print("PASS: Blob.step matches paper eq. (23) to fp precision.\n")

    # multi-step check: 100 Euler steps, pure diffusion
    N, d, eps, dt = 60, 2, 0.2, 1e-3
    X0 = rng.normal(size=(N, d))
    masses = np.full(N, 1.0 / N)
    X_ref = euler_integrate(X0.copy(), masses, eps, dt, 100 * dt)
    Xc = torch.tensor(X0)
    blob = Blob(epsilon=4 * eps**2)
    tgt = ZeroTarget(torch.zeros(d), torch.eye(d))
    for _ in range(100):
        Xc = blob.step(Xc, tgt, dt)
    err = np.abs(Xc.numpy() - X_ref).max()
    print(f"100-step trajectory discrepancy: {err:.3e}")
    assert err < 1e-9
    print("PASS: trajectories agree over 100 steps.")


if __name__ == "__main__":
    main()
