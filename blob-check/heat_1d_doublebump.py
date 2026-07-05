"""Test 3: Figure 2 (m=1 row) of arXiv:1709.09195 -- double bump initial data.

rho_0 = 0.3 psi_1(0.0225, x+1) + 0.7 psi_1(0.0225, x-1), h = 0.01, m = 1.
Qualitative checks: the gap between the bumps fills quickly (infinite speed
of propagation) and the numerical solution tracks the exact solution, which
for the heat equation is available in closed form (sum of spreading Gaussians).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper_reference import blob_velocity_vec, blob_density
from heat_1d import integrate, psi1


def rho0(x):
    return 0.3 * psi1(0.0225, x + 1) + 0.7 * psi1(0.0225, x - 1)


def exact(t, x):
    return (0.3 * psi1(0.0225 + t, x + 1) + 0.7 * psi1(0.0225 + t, x - 1))


def main():
    h = 0.01
    eps = h**0.99
    x = np.arange(-2.5, 2.5 + h / 2, h)
    m = rho0(x) * h
    X = x[:, None]

    times = [0.0, 0.05, 0.15, 0.3]
    grid = np.linspace(-2.5, 2.5, 1200)
    fig, axes = plt.subplots(1, len(times), figsize=(14, 3.2), sharey=True)
    t_prev, max_l1 = 0.0, 0.0
    traj = [X[:, 0].copy()]
    for ax, t in zip(axes, times):
        if t > t_prev:
            X = integrate(X, m, eps, t - t_prev)
            t_prev = t
            traj.append(X[:, 0].copy())
        num = blob_density(grid[:, None], X, m, eps)
        ex = exact(t, grid)
        max_l1 = max(max_l1, np.abs(num - ex).sum() * (grid[1] - grid[0]))
        ax.plot(grid, num, lw=2.0, label="blob")
        ax.plot(grid, ex, "k", lw=0.8, label="exact")
        ax.set_title(f"t = {t:g}"); ax.set_xlabel("x")
    axes[0].set_ylabel("density"); axes[0].legend()
    fig.suptitle("Heat equation, double bump (paper Fig. 2, m=1), h=0.01")
    fig.tight_layout()
    fig.savefig("figure2_doublebump_m1.png", dpi=140)
    print(f"wrote figure2_doublebump_m1.png;  worst L1 error over times = {max_l1:.3e}")
    assert max_l1 < 5e-3, "double-bump run deviates from the exact solution"
    print("PASS: double-bump blob solution matches the exact heat solution.")


if __name__ == "__main__":
    main()
