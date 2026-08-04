"""Test 2: reproduce Section 6 of arXiv:1709.09195 for the heat equation (m=1).

Reproduces:
  * Figure 1 (m=1 panel): exact vs numerical fundamental solution,
    h = 0.02, Gaussian initial data psi_1(tau=0.0625), times 0, .05, .10, .15.
  * Figure 4 (m=1 column): convergence rates at t = 0.05, eps = h^0.99.
    Paper-reported slopes (m=1):  W2 ~ 1.00,  L1 ~ 2.00,  Linf ~ 2.00.

Setup follows Section 6.2 exactly: grid on a line of sidelength 5 centered
at 0, masses m_i = rho_0(ih) * h, Gaussian mollifier phi_eps, eps = h^0.99.
"""
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper_reference import blob_velocity_vec, blob_density

TAU = 0.0625


def psi1(tau, x):
    """Heat kernel profile from Section 6.3 (solves rho_t = rho_xx)."""
    return np.exp(-x**2 / (4 * tau)) / np.sqrt(4 * np.pi * tau)


def setup(h):
    x = np.arange(-2.5, 2.5 + h / 2, h)
    m = psi1(TAU, x) * h
    return x[:, None], m


def integrate(X0, m, eps, T):
    N, d = X0.shape
    def rhs(t, y):
        return blob_velocity_vec(y.reshape(N, d), m, eps).ravel()
    sol = solve_ivp(rhs, (0, T), X0.ravel(), method="RK45",
                    rtol=1e-8, atol=1e-10)
    return sol.y[:, -1].reshape(N, d)


def w2_particles_vs_exact(X, m, tau, midpoint=False):
    """1D W2 distance between the weighted particle measure and psi_1(tau).

    midpoint=False integrates |F_num^{-1}(s) - F_exact^{-1}(s)|^2 ds against
    the atomic quantile function (the honest W2 of the particle measure, as in
    the paper: O(h) discretization error dominates). midpoint=True evaluates
    exact quantiles at mass midpoints, cancelling the leading O(h) term.
    """
    from scipy.special import erfinv
    x = X[:, 0]
    order = np.argsort(x)
    x, w = x[order], m[order] / m.sum()
    if midpoint:
        cum = np.cumsum(w) - w / 2
        exact_q = np.sqrt(4 * tau) * erfinv(2 * cum - 1)
        return np.sqrt(np.sum(w * (x - exact_q) ** 2))
    # subdivide each particle's mass interval for an accurate integral
    K = 16
    edges = np.concatenate([[0.0], np.cumsum(w)])
    s = (edges[:-1, None] + (np.arange(K)[None, :] + 0.5) / K
         * w[:, None]).ravel()
    xq = np.repeat(x, K)
    exact_q = np.sqrt(4 * tau) * erfinv(np.clip(2 * s - 1, -1 + 1e-15, 1 - 1e-15))
    wq = np.repeat(w / K, K)
    return np.sqrt(np.sum(wq * (xq - exact_q) ** 2))


def errors_at(h, T=0.05):
    eps = h**0.99
    X0, m = setup(h)
    X = integrate(X0, m, eps, T)
    tau = TAU + T
    grid = np.linspace(-3.5, 3.5, 4001)
    num = blob_density(grid[:, None], X, m, eps)
    ex = psi1(tau, grid)
    dl = grid[1] - grid[0]
    return (w2_particles_vs_exact(X, m, tau),
            np.sum(np.abs(num - ex)) * dl,
            np.abs(num - ex).max())


def fit_slope(hs, errs):
    return np.polyfit(np.log(hs), np.log(errs), 1)[0]


def convergence():
    hs = np.array([0.08, 0.04, 0.02, 0.01, 0.005])
    rows = [errors_at(h) for h in hs]
    W2, L1, Li = map(np.array, zip(*rows))
    print("\nConvergence at t=0.05 (paper Fig. 4, m=1 column):")
    print(f"{'h':>8} {'W2':>12} {'L1':>12} {'Linf':>12}")
    for h, a, b, c in zip(hs, W2, L1, Li):
        print(f"{h:8.3f} {a:12.3e} {b:12.3e} {c:12.3e}")
    s = (fit_slope(hs, W2), fit_slope(hs, L1), fit_slope(hs, Li))
    print(f"  slopes:  W2 = {s[0]:.2f} (paper 1.00)   "
          f"L1 = {s[1]:.2f} (paper 2.00)   Linf = {s[2]:.2f} (paper 2.00)")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, e, name, slope, ref in zip(axes, (W2, L1, Li),
                                       ("$W_2$", "$L^1$", "$L^\\infty$"),
                                       s, (1.00, 2.00, 2.00)):
        ax.loglog(hs, e, "o-", label=f"slope {slope:.2f} (paper {ref:.2f})")
        ax.set_xlabel("h"); ax.set_ylabel(f"{name} error"); ax.legend()
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("Heat equation (m=1): convergence, t=0.05, $\\varepsilon=h^{0.99}$")
    fig.tight_layout()
    fig.savefig("convergence_heat_1d.png", dpi=140)
    print("  wrote convergence_heat_1d.png")
    return s


def figure1_panel():
    h = 0.02
    eps = h**0.99
    X, m = setup(h)
    grid = np.linspace(-1.4, 1.4, 800)
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = plt.cm.viridis(np.linspace(0, 0.85, 4))
    t_prev = 0.0
    for t, c in zip((0.0, 0.05, 0.10, 0.15), colors):
        if t > t_prev:
            X = integrate(X, m, eps, t - t_prev)
            t_prev = t
        ax.plot(grid, blob_density(grid[:, None], X, m, eps),
                color=c, lw=2.2, label=f"t={t:.2f}")
        ax.plot(grid, psi1(TAU + t, grid), color="k", lw=0.7)
    ax.set_xlabel("Position"); ax.set_ylabel("Height")
    ax.set_title("Heat equation, h=0.02: blob (thick) vs exact (thin)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figure1_heat_m1.png", dpi=140)
    print("wrote figure1_heat_m1.png")


if __name__ == "__main__":
    figure1_panel()
    convergence()
