"""Test 5: two-dimensional heat equation convergence (paper Fig. 5, m=1).

Same setup as heat_1d.py but on a 2D grid (square, Section 6.2), Gaussian
initial data psi_1(0.0625), errors at t = 0.05 with eps = h^0.99.
The paper reports rates in 2D "similar" to 1D: W2 ~ h, L1 ~ h^2, Linf ~ h^2.

Grid truncated to |x| <= 1.75 (initial mass outside < 1e-5) to keep the
O(N^2) velocity evaluation fast; forward Euler in time (dt = 1e-3), which the
paper notes contributes lower-order error.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper_reference import blob_velocity_vec, blob_density

TAU = 0.0625


def psi1_2d(tau, X):
    return np.exp(-(X**2).sum(-1) / (4 * tau)) / (4 * np.pi * tau)


def setup(h, R=1.75):
    g = np.arange(-R, R + h / 2, h)
    GX, GY = np.meshgrid(g, g)
    X = np.stack([GX.ravel(), GY.ravel()], -1)
    keep = (X**2).sum(-1) <= R**2
    X = X[keep]
    m = psi1_2d(TAU, X) * h**2
    return X, m


def errors_at(h, T=0.05, dt=1e-3):
    eps = h**0.99
    X, m = setup(h)
    t = 0.0
    while t < T - 1e-12:
        step = min(dt, T - t)
        X = X + step * blob_velocity_vec(X, m, eps)
        t += step
    tau = TAU + T
    # L1 / Linf on a grid over the bulk
    g = np.linspace(-2.2, 2.2, 221)
    GX, GY = np.meshgrid(g, g)
    P = np.stack([GX.ravel(), GY.ravel()], -1)
    num = blob_density(P, X, m, eps)
    ex = psi1_2d(tau, P)
    dl = (g[1] - g[0]) ** 2
    L1 = np.abs(num - ex).sum() * dl
    Li = np.abs(num - ex).max()
    # W2 via radial symmetry: both measures are isotropic, so W2 equals the 1D
    # W2 between radial distributions... not exactly for the particle cloud, so
    # instead report the (upper-bound) quantile coupling per-axis? Keep it
    # simple and paper-faithful: compare radius distributions (exact for
    # radially-symmetric transport).
    r = np.sqrt((X**2).sum(-1))
    order = np.argsort(r)
    r, w = r[order], m[order] / m.sum()
    from scipy.stats import chi
    K = 16
    edges = np.concatenate([[0.0], np.cumsum(w)])
    s = (edges[:-1, None] + (np.arange(K)[None, :] + 0.5) / K * w[:, None]).ravel()
    rq = np.repeat(r, K)
    exact_q = chi.ppf(np.clip(s, 1e-15, 1 - 1e-15), df=2) * np.sqrt(2 * tau)
    wq = np.repeat(w / K, K)
    W2 = np.sqrt(np.sum(wq * (rq - exact_q) ** 2))
    return W2, L1, Li


def main():
    import os, json
    hs = np.array([0.2, 0.1, 0.05, 0.035])
    # cache per-h results so the (slow) fine grids can be computed in
    # separate invocations
    cache = "heat2d_cache.json"
    done = json.load(open(cache)) if os.path.exists(cache) else {}
    rows = []
    for h in hs:
        key = f"{h:.6g}"
        if key not in done:
            done[key] = errors_at(h)
            json.dump(done, open(cache, "w"))
        rows.append(done[key])
    W2, L1, Li = map(np.array, zip(*rows))
    print("2D heat equation, errors at t=0.05 (paper Fig. 5, m=1):")
    print(f"{'h':>7} {'W2(radial)':>12} {'L1':>12} {'Linf':>12}")
    for h, a, b, c in zip(hs, W2, L1, Li):
        print(f"{h:7.3f} {a:12.3e} {b:12.3e} {c:12.3e}")
    sl = [np.polyfit(np.log(hs), np.log(e), 1)[0] for e in (W2, L1, Li)]
    print(f"  slopes:  W2 = {sl[0]:.2f} (paper ~1)   L1 = {sl[1]:.2f} (paper ~2)   "
          f"Linf = {sl[2]:.2f} (paper ~2)")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, e, name, s in zip(axes, (W2, L1, Li),
                              ("$W_2$ (radial)", "$L^1$", "$L^\\infty$"), sl):
        ax.loglog(hs, e, "o-", label=f"slope {s:.2f}")
        ax.set_xlabel("h"); ax.set_ylabel(f"{name} error"); ax.legend()
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("2D heat equation (m=1): convergence at t=0.05")
    fig.tight_layout()
    fig.savefig("convergence_heat_2d.png", dpi=140)
    print("  wrote convergence_heat_2d.png")


if __name__ == "__main__":
    main()
