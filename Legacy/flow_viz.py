### CLAUDE GENERATED FLOW VISUALIZATION CODE ###
# There are some small pieces that are not claude generated, 
# but just assume everything is and take it with a grain of salt

"""Visualizations of ULA particles flowing from the initial (log-normal)
distribution toward the Gaussian target.

Single source of truth: every experiment parameter (steps, count, dimension,
step size, device, and the target mean/variance) is pulled from ULA.py's module
globals via _cfg(). Change a global in ULA.py and these animations follow.
The only things defined here are rendering knobs (colors, trail length, fps, seed).

Triggered automatically when you run `python ULA.py` with `animation = True`.
Can also be run standalone (still reads ULA's globals):
  ./.venv/bin/python flow_viz.py all     # build everything (default)
  ./.venv/bin/python flow_viz.py a       # just A   (also: c, d)

Views:
  A  flow_landscape_2d   2D potential level sets + animated particle cloud w/ trails
  C  coord_morph         one coordinate of the d-dim run morphing log-normal -> Gaussian
  D  radial_shell        density of ||X - mu|| converging onto the target shell

A is intrinsically 2D (you can't plot the d-dim landscape), so it forces dimension=2
but takes every other parameter from ULA. C and D use the real ULA dimension.

The analytic target overlays assume the current setup: a target with constant mean
and isotropic covariance (target_var = sigma^2 * I). The dynamics themselves are
faithful regardless; only the drawn target curves rely on that assumption.
"""
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from scipy.stats import chi

import ULA

# ---- rendering knobs (visualization-only; experiment parameters come from ULA) ----
SEED = 0
PARTICLE = "#d9602a"
TARGET = "#185FA5"
TRAIL = 8              # number of past steps drawn as a fading trail in view A
FPS = 12
A_MAX_PARTICLES = 400  # view A only: cap particles drawn (display-only; None = use ULA count)


def _cfg():
    """Pull the single source of truth from ULA's module globals."""
    mean, var = ULA.target_mean, ULA.target_var
    mu = float(mean.flatten()[0])
    sigma2 = float(var.flatten()[0]) if var.ndim == 1 else float(var[0, 0])
    return dict(steps=ULA.steps, count=ULA.count, dimension=ULA.dimension,
                eps=ULA.epsilon, device=ULA.device, mu=mu, sigma2=sigma2)


# ----------------------------------------------------------------------------- runners


def run_2d(count, steps, eps, mu, sigma2, device):
    """Full (steps+1, count, 2) trajectory of a d=2 ULA run."""
    torch.manual_seed(SEED)
    mean = torch.full((2,), mu, device=device)
    var = sigma2 * torch.eye(2, device=device)
    X = ULA.initial_d(count, 2, device)
    snaps = [X.detach().cpu().numpy().copy()]
    for _ in range(steps):
        X = ULA.ULA_step(eps, X, mean, var)
        snaps.append(X.detach().cpu().numpy().copy())
    return np.stack(snaps)


def run_highd(count, steps, eps, d, mu, sigma2, device):
    """One d-dimensional run; record coordinate 0 and the radius ||X-mu|| each step."""
    torch.manual_seed(SEED)
    mean = torch.full((d,), mu, device=device)
    var = sigma2 * torch.eye(d, device=device)
    X = ULA.initial_d(count, d, device)
    c0 = [X[:, 0].detach().cpu().numpy().copy()]
    rad = [(X - mean).norm(dim=1).detach().cpu().numpy().copy()]
    for _ in range(steps):
        X = ULA.ULA_step(eps, X, mean, var)
        c0.append(X[:, 0].detach().cpu().numpy().copy())
        rad.append((X - mean).norm(dim=1).detach().cpu().numpy().copy())
    return np.stack(c0), np.stack(rad)


def _save(anim, name):
    anim.save(f"{name}.gif", writer=PillowWriter(fps=FPS), dpi=90)
    print(f"  wrote {name}.gif")


# ----------------------------------------------------------------------------- A: 2D landscape

def build_landscape_2d(cfg):
    steps, count, eps = cfg["steps"], cfg["count"], cfg["eps"]
    mu, sigma2, device = cfg["mu"], cfg["sigma2"], cfg["device"]
    sig = np.sqrt(sigma2)
    n = count if A_MAX_PARTICLES is None else min(count, A_MAX_PARTICLES)

    P = run_2d(n, steps, eps, mu, sigma2, device)        # (T, N, 2); n capped for display only
    T = P.shape[0]
    frames = list(range(0, T, 2))                        # every other step keeps the gif light
    lim = (min(-1.5 * sig, mu - 3.3 * sig), mu + 3.3 * sig)

    gx = np.linspace(*lim, 300)
    GX, GY = np.meshgrid(gx, gx)
    dens = np.exp(-((GX - mu) ** 2 + (GY - mu) ** 2) / (2 * sigma2))  # target density (unnorm.)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.contourf(GX, GY, dens, levels=12, cmap="Blues", alpha=0.85)
    ax.contour(GX, GY, dens, levels=6, colors=TARGET, linewidths=0.6, alpha=0.5)  # level sets
    ax.plot(mu, mu, "+", color=TARGET, ms=12, mew=2)
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal")
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")

    lc = LineCollection([], colors=PARTICLE, linewidths=0.6, alpha=0.25)
    ax.add_collection(lc)
    scat = ax.scatter(P[0, :, 0], P[0, :, 1], s=9, c=PARTICLE, alpha=0.8, edgecolors="none")
    title = ax.set_title("")

    def update(i):
        scat.set_offsets(P[i])
        seg = P[max(0, i - TRAIL):i + 1]            # (L, N, 2)
        lc.set_segments(list(seg.transpose(1, 0, 2)))
        title.set_text(f"ULA flow, d=2   step {i}/{steps}   (time = {i * eps:g})")
        return scat, lc, title

    update(4)
    fig.tight_layout(); fig.savefig("flow_landscape_2d.png", dpi=110)
    anim = FuncAnimation(fig, update, frames=frames, interval=80, blit=False)
    _save(anim, "flow_landscape_2d")
    plt.close(fig)


# ----------------------------------------------------------------------------- C: per-coordinate morph

def build_coord_morph(cfg):
    steps, count, d, eps = cfg["steps"], cfg["count"], cfg["dimension"], cfg["eps"]
    mu, sigma2, device = cfg["mu"], cfg["sigma2"], cfg["device"]
    sig = np.sqrt(sigma2)

    c0, _ = run_highd(count, steps, eps, d, mu, sigma2, device)   # (T, N)
    T = c0.shape[0]
    lim = (mu - 3.6 * sig, mu + 4.5 * sig)
    grid = np.linspace(*lim, 400)
    target_pdf = np.exp(-((grid - mu) ** 2) / (2 * sigma2)) / (sig * np.sqrt(2 * np.pi))
    pot = (grid - mu) ** 2 / (2 * sigma2)                         # 1-coordinate potential U_1(x)
    bins = np.linspace(*lim, 60)
    top_ymax = target_pdf.max() * 2.7
    pot_ymax = ((lim[1] - mu) ** 2) / (2 * sigma2) * 1.05

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 6), height_ratios=[2, 1], sharex=True)

    ax1.plot(grid, target_pdf, color=TARGET, lw=2,
             label=f"target $\\mathcal{{N}}({mu:g},{sigma2:g})$")
    hist_artists = [ax1.bar([], [])]
    ax1.set_xlim(*lim); ax1.set_ylim(0, top_ymax)
    ax1.set_ylabel("density of $x_1$"); ax1.legend(loc="upper right")

    ax2.plot(grid, pot, color=TARGET, lw=1.5, alpha=0.7)
    pts, = ax2.plot([], [], "o", color=PARTICLE, ms=3, alpha=0.5)
    ax2.set_xlim(*lim); ax2.set_ylim(0, pot_ymax)
    ax2.set_xlabel("$x_1$"); ax2.set_ylabel("potential $U_1(x_1)$")
    title = ax1.set_title("")

    def update(i):
        for b in hist_artists[0]:
            b.remove()
        _, _, patches = ax1.hist(c0[i], bins=bins, density=True, color=PARTICLE, alpha=0.55)
        hist_artists[0] = patches
        xi = c0[i]
        pts.set_data(xi, (xi - mu) ** 2 / (2 * sigma2))
        title.set_text(f"coordinate 0 of the d={d} run   step {i}/{steps}")
        return list(patches) + [pts, title]

    update(6)
    fig.tight_layout(); fig.savefig("coord_morph.png", dpi=120)
    anim = FuncAnimation(fig, update, frames=T, interval=70, blit=False)
    _save(anim, "coord_morph")
    plt.close(fig)


# ----------------------------------------------------------------------------- D: radial shell

def build_radial_shell(cfg):
    # ||X - mu|| spans ~100x (initial log-normal outliers vs. a tight target shell),
    # so we plot density in log10(radius): both the initial spread and the target shell fit,
    # and you watch the mass migrate left onto the shell. Densities are transformed accordingly.
    steps, count, d, eps = cfg["steps"], cfg["count"], cfg["dimension"], cfg["eps"]
    mu, sigma2, device = cfg["mu"], cfg["sigma2"], cfg["device"]
    sig = np.sqrt(sigma2)

    _, rad = run_highd(count, steps, eps, d, mu, sigma2, device)   # (T, N)
    T = rad.shape[0]
    shell = sig * np.sqrt(d - 1)                  # mode of the target radius (sigma * chi_d)

    L = np.log10(rad)
    lmin, lmax = np.log10(3.0), np.percentile(L[0], 99.5)
    lgrid = np.linspace(lmin, lmax, 400)
    r_of_l = 10.0 ** lgrid
    fR = chi.pdf(r_of_l / sig, df=d) / sig                       # density of ||X-mu||
    fL = fR * r_of_l * np.log(10.0)                              # -> density of log10||X-mu||
    ymax = fL.max() * 1.5
    bins = np.linspace(lmin, lmax, 70)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(lgrid, fL, color=TARGET, lw=2, label=f"target shell ($\\sigma\\,\\chi_{{{d}}}$)")
    ax.axvline(np.log10(shell), color=TARGET, ls="--", lw=1, alpha=0.6)
    ax.text(np.log10(shell), ymax * 0.93, f"  shell $\\approx${shell:.1f}", color=TARGET, fontsize=9)
    hist_artists = [ax.bar([], [])]
    ticks = [3, 5, 10, 20, 50, 100, 300, 1000, 3000]
    ticks = [t for t in ticks if lmin <= np.log10(t) <= lmax]
    ax.set_xticks(np.log10(ticks)); ax.set_xticklabels(ticks)
    ax.set_xlim(lmin, lmax); ax.set_ylim(0, ymax)
    ax.set_xlabel(r"distance to target mean  $\|X-\mu\|$  (log scale)"); ax.set_ylabel("density")
    ax.legend(loc="upper right")
    title = ax.set_title("")

    def update(i):
        for b in hist_artists[0]:
            b.remove()
        _, _, patches = ax.hist(L[i], bins=bins, density=True, color=PARTICLE, alpha=0.6)
        hist_artists[0] = patches
        title.set_text(f"radial convergence, d={d}   step {i}/{steps}   (time = {i * eps:g})")
        return list(patches) + [title]

    update(0)
    fig.tight_layout(); fig.savefig("radial_shell.png", dpi=120)
    anim = FuncAnimation(fig, update, frames=T, interval=70, blit=False)
    _save(anim, "radial_shell")
    plt.close(fig)


# -----------------------------------------------------------------------------

def render_all(which="all"):
    cfg = _cfg()
    print(f"[flow_viz] device={cfg['device']} steps={cfg['steps']} count={cfg['count']} "
          f"dimension={cfg['dimension']} eps={cfg['eps']} mu={cfg['mu']:g} sigma2={cfg['sigma2']:g}")
    if which in ("a", "all"):
        print("A: 2D landscape + particle flow"); build_landscape_2d(cfg)
    if which in ("c", "all"):
        print("C: per-coordinate density morph"); build_coord_morph(cfg)
    if which in ("d", "all"):
        print("D: radial shell convergence"); build_radial_shell(cfg)
    print("done")


if __name__ == "__main__":
    render_all(sys.argv[1].lower() if len(sys.argv) > 1 else "all")
