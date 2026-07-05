### CLAUDE GENERATED FLOW VISUALIZATION CODE ###
# There are some small pieces that are not claude generated,
# but just assume everything is and take it with a grain of salt

## THIS IS A COPIED AND SLIGHTLY ALTERED VERSION OF THE LEGACY VERSION ##

"""Visualizations of sampler particles flowing from the initial distribution
toward the Gaussian target.

Single source of truth: every experiment parameter (steps, count, dimension,
step size, device, and the target mean/variance) is pulled from an Experiment
object via _cfg(). This is the Experiment-driven successor of Legacy/flow_viz.py
(which read ULA.py's module globals); the legacy file is left intact as a
reference.

Triggered automatically from Experiment.run(animate=True), which calls
Experiment.animate() -> render_all(experiment). All output lands in the
experiment's output_dir.

Views:
  A  flow_landscape_2d   2D potential level sets + animated particle cloud w/ trails
  C  coord_morph         one coordinate of the d-dim run morphing initial -> Gaussian
  D  radial_shell        density of ||X - mu|| converging onto the target shell

A single d-dimensional run drives all three views: under the isotropic-Gaussian
assumption below the marginal of coordinates 0 & 1 is exactly a 2D run, so A
plots coords (0, 1), C plots coord 0, and D plots the radius ||X - mu||.

The drawn potential surfaces are pulled from the target itself: view A's density
landscape and view C's potential curve (and the particle markers on it) come from
target.potential() evaluated on a slice through the target's (weighted) center, so
they track whatever potential the target defines -- single Gaussian or mixture.

View C's target-density overlay is the exact 1D marginal of coordinate 0, computed
in closed form as a weighted sum of the per-component Gaussians
(sum_k w_k N(mu_k[0], Sigma_k[0,0])); for a single Gaussian this collapses to that
one Gaussian. Axis windows and the mode markers in view A also span every mixture
component. View D (radial shell) still assumes a single isotropic Gaussian and is
dropped for mixtures by Experiment.animate(); the dynamics are faithful regardless.
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from scipy.stats import chi

# ---- rendering knobs (visualization-only; experiment parameters come from the Experiment) ----
SEED = 0
PARTICLE = "#d9602a"
TARGET = "#185FA5"
TRAIL = 8              # number of past steps drawn as a fading trail in view A
FPS = 12
A_MAX_PARTICLES = None  # view A only: cap particles drawn (display-only; None = use full count)
A_GRID = 160           # view A only: landscape resolution (potential is evaluated per grid point)


def _target_stats(target):
    """Per-component (weights, means, var of coord 0, var of coord 1) plus the
    weighted overall center, as numpy, for either a single GaussianTarget (K=1) or
    a GaussianMixtureTarget (K components).

    These let the views draw exact marginals/landscapes and frame axis windows that
    span every component, instead of assuming a single isotropic Gaussian. The slice
    base point (`center`) is the weighted mean of the component means; for a single
    Gaussian that is just its mean.
    """
    if hasattr(target, "means"):           # GaussianMixtureTarget
        means = torch.stack(target.means).detach().cpu().numpy()        # (K, d)
        covs = torch.stack(target.covs).detach().cpu().numpy()          # (K, d, d)
        w = target.weights.detach().cpu().numpy().astype(float)
    else:                                   # GaussianTarget
        means = target.mean.detach().cpu().numpy()[None, :]             # (1, d)
        covs = target.cov_matrix.detach().cpu().numpy()[None, :, :]     # (1, d, d)
        w = np.ones(1)
    w = w / w.sum()
    cov0 = covs[:, 0, 0]                                                # (K,)
    cov1 = covs[:, 1, 1] if covs.shape[1] > 1 else cov0                 # (K,)
    center = (w[:, None] * means).sum(0)                               # (d,)
    return w, means, cov0, cov1, center


def _cfg(exp):
    """Pull the single source of truth from an Experiment.

    The potential surfaces come from exp.target via target.potential(); the
    per-component stats (weights/means/coord variances/center) come from
    _target_stats() and drive the exact marginals and axis windows for both a
    single Gaussian and a mixture. step_size may be a list of step sizes; animations
    depict a single run, so we take the first.
    """
    w, means, cov0, cov1, center = _target_stats(exp.target)
    eps = exp.step_size[0] if isinstance(exp.step_size, list) else exp.step_size
    # mu/sigma2 are scalar summaries used only by view D (radial shell), which runs
    # for single Gaussians only; there w=1 so they are exact.
    return dict(steps=exp.steps, count=exp.initial.count, dimension=exp.target.dimension,
                eps=eps, mu=float(center[0]), sigma2=float((w * cov0).sum()),
                output_dir=exp.output_dir, target=exp.target, mean=center,
                weights=w, means_k=means, cov0=cov0, cov1=cov1)


def _slice_potential(target, mean_vec, overrides, device="cpu"):
    """Target potential U on a slice through the mean.

    `overrides` maps coordinate index -> 1D array of length M (all the same M);
    those coordinates vary while every other coordinate is held at mean_vec.
    Target.potential is single-point only, so we loop over the M points. Evaluated
    on CPU by default: the landscape/curve are static and device-independent, and
    CPU avoids per-call accelerator overhead. Returns U as an (M,) numpy array.
    """
    cols = list(overrides.values())
    M = len(cols[0])
    pts = np.tile(np.asarray(mean_vec, dtype=float), (M, 1))   # (M, d), all at the mean
    for idx, vals in overrides.items():
        pts[:, idx] = vals
    dtype = getattr(getattr(target, "mean", None), "dtype", torch.float32)
    x = torch.as_tensor(pts, dtype=dtype, device=device)
    return np.array([float(target.potential(x[i], device)) for i in range(M)])


# ----------------------------------------------------------------------------- runner


def run_record(exp, cfg, device):
    """One d-dimensional run driven by the experiment's sampler/initial/target.

    Records the tiny per-step arrays the three views need (not the full (T,N,d)
    trajectory): coordinate 0, coordinate 1, and the radius ||X - mu||.
    Returns (c0, c1, rad), each of shape (T, N).
    """
    torch.manual_seed(SEED)
    eps = cfg["eps"]
    X = exp.initial.sample(device)
    mean = exp.target.mean.to(device)

    def snap(t):
        return t.detach().cpu().numpy().copy()

    c0 = [snap(X[:, 0])]
    c1 = [snap(X[:, 1])]
    rad = [snap((X - mean).norm(dim=1))]
    for _ in range(cfg["steps"]):
        X = exp.sampler.step(X, exp.target, eps, device)
        c0.append(snap(X[:, 0]))
        c1.append(snap(X[:, 1]))
        rad.append(snap((X - mean).norm(dim=1)))
    return np.stack(c0), np.stack(c1), np.stack(rad)


def _save(anim, name, out_dir):
    path = os.path.join(out_dir, f"{name}.gif")
    anim.save(path, writer=PillowWriter(fps=FPS), dpi=90)
    print(f"  wrote {path}")


# ----------------------------------------------------------------------------- A: 2D landscape

def build_landscape_2d(cfg, c0, c1):
    steps, count, eps = cfg["steps"], cfg["count"], cfg["eps"]
    out_dir = cfg["output_dir"]
    target, center = cfg["target"], cfg["mean"]
    means, cov0, cov1 = cfg["means_k"], cfg["cov0"], cfg["cov1"]
    n = count if A_MAX_PARTICLES is None else min(count, A_MAX_PARTICLES)

    # Coords (0, 1) of the real run are exactly a 2D run under the isotropic
    # assumption; cap particles for display only.
    P = np.stack([c0[:, :n], c1[:, :n]], axis=-1)        # (T, N, 2)
    T = P.shape[0]
    frames = list(range(0, T, 2))                        # every other step keeps the gif light
    # Square window spanning every component mode in coords (0, 1), +- 3.3 sigma.
    s0, s1 = np.sqrt(cov0), np.sqrt(cov1)
    lo = min((means[:, 0] - 3.3 * s0).min(), (means[:, 1] - 3.3 * s1).min())
    hi = max((means[:, 0] + 3.3 * s0).max(), (means[:, 1] + 3.3 * s1).max())
    lim = (lo, hi)

    gx = np.linspace(*lim, A_GRID)
    GX, GY = np.meshgrid(gx, gx)
    # Target density on the (0, 1) slice: U from target.potential() with the other
    # coords held at the (weighted) center, then exp(-U). For a mixture this is the
    # genuine multi-modal landscape, not a single Gaussian bump.
    U = _slice_potential(target, center, {0: GX.ravel(), 1: GY.ravel()}).reshape(GX.shape)
    dens = np.exp(-U)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.contourf(GX, GY, dens, levels=12, cmap="Blues", alpha=0.85)
    ax.contour(GX, GY, dens, levels=6, colors=TARGET, linewidths=0.6, alpha=0.5)  # level sets
    ax.plot(means[:, 0], means[:, 1], "+", color=TARGET, ms=12, mew=2)  # one mark per component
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
        title.set_text(f"flow, d=2   step {i}/{steps}   (time = {i * eps:g})")
        return scat, lc, title

    update(0)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "flow_landscape_2d.png"), dpi=110)
    anim = FuncAnimation(fig, update, frames=frames, interval=80, blit=False)
    _save(anim, "flow_landscape_2d", out_dir)
    plt.close(fig)


# ----------------------------------------------------------------------------- C: per-coordinate morph

def build_coord_morph(cfg, c0):
    steps, d, eps = cfg["steps"], cfg["dimension"], cfg["eps"]
    out_dir = cfg["output_dir"]
    target, center = cfg["target"], cfg["mean"]
    w, means, cov0 = cfg["weights"], cfg["means_k"], cfg["cov0"]
    s0 = np.sqrt(cov0)

    T = c0.shape[0]
    lim = ((means[:, 0] - 3.6 * s0).min(), (means[:, 0] + 4.5 * s0).max())
    grid = np.linspace(*lim, 400)
    # Exact marginal of coordinate 0: sum_k w_k N(mu_k[0], Sigma_k[0,0]). For a
    # single Gaussian this is that one Gaussian; for a mixture it is the genuine
    # (possibly multi-modal) 1D marginal, not a single bump.
    target_pdf = np.zeros_like(grid)
    for wk, mk, vk in zip(w, means[:, 0], cov0):
        target_pdf += wk * np.exp(-((grid - mk) ** 2) / (2 * vk)) / np.sqrt(2 * np.pi * vk)
    # Coordinate-0 potential U_1(x) from target.potential(), other coords at the center.
    pot = _slice_potential(target, center, {0: grid})
    bins = np.linspace(*lim, 60)
    top_ymax = target_pdf.max() * 2.7
    pot_ymax = pot.max() * 1.05

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 6), height_ratios=[2, 1], sharex=True)

    K = len(w)
    label = (f"target $\\mathcal{{N}}({means[0, 0]:g},{cov0[0]:g})$" if K == 1
             else f"target marginal (mixture, $K={K}$)")
    ax1.plot(grid, target_pdf, color=TARGET, lw=2, label=label)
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
        # Particles sit on the drawn potential curve; interpolate it (cheap, and
        # avoids re-evaluating target.potential() per particle per frame).
        pts.set_data(xi, np.interp(xi, grid, pot))
        title.set_text(f"coordinate 0 of the d={d} run   step {i}/{steps}")
        return list(patches) + [pts, title]

    update(0)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "coord_morph.png"), dpi=120)
    anim = FuncAnimation(fig, update, frames=T, interval=70, blit=False)
    _save(anim, "coord_morph", out_dir)
    plt.close(fig)


# ----------------------------------------------------------------------------- D: radial shell

def build_radial_shell(cfg, rad):
    # ||X - mu|| spans ~100x (initial outliers vs. a tight target shell),
    # so we plot density in log10(radius): both the initial spread and the target shell fit,
    # and you watch the mass migrate left onto the shell. Densities are transformed accordingly.
    steps, d, eps = cfg["steps"], cfg["dimension"], cfg["eps"]
    mu, sigma2, out_dir = cfg["mu"], cfg["sigma2"], cfg["output_dir"]
    sig = np.sqrt(sigma2)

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
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "radial_shell.png"), dpi=120)
    anim = FuncAnimation(fig, update, frames=T, interval=70, blit=False)
    _save(anim, "radial_shell", out_dir)
    plt.close(fig)


# -----------------------------------------------------------------------------

def render_all(experiment, which="all", device="cpu", record=None):
    cfg = _cfg(experiment)
    print(f"[flow_viz] device={device} steps={cfg['steps']} count={cfg['count']} "
          f"dimension={cfg['dimension']} eps={cfg['eps']} mu={cfg['mu']:g} sigma2={cfg['sigma2']:g}")
    # Reuse the trajectory captured during Experiment.run(); only re-simulate when
    # animate() is called standalone with nothing recorded yet. rad is None for a mixture.
    if record is not None:
        c0, c1, rad = record["c0"], record["c1"], record.get("rad")
    else:
        c0, c1, rad = run_record(experiment, cfg, device)
    if which == "all" or "a" in which:
        print("A: 2D landscape + particle flow"); build_landscape_2d(cfg, c0, c1)
    if which == "all" or "c" in which:
        print("C: per-coordinate density morph"); build_coord_morph(cfg, c0)
    if (which == "all" or "d" in which) and rad is not None:
        print("D: radial shell convergence"); build_radial_shell(cfg, rad)
    print("done")
