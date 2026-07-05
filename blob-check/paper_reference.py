"""Direct, literal implementation of the blob method for diffusion
(Carrillo, Craig, Patacchini, arXiv:1709.09195, "A blob method for diffusion").

Implements the ODE system (23) for linear diffusion (m = 1), W = 0:

    dX_i/dt = -grad V(X_i)
              - sum_j grad phi_eps(X_i - X_j) m_j *
                [ 1/(phi_eps * mu)(X_i) + 1/(phi_eps * mu)(X_j) ]

with (phi_eps * mu)(x) = sum_k phi_eps(x - X_k) m_k, and the paper's mollifier
(Section 6.2):

    phi_eps(x) = (8 pi eps^2)^(-d/2) exp(-|x|^2 / (8 eps^2)).

Everything is written with explicit loops / normalized mollifiers so it can be
trusted as a ground-truth reference against the vectorized torch code in
Sampling/config.py (class Blob).

Note on parameter conventions: the mollifier above has variance s = 4 eps^2
per coordinate. Sampling.config.Blob uses exp(-|x|^2/(2*epsilon)), i.e. its
`epsilon` IS the variance s. So Blob(epsilon=4*eps**2) matches the paper's eps.
"""
import numpy as np


def mollifier(z_sq, eps, d):
    """phi_eps evaluated at squared distances z_sq (paper Section 6.2)."""
    return np.exp(-z_sq / (8 * eps**2)) / (8 * np.pi * eps**2) ** (d / 2)


def blob_velocity(X, masses, eps, gradV=None):
    """RHS of paper eq. (23) with m=1, W=0. X: (N,d), masses: (N,). Loops on i."""
    N, d = X.shape
    diff = X[:, None, :] - X[None, :, :]              # (N,N,d) X_i - X_j
    sq = (diff**2).sum(-1)                            # (N,N)
    phi = mollifier(sq, eps, d)                       # (N,N)
    conv = phi @ masses                               # (phi_eps*mu)(X_i), (N,)
    # grad phi_eps(z) = -z/(4 eps^2) * phi_eps(z)
    gphi = -diff / (4 * eps**2) * phi[:, :, None]     # (N,N,d)
    v = np.zeros_like(X)
    for i in range(N):
        s = np.zeros(d)
        for j in range(N):
            s += gphi[i, j] * masses[j] * (1.0 / conv[i] + 1.0 / conv[j])
        v[i] = -s
    if gradV is not None:
        v -= gradV(X)
    return v


def blob_velocity_vec(X, masses, eps, gradV=None):
    """Vectorized version of blob_velocity (memory-lean, O(N^2) not O(N^2 d)).

    Uses sum_j w_ij (X_i - X_j) = (sum_j w_ij) X_i - W X, with
    w_ij = phi_ij m_j (1/conv_i + 1/conv_j).
    """
    N, d = X.shape
    # build w in place to keep peak memory at ~1 NxN buffer
    w = X @ X.T
    w *= -2.0
    n2 = (X**2).sum(1)
    w += n2[:, None]
    w += n2[None, :]
    np.maximum(w, 0.0, out=w)              # squared distances
    w /= -(8 * eps**2)
    np.exp(w, out=w)
    w /= (8 * np.pi * eps**2) ** (d / 2)   # w = phi_ij
    conv = w @ masses
    inv = 1.0 / conv
    w *= masses[None, :]
    w *= inv[:, None] + inv[None, :]
    v = (w.sum(1)[:, None] * X - w @ X) / (4 * eps**2)
    if gradV is not None:
        v -= gradV(X)
    return v


def blob_density(x_eval, X, masses, eps):
    """Blob (regularized) solution, paper eq. (50): mu~ = phi_eps * mu."""
    d = X.shape[1]
    out = np.empty(len(x_eval))
    chunk = max(1, 10_000_000 // max(len(X), 1))
    for a in range(0, len(x_eval), chunk):
        sq = ((x_eval[a:a + chunk, None, :] - X[None, :, :]) ** 2).sum(-1)
        out[a:a + chunk] = mollifier(sq, eps, d) @ masses
    return out


def euler_integrate(X0, masses, eps, dt, T, gradV=None):
    """Forward-Euler integration of eq. (23) (matches the code's time stepping)."""
    X = X0.copy()
    t = 0.0
    while t < T - 1e-12:
        step = min(dt, T - t)
        X = X + step * blob_velocity_vec(X, masses, eps, gradV)
        t += step
    return X
