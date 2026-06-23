### ALL CODE IS HANDWRITTEN EXCLUDING SPECIFIC MENTIONS OF CLAUDE WRITTEN CODE ###

import math
import numpy as np
import matplotlib.pyplot as plt
import torch

steps = 100
count = 1000
dimension = 200
epsilon = 0.001     # ULA step size (drives both the MMD and the animations)
report = 1          # number of steps between MMD computations
kernel_var = 10 * dimension
device = "mps"
target_mean = torch.full((dimension,), 5.0, device=device)
target_var = 1 * torch.eye(dimension, device=device)
animation = False   # when run as a script, also render the flow animations (flow_viz.py)


def initial_d(count, dimension, device = "mps"):
     X = torch.empty(count, dimension, device=device)
     return X.log_normal_()

def potential(x, mean, var):
     ### UNFINISHED, BUT UNUSED ###
    return ((x - mean) ** 2 / (2 * var)).sum(-1)

def gradient(x, mean, var):
    return torch.linalg.solve(var, (x - mean).T).T

def ULA_step(epsilon, Xn, target_mean, target_var):
     noise = torch.randn_like(Xn)
     Xn1 = Xn - (epsilon * gradient(Xn, target_mean, target_var)) + (torch.sqrt(torch.tensor(2 * epsilon, device=Xn.device)) * noise)
     return Xn1

def optimize(steps, count, epsilon, dimension, target_mean, target_var, kernel_var, device = "mps", report = 100):
     X = initial_d(count, dimension, device)

     recorded_steps = []
     mmd_history = []
     for step in range(steps):
          X = ULA_step(epsilon, X, target_mean, target_var)
          if (step + 1) % report == 0:
               mmd = mmd_gaussian(target_var, kernel_var, X, target_mean).item()
               recorded_steps.append(step + 1)
               mmd_history.append(mmd)

     return X, recorded_steps, mmd_history

def slogdet(var):
     _, logdet = torch.linalg.slogdet(var)
     return logdet

def sq_mahalanobis(A, B, var):
     # Pairwise squared Mahalanobis distances bw A & B w/ metric var
     A = A.reshape(-1, A.shape[-1])
     B = B.reshape(-1, B.shape[-1])
     AV = torch.linalg.solve(var, A.T).T
     BV = torch.linalg.solve(var, B.T).T
     cross = AV @ B.T
     diagA = (AV * A).sum(-1)
     diagB = (BV * B).sum(-1)
     return diagA.unsqueeze(1) + diagB.unsqueeze(0) - 2 * cross

def mmd_gaussian(target_var, kernel_var, X, target_mean):
     # Uses the UNNORMALIZED Gaussian kernel 
     N, d = X.shape
     # Kernel variance accepts a full (d, d) matrix or a scalar bandwidth.
     if torch.is_tensor(kernel_var) and kernel_var.ndim == 2:
          S = kernel_var
     else:
          S = kernel_var * torch.eye(d, device=device)
     ldS = slogdet(S)

     cov1 = S
     cov2 = S + target_var
     cov3 = S + 2 * target_var

     quad1 = sq_mahalanobis(X, X, cov1)
     t1 = torch.exp(0.5 * (ldS - slogdet(cov1)) - quad1 / 2).sum() / (N**2)

     quad2 = sq_mahalanobis(X, target_mean, cov2)
     t2 = 2 * torch.exp(0.5 * (ldS - slogdet(cov2)) - quad2 / 2).sum() / N

     quad3 = 0 #It is provably zero in the sq_mahalanobis, but actual calculation results in fp error (>0).
     t3 = torch.exp(0.5 * (ldS - slogdet(cov3)) - quad3 / 2).sum()

     return t1 - t2 + t3

def main():
     print("running")
     eps = [epsilon]
     runs = []
     for ep in eps:
          X, recorded_steps, mmd_history = optimize(steps, count, ep, dimension, target_mean, target_var, kernel_var, device, report)
          runs.append((ep, recorded_steps, mmd_history))

     if animation:
          import flow_viz
          flow_viz.render_all()

     plot_metrics(runs)
     print("done")
     return 0

### CLAUDE GENERATED PLOTTING CODE ###

def plot_metrics(runs, log_scale=True):
     """Overlay the MMD-to-target curve for several ULA runs at different epsilons.

     runs: list of (epsilon, recorded_steps, mmd_history) tuples.
     Each run is plotted against continuous time (step x epsilon) so the
     different step sizes share a common physical-time axis.
     """
     fig, ax = plt.subplots(figsize=(8, 5))

     for epsilon, recorded_steps, mmd_history in runs:
          time_axis = np.array(recorded_steps) * epsilon  # continuous-time interpretation of the flow
          ax.plot(time_axis, mmd_history, linewidth=1.2, label=f"epsilon = {epsilon}")

     ax.set_xlabel("Time (step x epsilon)")
     ax.set_ylabel("MMD$^2$ to target")
     ax.set_title("ULA convergence: MMD to target over time")
     ax.grid(True, alpha=0.3)
     ax.legend()

     # Y axis is always linear.
     if log_scale:
          ax.set_xscale("log")  # epsilons span several orders of magnitude in time

     fig.tight_layout()
     fig.savefig("mmd_over_time.png", dpi=150)
     plt.show()

### CLAUDE GENERATED DIMENSION PLOTTING CODE ###
  # For the purpose of visualizing MMD change by dimension

def plot_initial_mmd_by_dimension(dimensions=range(1, 501), device="mps"):
     """Plot the MMD of the initial (un-optimized) distribution to the target
     across dimensions. The target keeps the same per-coordinate parameters as
     the module-level setup (mean 5.0, variance 10 along each axis)."""
     dims = list(dimensions)
     initial_mmds = []
     for d in dims:
          X = initial_d(count, d, device)
          mean = torch.full((d,), 5.0, device=device)
          var = 10 * torch.eye(d, device=device)
          mmd = mmd_gaussian(var, 9*d, X, mean).item()
          initial_mmds.append(mmd)

     fig, ax = plt.subplots(figsize=(8, 5))
     ax.plot(dims, initial_mmds, linewidth=1.2, marker="o", markersize=3)
     ax.set_xlabel("Dimension")
     ax.set_ylabel("Initial MMD$^2$ to target")
     ax.set_title("Initial MMD to target vs dimension")
     ax.grid(True, alpha=0.3)
     #ax.set_yscale("log")
     fig.tight_layout()
     fig.savefig("initial_mmd_by_dimension.png", dpi=150)
     plt.show()

#plot_initial_mmd_by_dimension()

main()


### TESTING MMD FOR EXTREMELY HIGH DIMENSIONS ###

# X = initial_d(count, 20000, device)
# mean = torch.full((20000,), 5.0, device=device)
# var = 10 * torch.eye(20000, device=device)
# mmd = mmd_gaussian(var, 7*20000, X, mean).item()
# print(mmd)


