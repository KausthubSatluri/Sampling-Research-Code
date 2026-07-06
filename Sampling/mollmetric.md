# MollMetric: Implementation Notes

Numerical-stability choices made in the `MollMetric` sampler (`Sampling/config.py`) and a proof that the implemented update is algebraically identical to the original specification.

## 1. The specification

The scheme is the gradient flow of the exact KL divergence $\mathrm{KL}(\rho\|\pi)$, $\pi \propto e^{-U}$, under the mollified Wasserstein metric with Gaussian mollifier
$$\varphi_\varepsilon(z) = (2\pi\varepsilon^2)^{-d/2} e^{-|z|^2/2\varepsilon^2}.$$
For $N$ particles $\rho_t = \frac1N \sum_j \delta_{x^j_t}$, the inner field is
$$u_t(y) = -\,\frac{\displaystyle\sum_j \nabla\varphi_\varepsilon(y - x^j) + \sum_j \varphi_\varepsilon(y - x^j)\,\nabla U(x^j)}{\displaystyle\sum_j \varphi_\varepsilon(y - x^j)},$$
and the particle ODE applies the outer convolution
$$\dot{x}^i = (\varphi_\varepsilon * u_t)(x^i) = \mathbb{E}_{z\sim\mathcal{N}(0,I_d)}\big[u_t(x^i + \varepsilon z)\big],$$
discretized by forward Euler with step $h$.

## 2. Parameter convention

The class parameter `epsilon` is the mollifier **variance**, matching the convention of the `Blob` sampler:
$$\texttt{epsilon} = \varepsilon^2.$$
Everywhere below, $\varepsilon^2$ denotes `self.epsilon` and $\varepsilon = \sqrt{\texttt{epsilon}}$ (computed once per step as `sigma`).

## 3. Choice 1 — normalized weights via softmax (logsumexp stability)

**The problem.** Evaluated literally, both numerator and denominator of $u_t(y)$ contain the factor $(2\pi\varepsilon^2)^{-d/2}$ and sums of terms $e^{-|y-x^j|^2/2\varepsilon^2}$. When $y$ is far from the particle cloud relative to $\varepsilon$, every exponential underflows to $0$ in floating point and the ratio becomes $0/0$.

**The choice.** Define the normalized kernel weights
$$\widetilde{w}_j(y) \;=\; \frac{\varphi_\varepsilon(y - x^j)}{\sum_k \varphi_\varepsilon(y - x^k)} \;=\; \frac{e^{-|y-x^j|^2/2\varepsilon^2}}{\sum_k e^{-|y-x^k|^2/2\varepsilon^2}} \;=\; \operatorname{softmax}_j\!\Big(\!-\tfrac{|y-x^j|^2}{2\varepsilon^2}\Big),$$
where the second equality holds because the normalization constant $(2\pi\varepsilon^2)^{-d/2}$ is common to every term and cancels. PyTorch's `softmax` is computed as $\exp\big(\ell_j - \operatorname{logsumexp}_k \ell_k\big)$ with the max subtracted internally, so it **is** the logsumexp-stabilized evaluation the spec asks for: the largest log-weight is shifted to $0$ before exponentiation, and the weights are exact whenever any single pairwise distance is representable. No unnormalized kernel value is ever materialized.

**Equivalence.** Using $\nabla\varphi_\varepsilon(z) = -\frac{z}{\varepsilon^2}\varphi_\varepsilon(z)$, divide numerator and denominator of $u_t(y)$ by $\sum_k \varphi_\varepsilon(y-x^k)$:
$$u_t(y) \;=\; -\Bigg[\underbrace{-\frac{1}{\varepsilon^2}\sum_j \widetilde{w}_j(y)\,(y - x^j)}_{\texttt{grad\_log\_rho} \;=\; \nabla\log(\varphi_\varepsilon*\rho)(y)} \;+\; \underbrace{\sum_j \widetilde{w}_j(y)\,\nabla U(x^j)}_{\texttt{w @ G} \;=\; \frac{\varphi_\varepsilon*(\nabla U\rho)}{\varphi_\varepsilon*\rho}(y)}\Bigg].$$
This is exactly the line `return -(grad_log_rho + w @ G)`: the division has been absorbed into the weights, and the two ratio terms of the spec are recovered term-by-term with no approximation. (In code the factor $1/\varepsilon^2$ appears as `/ self.epsilon` since `epsilon` stores the variance.)

**One further exact cancellation.** Because the weights are a softmax, $\sum_j \widetilde{w}_j(y) = 1$, so
$$\sum_j \widetilde w_j(y)\,(y - x^j) \;=\; y - \sum_j \widetilde w_j(y)\, x^j,$$
i.e. `grad_log_rho = -(Y - w @ X) / epsilon`. The $N\times N\times d$ tensor of pairwise differences therefore never needs to be materialized: the squared distances come from `torch.cdist`, and the two weighted sums are plain matrix products `w @ X` and `w @ G`. This halves the per-step wall time and reduces peak memory from $O(N^2 d)$ to $O(N^2)$, with no change in what is computed (verified to float64 round-off in `Experiments/test_mollmetric_step.py`).

## 4. Choice 2 — Monte Carlo outer convolution (spec Options B/C)

The outer convolution $(\varphi_\varepsilon * u_t)(x^i)$ does **not** collapse to a kernel sum, since $u_t$ is a smooth ratio rather than a Dirac sum. It is estimated by the spec's Gaussian-expectation identity,
$$(\varphi_\varepsilon * u_t)(x^i) \;=\; \mathbb{E}_{z\sim\mathcal N(0, I_d)}\big[u_t(x^i + \varepsilon z)\big] \;\approx\; \frac1M \sum_{m=1}^M u_t\big(x^i + \varepsilon z_m\big), \qquad z_m \sim \mathcal N(0, I_d)\ \text{fresh each step}.$$
`n_samples` is $M$: the default $M=1$ is the spec's Option B (unbiased; per-step noise is a mean-zero kick whose accumulated effect is $O(\varepsilon\sqrt{Th})$ and vanishes as $h\to0$), and $M>1$ is Option C, reducing the noise by $\sqrt M$ at cost $O(M N^2)$ per step. The estimator is unbiased for every $M$, so the equilibrium is exactly $\pi$ regardless of `n_samples`.

The $M$ draws are evaluated in a loop rather than one batched $(MN)\times N$ kernel, keeping peak memory at the single-sample footprint.

**In practice $M=1$ suffices.** Benchmarks on this branch (Gaussian and mixture targets, $N=1000$) show the equilibrium MMD$^2$ is set almost entirely by the step size $h$, not by $M$: raising $M$ from 1 to 16 changes the tail MMD$^2$ by $<25\%$ while costing $16\times$ per step, whereas $h$ moves it by orders of magnitude. Prefer tuning $h$; leave `n_samples=1`.

## 5. Choice 3 — gradient reuse

$\nabla U(x^j)$ appears inside $u_t$ only evaluated **at the particles**, never at the perturbed query points. It is therefore computed once per step (`G = target.gradient(X, device)`) and reused across all $M$ evaluations of the inner field, as the spec prescribes. Only the kernel weights depend on the query points $y = x^i + \varepsilon z$.

## 6. Summary of the discrete update

Putting the pieces together, the implemented step is
$$x^i_{k+1} \;=\; x^i_k \;+\; \frac{h}{M}\sum_{m=1}^M \Bigg[\frac{1}{\varepsilon^2}\sum_j \widetilde w_j(y^{i,m})\,\big(y^{i,m} - x^j_k\big) \;-\; \sum_j \widetilde w_j(y^{i,m})\,\nabla U(x^j_k)\Bigg], \qquad y^{i,m} = x^i_k + \varepsilon z_{i,m},$$
which is forward Euler on $\dot x^i = (\varphi_\varepsilon * u_t)(x^i)$ with the softmax-stabilized weights of §3 and the Monte Carlo estimator of §4 — i.e., the specification verbatim, up to (i) the unbiased MC estimate of the outer convolution and (ii) exact cancellations that remove all unnormalized kernel evaluations.
