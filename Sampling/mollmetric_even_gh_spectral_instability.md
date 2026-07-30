# Why even-order Gauss–Hermite quadrature produces poles in `MollMetric`

## 1. Conclusion and status

The pole collapse is a many-particle spectral instability introduced by the deterministic quadrature of the outer Gaussian convolution. The exact convolution is diffusive at every spatial frequency. A tensor-product Gauss–Hermite rule replaces the exact positive Gaussian Fourier multiplier by a finite cosine sum. For every even one-dimensional order tested, that sum becomes negative at a moderate dimensionless frequency. At those wavelengths the sign of the entropic force is reversed: a density excess is compressed rather than dispersed. The error is reused at every step, so the affected density modes grow until finite groups of particles become coincident poles.

The absence of an origin node is not the fundamental cause. It is a conspicuous correlate of the parity effect. A degree-five, moment-matched, fixed rule with no origin node remained dispersed through flow time 3000, while a moment-matched rule containing an origin node collapsed when its discrete Fourier multiplier had a negative or nearly neutral lobe. What controls stability is the quadrature multiplier’s positive margin over the wavelengths that the particle cloud can represent.

This report separates three levels of confidence. The linearized multiplier calculation is exact in a locally homogeneous equilibrium and its Gaussian-target refinement is exact to first order before interpreting global mode coupling. The repository implementation reproduced the predicted sign and magnitude for isolated density waves. Full nonlinear flows then reproduced poles with orders 2, 4, 6, and 8 at rates ordered by the calculated anti-diffusive gain. The evidence identifies the mechanism, but it is not a theorem that classifies every finite particle configuration, target, or quadrature rule.

## 2. Where quadrature enters the implemented sampler

To avoid the conflicting epsilon notation in the older notes, let

$$
\tau=\texttt{MollMetric.epsilon},\qquad \sigma=\sqrt{\tau},
$$

so that the implemented Gaussian kernel is

$$
\phi_\tau(r)=(2\pi\tau)^{-d/2}
\exp\!\left(-\frac{\lVert r\rVert^2}{2\tau}\right).
$$

For particles $X=(x_1,\ldots,x_N)$, define

$$
\omega_j(y)
=
\frac{\exp(-\lVert y-x_j\rVert^2/(2\tau))}
{\sum_{\ell=1}^N\exp(-\lVert y-x_\ell\rVert^2/(2\tau))}
\quad\text{and}\quad
G_j=\nabla U(x_j).
$$

`MollMetric._u` computes

$$
u_X(y)
=
\frac{y-\sum_j\omega_j(y)x_j}{\tau}
-\sum_j\omega_j(y)G_j.
\tag{1}
$$

The target gradient $G$ is evaluated once at the particles. All particle interactions inside $u_X$ are evaluated through the full softmax weight matrix. Quadrature is not used there.

Quadrature appears only in the outer convolution

$$
v_i
=
\mathbb E_{Z\sim N(0,I_d)}
\left[u_X(x_i+\sigma Z)\right].
\tag{2}
$$

The deterministic implementation is

$$
v_i^Q
=
\sum_{r=1}^{S} a_r\,
u_X(x_i+\sigma z_r),
\qquad
x_i^{+}=x_i+h\,v_i^Q.
\tag{3}
$$

`GaussHermiteIntegrator` uses $n$ standardized one-dimensional nodes per coordinate and their tensor product, so $S=n^d$. Its nodes are shared by all particles and cached across all steps. `AutoIntegrator` selects this rule in the reported two-dimensional regime. Thus `n_samples=2`, `4`, `6`, or `8` means 4, 16, 36, or 64 fixed outer nodes in two dimensions, not that many random inner samples.

`Experiment.optimize` only calls `sampler.step`; the MMD classes and plotting code report the result but do not influence the dynamics. This distinction matters because the poles preserve the large-scale location and covariance of the cloud surprisingly well while destroying its microscopic spacing.

## 3. Linearization at the exact target

Let $\pi=Z^{-1}e^{-U}$ and write the continuum inner field as

$$
u_\rho(y)
=
-
\frac{\nabla(\phi_\tau*\rho)(y)
+[\phi_\tau*(\rho\nabla U)](y)}
{(\phi_\tau*\rho)(y)}.
\tag{4}
$$

At $\rho=\pi$, the numerator is zero. Indeed,

$$
\pi\nabla U=-\nabla\pi
$$

and integration by parts gives

$$
\nabla(\phi_\tau*\pi)
+\phi_\tau*(\pi\nabla U)=0.
\tag{5}
$$

Now perturb the target by

$$
\rho_\eta=\pi(1+\eta f),\qquad |\eta|\ll 1.
$$

The zeroth-order numerator remains zero, and the first-order numerator simplifies exactly:

$$
\begin{aligned}
\nabla\!\left[\phi_\tau*(\pi f)\right]
+\phi_\tau*(\pi f\nabla U)
&=
\phi_\tau*\nabla(\pi f)-\phi_\tau*(f\nabla\pi)\\
&=
\phi_\tau*(\pi\nabla f).
\end{aligned}
$$

Therefore

$$
u_{\rho_\eta}(y)
=
-\eta\,
\frac{\left[\phi_\tau*(\pi\nabla f)\right](y)}
{(\phi_\tau*\pi)(y)}
+O(\eta^2).
\tag{6}
$$

Equation (6) shows that the instability is not caused by an error in the target drift alone. At equilibrium the drift and entropy terms cancel exactly; the relevant first-order field is a smoothed gradient of the relative density perturbation.

## 4. Local Fourier geometry

On a spatial patch where $\pi$ varies slowly compared with the perturbation wavelength and $\sigma$, equation (6) reduces to

$$
u_1\approx-\phi_\tau*\nabla f.
\tag{7}
$$

Take

$$
f(x)=A\cos(k\cdot x).
$$

Then

$$
u_1(y)
=
A\,k\,
\exp\!\left(-\frac{\tau\lVert k\rVert^2}{2}\right)
\sin(k\cdot y).
\tag{8}
$$

For a symmetric outer quadrature define its discrete characteristic function

$$
\chi_Q(q)
=
\sum_{r=1}^{S}a_r\cos(q\cdot z_r).
\tag{9}
$$

Substitution of (8) into (3) yields

$$
v_1^Q(x)
=
A\,k\,
\exp\!\left(-\frac{\tau\lVert k\rVert^2}{2}\right)
\chi_Q(\sigma k)
\sin(k\cdot x).
\tag{10}
$$

Linearizing the continuity equation

$$
\partial_t\rho=-\nabla\cdot(\rho v)
$$

on that patch gives the density-amplitude equation

$$
\dot A
=
-\lVert k\rVert^2
\exp\!\left(-\frac{\tau\lVert k\rVert^2}{2}\right)
\chi_Q(\sigma k)\,A.
\tag{11}
$$

For the exact Gaussian outer convolution,

$$
\chi_{\mathrm{exact}}(q)
=
\exp\!\left(-\frac{\lVert q\rVert^2}{2}\right)>0,
$$

and hence

$$
\dot A_{\mathrm{exact}}
=
-\lVert k\rVert^2
\exp(-\tau\lVert k\rVert^2)A<0.
\tag{12}
$$

The exact flow damps every nonconstant local density wave. A deterministic quadrature with $\chi_Q(\sigma k)<0$ changes the sign in (11), giving $\dot A>0$. This is literal anti-diffusion, not merely a large quadrature error.

For tensor-product Gauss–Hermite quadrature,

$$
\chi_{n,d}(q_1,\ldots,q_d)
=
\prod_{\ell=1}^{d}m_n(q_\ell),
\qquad
m_n(q)=\sum_{r=1}^{n}a_r\cos(qz_r).
\tag{13}
$$

An axial mode requires only one negative one-dimensional factor, so every negative lobe of $m_n$ supplies an unstable direction in every dimension.

## 5. Why Gauss–Hermite parity matters

Let

$$
\mu_{2j}^{Q_n}=\sum_{r=1}^{n}a_rz_r^{2j}
\quad\text{and}\quad
\mu_{2j}=\mathbb E[Z^{2j}],\quad Z\sim N(0,1).
$$

An $n$-node Gauss–Hermite rule is exact through degree $2n-1$. Expanding its characteristic function around zero therefore gives

$$
m_n(q)-e^{-q^2/2}
=
\frac{(-1)^n}{(2n)!}
\left(\mu_{2n}^{Q_n}-\mu_{2n}\right)q^{2n}
+O(q^{2n+2}).
\tag{14}
$$

Gaussian quadrature underestimates the first missed even moment, so

$$
\mu_{2n}^{Q_n}-\mu_{2n}<0.
$$

Consequently, an even-order rule first departs below the exact positive multiplier, while an odd-order rule first departs above it. This is the analytic origin of the even–odd split. The zero node helps odd rules by contributing a positive constant term to $m_n$, but equation (14), not node presence by itself, identifies the parity-dependent direction of the quadrature error.

The following values were computed directly from the same standardized Hermite nodes used by `GaussHermiteIntegrator`. Here $q_0$ is the first positive zero of $m_n$, and

$$
G_n
=
\max_{q:m_n(q)<0}
q^2e^{-q^2/2}\bigl[-m_n(q)\bigr]
\tag{15}
$$

is the peak dimensionless local anti-diffusive gain. The corresponding one-dimensional growth rate is $G_n/\tau$.

| order $n$ | one-dimensional origin weight | first negative crossing $q_0$ | $G_n$ | $q$ at $G_n$ |
|---:|---:|---:|---:|---:|
| 1 | 1.000000 | none | 0 | none |
| 2 | 0 | 1.57080 | $2.53485\times10^{-1}$ | 2.21965 |
| 3 | 0.666667 | none | 0 | none |
| 4 | 0 | 2.16175 | $5.52004\times10^{-2}$ | 2.73750 |
| 5 | 0.533333 | none | 0 | none |
| 6 | 0 | 2.62550 | $9.19115\times10^{-3}$ | 3.17310 |
| 7 | 0.457143 | 19.08035 | $6.49\times10^{-80}$ | 19.12665 |
| 8 | 0 | 3.01945 | $1.36339\times10^{-3}$ | 3.55545 |
| 9 | 0.406349 | 15.49700 | $2.24\times10^{-53}$ | 15.55605 |
| 10 | 0 | 3.36785 | $1.89516\times10^{-4}$ | 3.90095 |
| 11 | 0.369408 | 17.11130 | $5.88\times10^{-65}$ | 17.16880 |
| 12 | 0 | 3.68360 | $2.52700\times10^{-5}$ | 4.21930 |

Orders 7, 9, and 11 eventually have negative characteristic values because their center weight is below one half. Those negative lobes occur so far into the Gaussian-damped region that their gains are negligible. This is another reason not to state the result as “a center node guarantees stability.” Practical stability depends on the location and depth of the lobe after inner smoothing.

The gain drops by factors of approximately 4.6, 6.0, and 6.7 from orders 2 to 4, 4 to 6, and 6 to 8. This predicts collapse at progressively longer flow times but does not predict immunity at high even order.

## 6. Why the instability occupies an intermediate scale window

Let $a$ denote a representative particle spacing. A particle cloud cannot robustly represent wavelengths much shorter than $2a$, so a useful order-of-magnitude cutoff is

$$
k_{\max}\sim\frac{\pi}{a}.
$$

When $\tau$ is small relative to the target scale, the negative band is accessible only if

$$
\frac{\pi\sqrt{\tau}}{a}\gtrsim q_0.
\tag{16}
$$

This explains the lower edge. Sending $\tau$ to zero shrinks every physical node displacement and moves the particle-resolved spectrum to $q<q_0$, where even Gauss–Hermite multipliers are positive.

The upper edge is more than a finite-support heuristic. For a Gaussian target $\pi=N(0,C)$, equation (6) can be evaluated exactly for $f(x)=e^{ik\cdot x}$. If

$$
A_C=C(C+\tau I)^{-1},
\qquad
S_C=\tau C(C+\tau I)^{-1},
$$

then

$$
u_1(y)
=
-ik\,
\exp\!\left(-\frac12 k^\mathsf{T}S_Ck\right)
\exp\!\left(i k^\mathsf{T}A_Cy\right).
\tag{17}
$$

The outer quadrature therefore sees the effective argument

$$
q_{\mathrm{eff}}
=
\sqrt{\tau}\,A_C^\mathsf{T}k
\tag{18}
$$

and the inner field is attenuated by the first exponential in (17). In the isotropic case $C=s^2I$,

$$
\lVert q_{\mathrm{eff}}\rVert
=
\frac{s^2\sqrt{\tau}}{s^2+\tau}\lVert k\rVert,
\qquad
S_C=\frac{\tau s^2}{s^2+\tau}I.
\tag{19}
$$

For $\tau\ll s^2$, equations (17)–(19) reduce to the local calculation. For $\tau\gg s^2$, $q_{\mathrm{eff}}\to0$, while the high-frequency perturbation is smoothed at the target scale. Thus very wide mollifiers also remove the active negative band. The lower and upper mechanisms together produce a window rather than a one-sided epsilon threshold.

## 7. Direct single-mode test of the implementation

The strongest test of equation (11) used the repository’s unmodified `MollMetric.vector_field`, not a separate Fourier solver. A deterministic float64 cloud of $N=1200$ particles represented

$$
\rho(x)=\frac1L\left[1+0.08\cos(kx)\right],
\qquad L=20\pi,
$$

through inverse-CDF quantiles. A zero-gradient target isolated the entropic term. The field was fit in the interior to

$$
v(x)=B\sin(kx)+c_1\cos(kx)+c_2x+c_3.
$$

Equation (10) predicts

$$
B_{\mathrm{pred}}
=
0.08\,k\,e^{-k^2/2}m_n(k)
$$

for $\tau=1$. Negative $B$ means $\dot A=-kB>0$, so the imposed density wave grows.

Across orders 1 through 8 and

$$
k\in\{1.0,1.8,2.3,2.5,2.8,3.1,3.4,3.7\},
$$

all 64 measured signs agreed with the prediction and the fitted amplitudes agreed within 2.6%. Selected sign-changing cases are shown below.

| order | $k$ | measured $B$ | predicted $B$ | interpretation |
|---:|---:|---:|---:|---|
| 2 | 1.8 | $-6.4615\times10^{-3}$ | $-6.4747\times10^{-3}$ | anti-diffusive |
| 3 | 1.8 | $+9.4874\times10^{-3}$ | $+9.5019\times10^{-3}$ | diffusive |
| 4 | 2.3 | $-8.7136\times10^{-4}$ | $-8.7366\times10^{-4}$ | anti-diffusive |
| 5 | 2.3 | $+1.4473\times10^{-3}$ | $+1.4488\times10^{-3}$ | diffusive |
| 6 | 2.8 | $-1.5636\times10^{-4}$ | $-1.5721\times10^{-4}$ | anti-diffusive |
| 7 | 2.8 | $+1.6168\times10^{-4}$ | $+1.6119\times10^{-4}$ | diffusive |
| 8 | 3.1 | $-1.1901\times10^{-5}$ | $-1.2205\times10^{-5}$ | anti-diffusive |

The predicted negative signs were also resolved for orders 10 and 12 at $k=3.90095$ and $4.21930$. Their amplitudes were small enough that finite-particle error prevented the same percent-level comparison, but the direction of growth still matched.

## 8. Nonlinear pole formation from an equilibrium cloud

The principal nonlinear test started with the same seed-zero sample of $N=256$ particles drawn from the target $N(0,10I_2)$. Thus transport from a lognormal initial condition was removed as a confound. Unless stated otherwise, $\tau=1$, $h=1$, and calculations used the repository’s normal float32 path. The initial median nearest-neighbor distance was 0.33760.

| rule | flow time | median nearest-neighbor distance | fraction below $10^{-3}$ | fraction below $0.05$ |
|---|---:|---:|---:|---:|
| GH 2 | 50 | $4.41\times10^{-4}$ | 0.551 | 0.852 |
| GH 2 | 100 | $7.15\times10^{-7}$ | 0.832 | 0.918 |
| GH 4 | 200 | $5.30\times10^{-3}$ | 0.285 | 0.777 |
| GH 4 | 400 | $2.19\times10^{-5}$ | 0.738 | 0.883 |
| GH 6 | 1000 | $4.74\times10^{-2}$ | 0.082 | 0.520 |
| GH 6 | 2500 | $4.95\times10^{-4}$ | 0.531 | 0.820 |
| GH 8 | 2000 | $2.46\times10^{-1}$ | 0.063 | 0.109 |
| GH 8 | 6000 | $4.69\times10^{-2}$ | 0.133 | 0.504 |
| GH 8 | 9000 | $1.21\times10^{-2}$ | 0.215 | 0.660 |
| GH 3 | 600 | $4.57\times10^{-1}$ | 0 | 0.031 |
| GH 5 | 800 | $4.13\times10^{-1}$ | 0 | 0.023 |
| GH 7 | 600 | $3.75\times10^{-1}$ | 0 | 0.039 |

The progressively slower collapse follows the ordering of $G_n$. Order 8 did not merely drift to a different dispersed equilibrium: after a short increase to 0.356 at time 500, its median spacing decreased monotonically to 0.012 at time 9000.

The same transport-then-collapse sequence was independently reproduced from a lognormal initial cloud. For GH 2, the median spacing went from 0.0976 initially to 0.307 at time 10 while the covariance expanded toward the target, then fell to 0.158 at time 20, $2.19\times10^{-3}$ at time 40, and $2.67\times10^{-7}$ at time 100. GH 3 reached a median spacing near 0.44 and remained dispersed.

The pole state is microscopically wrong but macroscopically plausible. In the equilibrium-start GH 2 run at time 100, 83% of particles had a neighbor within $10^{-3}$, yet the covariance eigenvalues were still approximately 10.9 and 11.6 around the target value 10. This explains why the cloud first appears to fill the correct target region and why a global metric can understate the structural failure.

## 9. Causal controls: origin node versus spectral margin

### 9.1 A degree-five rule with no origin

Choose symmetric one-dimensional nodes

$$
z\in\{-b,-a,a,b\},\qquad a=0.1,
$$

with

$$
b^2=\frac{3-a^2}{1-a^2}
\quad\text{and}\quad
p=\frac{b^2-1}{b^2-a^2}.
$$

Give total weight $p$ to the pair $\{-a,a\}$ and $1-p$ to $\{-b,b\}$. Numerically,

$$
b=1.73787284,\qquad p=0.67111842.
$$

This rule has no origin node and exactly matches Gaussian moments through degree five:

$$
\sum_r a_rz_r^j=\mathbb E[Z^j],
\qquad 0\le j\le5.
$$

It therefore has the same polynomial exactness degree as three-node Gauss–Hermite. Its first negative multiplier occurs only at $q=12.19775$, with Gaussian-damped peak gain $9.84\times10^{-33}$.

In two-dimensional tensor form, this no-center rule and standard GH 3 were run from the same target sample through time 3000. Their final median spacings were 0.41682 and 0.41874, and their covariance eigenvalues agreed to about $2\times10^{-4}$. Both remained dispersed. An origin node is therefore not necessary for stability.

### 9.2 Rules with an origin but weak spectral margin

Consider the normalized, variance-matched family

$$
z\in\left\{-\frac1{\sqrt{1-c}},0,
+\frac1{\sqrt{1-c}}\right\},
\qquad
a=\left(\frac{1-c}{2},c,\frac{1-c}{2}\right).
$$

Its characteristic function is

$$
m_c(q)
=
c+(1-c)\cos\!\left(\frac{q}{\sqrt{1-c}}\right).
\tag{20}
$$

Every member with $c>0$ contains an origin node. Nevertheless, $m_c$ is negative for $c<1/2$, touches zero for $c=1/2$, and has strict lower bound $2c-1$ for $c>1/2$.

| center weight $c$ | minimum spectral margin | flow time | final median spacing | fraction below $10^{-3}$ |
|---:|---:|---:|---:|---:|
| 0.10 | $-0.80$ | 75 | $1.80\times10^{-5}$ | 0.750 |
| 0.30 | $-0.40$ | 150 | 0 | 0.875 |
| 0.49 | $-0.02$ | 1500 | $4.32\times10^{-5}$ | 0.633 |
| 0.50 | 0 | 3000 | $5.30\times10^{-4}$ | 0.547 |
| 0.51 | $+0.02$ | 3000 | $9.80\times10^{-3}$ | 0.348 |
| 0.60 | $+0.20$ | 3000 | $3.65\times10^{-1}$ | 0.031 |

The $c=0.50$ result disproves the intermediate hypothesis that nonnegativity alone is sufficient. A zero multiplier removes leading-order diffusion at an active wavelength, allowing finite-particle, target-variation, and nonlinear terms to dominate. A very small positive margin delays but does not fully prevent localized clumping over the tested horizon. A healthy positive margin keeps the cloud dispersed.

The surviving statement is therefore a coercivity statement. Negative values create a provable linear anti-diffusive mode. Near-zero values erase the restoring force and permit slower secondary effects. Stability requires a positive margin large enough to dominate the finite-particle and nonlocal remainder on all dynamically accessible wavelengths.

## 10. Edge-case and alternative-cause tests

### 10.1 Step size and precision

GH 2 was run to the same flow time 100 with $h=1$, $0.25$, and $0.05$. Final median spacings were $5.18\times10^{-6}$, $4.89\times10^{-6}$, and $1.15\times10^{-5}$, with 80%, 81%, and 80% of particles below $10^{-3}$. Reducing the Euler step by a factor of 20 did not move the collapse in flow time.

The $h=0.25$ run was repeated in float64. It collapsed at least as strongly, with 89% of particles below $10^{-3}$. The phenomenon is neither an explicit-Euler instability nor float32 coincidence noise.

### 10.2 Seeds, dimension, and scale covariance

Across seeds 0 through 4, GH 2 placed between 70% and 90% of particles below $10^{-3}$ by time 100. GH 3 placed none below that threshold over the same horizon.

The parity split was reproduced in dimensions one, two, and three. Absolute nearest-neighbor thresholds are not comparable across dimensions, but the even rules collapsed the median spacing toward zero while the odd rules preserved or increased it.

The equations predict scale covariance. Scaling target covariance $C$, mollifier variance $\tau$, flow time, and step size together by factors of 10 should preserve normalized trajectories. Tests at

$$
(C,\tau,h,T)
\in
\{(1,0.1,0.025,10),
(10,1,0.25,100),
(100,10,2.5,1000)\}
$$

gave GH 2 final median spacings divided by $\sqrt C$ of

$$
1.23\times10^{-7},\quad
1.51\times10^{-7},\quad
1.35\times10^{-7}.
$$

GH 3 gave 0.138636, 0.138639, and 0.138637. This close invariance supports a geometric scale mechanism rather than a special absolute epsilon value.

### 10.3 Mollifier window

For the $N=256$, $C=10I_2$ target sample, GH 2 was swept over $\tau$ with

$$
h=\min(0.25,\tau/4),
\qquad
T=100\tau.
$$

Keeping $h/\tau\le1/4$ prevents small-$\tau$ stiffness from becoming an Euler confound, while equal $T/\tau$ compensates for the leading $1/\tau$ spectral rate.

| $\tau$ | $\sqrt{\tau}/a_{\mathrm{initial}}$ | final median spacing | fraction below $10^{-3}$ | outcome |
|---:|---:|---:|---:|---|
| 0.02 | 0.418 | 0.559 | 0 | dispersed |
| 0.05 | 0.661 | 0.653 | 0.055 | lower-edge mixed behavior |
| 0.10 | 0.934 | 0.0356 | 0.449 | collapsing |
| 0.20 | 1.321 | $2.20\times10^{-6}$ | 0.645 | collapsed |
| 1.00 | 2.955 | $1.26\times10^{-7}$ | 0.863 | collapsed |
| 4.00 | 5.909 | $5.11\times10^{-4}$ | 0.574 | collapsed |
| 10.0 | 9.343 | 0.308 | 0 | dispersed |
| 20.0 | 13.213 | 0.333 | 0 | dispersed |

The small-$\tau$ transition agrees with the resolution condition (16). The large-$\tau$ recovery agrees with the Gaussian conditional-smoothing calculation (17)–(19).

### 10.4 Randomized outer rules

At matched small sample counts, fresh Monte Carlo and advancing scrambled Sobol rules remained dispersed through time 200. Their final median spacings were 0.416 and 0.378. The Monte Carlo implementation draws independent nodes per particle. The Sobol engine is scrambled once and advances to a fresh shared batch at each step; it is not re-scrambled every step.

For an i.i.d. Gaussian node,

$$
\mathbb E[\cos(q\cdot Z)]
=
e^{-\lVert q\rVert^2/2}>0.
$$

Fresh errors therefore do not repeatedly amplify one configuration-locked mode. Randomization is not required for stability, as the fixed GH 3 and degree-five no-center controls show, but it prevents a fixed negative multiplier from compounding coherently.

### 10.5 Isolated-pair force

Two isolated particles were scanned over separations $10^{-3}$ to $10$, dimensions one and two, $\tau\in\{0.1,1,10\}$, and GH orders 1 through 8. With zero target gradient, the radial relative velocity was never attractive beyond float64 roundoff. With the $N(0,10I)$ target included, the near-coincident relative derivative also remained repulsive and nearly independent of order.

The poles are not generated by a pairwise attraction. They require a many-particle density mode. Once two particles become exactly coincident under a shared-node deterministic rule, their future query points and velocities are identical, so coincidence is an invariant state. This makes the final poles absorbing even though an isolated near-coincident pair is locally repelled before exact equality.

## 11. What the existing benchmark can and cannot reveal

The useful pieces of `benchmark_gh_quadrature.py` compare frozen fields or short particle-flow field histories with a high-order reference. A 20-step, $h=0.1$, target-sample test with a 15-node reference produced the following global relative trajectory errors:

| order | global relative trajectory error | long-time nonlinear outcome |
|---:|---:|---|
| 2 | 0.3302 | fast collapse |
| 3 | 0.1297 | dispersed |
| 4 | 0.0624 | collapse |
| 5 | 0.0306 | dispersed |
| 6 | 0.0157 | slow collapse |
| 7 | 0.0105 | dispersed |
| 8 | 0.00658 | very slow collapse |
| 9 | 0.00539 | dispersed over the tested horizon |

The norm error decreases with order, including along the unstable even subsequence. Order 8 looks accurate over 20 small steps but still develops poles over thousands of flow-time units. A global field norm is dominated by low frequencies and cannot certify the sign of a small high-frequency component.

The benchmark’s current `query_points` field is constructed but not used by the comparison routines; all tested fields are evaluated at particle positions. A spectral perturbation test such as Section 7 would exercise the off-particle outer field much more directly.

The benchmark main should not be used unchanged for this investigation on a workstation. With $N=1000$, $d=2$, 10 steps, a 35-by-35 reference, candidate orders 1 through 15, and two step sizes, it requests approximately

$$
2\left[10(35^2)+10\sum_{n=1}^{15}n^2\right]N^2
=
4.93\times10^{10}
$$

particle-pair distance evaluations. That is unnecessary for detecting the instability and risks an hours-long run despite modest peak memory.

A stability-oriented benchmark should report $q_0$, the damped gain $G_n$, a single-mode growth measurement, and a nearest-neighbor statistic from an equilibrium-start flow. A high-order reference norm remains useful for ordinary accuracy, but it answers a different question.

## 12. Final hypothesis

The hypothesis that could not be disproved is the following.

For a finite `MollMetric` cloud, the entropic part of the exact mollified flow supplies positive spectral dissipation. A fixed outer quadrature replaces the Gaussian dissipation multiplier by its discrete characteristic function. Even-order tensor Gauss–Hermite rules have a parity-induced negative lobe at particle-resolved, only moderately damped frequencies. This reverses the leading local diffusion for those density modes. Because the same nodes are shared across particles and reused across time, the mode grows coherently. Nonlinearity transfers that growth into progressively shorter-scale density excesses, and exact coincidences become invariant shared-node clusters: the observed poles.

The instability appears only when the cloud resolves the negative band and the mollifier does not smooth it away. This gives the observed intermediate window in particle spacing, mollifier variance, and target scale. Higher even orders move the first negative lobe outward and reduce its Gaussian-damped gain, so they collapse more slowly rather than becoming categorically safe.

Odd-order rules are stable in the tested regime because their transfer functions retain a substantial positive margin throughout the dynamically active band, not because evaluation at $z=0$ is intrinsically required. An origin node often creates that margin, which explains the empirical parity correlation, but moment-matched controls prove that origin presence is neither necessary nor sufficient.

The practical implication is that `AutoIntegrator` should not select a fixed even-order Gauss–Hermite outer rule merely because its global quadrature error is small. Rounding to a suitably checked odd order or using a fresh randomized rule avoids the measured anti-diffusive lobe. A more general safety criterion is to certify a positive, nontrivial lower bound for the quadrature characteristic function over the cloud’s active dimensionless frequency band.

## 13. Resource and reproducibility record

All sampler evaluations used the repository’s `.venv/bin/python` and unmodified files under `Sampling/`. Python bytecode and plotting caches were redirected outside the repository. The largest nonlinear run used $N=256$, $d=2$, and 64 outer nodes. Each inner evaluation formed $256^2$ pair distances, so peak working memory remained far below the machine’s 24 GB limit. The longest single run was GH 8 through 9000 steps and took 145 seconds on the available eight CPU threads. No default benchmark run, high-particle high-order trajectory, or $O(N^2d)$ retained tensor was used.

No source code, benchmark code, configuration, or prior note was changed during the investigation. This report is the only repository file added.
