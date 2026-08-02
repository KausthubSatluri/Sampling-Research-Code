# Vector-field closeness metrics

Candidate $u$, reference $v$, both shaped $(\dots, d)$, flattened to $N$ points $u_i, v_i \in \mathbb{R}^d$.

Pointwise error and reference magnitude:

$$e_i = \lVert u_i - v_i \rVert_2, \qquad r_i = \lVert v_i \rVert_2$$

Denominator guard:

$$\tau = \max(\varepsilon_{\mathrm{f64}}, 10^{-12}) \cdot \max\!\big(\operatorname{median}_i r_i,\ 1\big)$$

## Metrics

**absolute_error** (mean absolute)

$$\frac{1}{N}\sum_{i=1}^{N} e_i$$

**relative_error** (global)

$$\frac{\lVert u - v \rVert_F}{\max\!\big(\lVert v \rVert_F,\ \tau\sqrt{N}\big)}, \qquad \lVert x \rVert_F = \Big(\sum_{i}\sum_{k} x_{ik}^2\Big)^{1/2}$$

**median_error**

$$\operatorname{median}_i\, e_i$$

**median_relative_error**

$$\operatorname{median}_i \frac{e_i}{\max(r_i, \tau)}$$

**root_mean_square_error** (over all $Nd$ scalar components)

$$\Big(\frac{1}{Nd}\sum_{i=1}^{N}\sum_{k=1}^{d} (u_{ik}-v_{ik})^2\Big)^{1/2} = \Big(\frac{1}{Nd}\sum_{i=1}^{N} e_i^2\Big)^{1/2}$$

**p95_error**

$$Q_{0.95}\big(\{e_i\}\big)$$

**maximum_error**

$$\max_i e_i$$

**cosine_similarity**

$$\frac{\langle u, v\rangle_F}{\max\!\big(\lVert u \rVert_F \lVert v \rVert_F,\ \tau^2 N\big)}, \qquad \langle u, v\rangle_F = \sum_{i}\sum_{k} u_{ik} v_{ik}$$

**query_count**

$$N$$

## Convergence criterion

Node-count searches stop at the first $n$ with

$$\text{relative\_error}\big(F_n, F_{n-\Delta}\big) \le \theta, \qquad \theta = 10^{-4} \text{ by default}$$
