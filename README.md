<details>
<summary><b>Mathematical details (step-by-step equations)</b></summary>

### 1. Newton–Laplace GP Feasibility Classifier (`_laplace_gpc`)

Given observed inputs $X = \lbrace x_i \rbrace_{i=1}^n \subset [0, 1]^D$ and binary viability labels $c_i = \mathbf{1}[\text{not failed}_i] \in \lbrace 0, 1 \rbrace$, we use an RBF covariance matrix with amplitude $s = 8$ and candidate lengthscales $\ell_c \in \lbrace 0.14, 0.22, 0.36 \rbrace \sqrt{D}$:

```math
K_{ij} = 8 \exp\!\left(-\frac{\|x_i - x_j\|_2^2}{2\ell_c^2}\right) + 10^{-6}\delta_{ij}
```

Following Rasmussen & Williams (Algorithm 3.1), Newton–Raphson iterations (up to 7 steps, tolerance $10^{-4}$) find the mode of the latent vector $f$:

```math
p_i = \sigma(f_i), \qquad W = \mathrm{diag}\!\left(\max(p_i(1 - p_i),\, 10^{-9})\right)
```

```math
B = I + W^{1/2} K W^{1/2} = L L^\top, \qquad b = W f + (c - p)
```

```math
a = b - W^{1/2} B^{-1} W^{1/2} K b, \qquad f \leftarrow K a
```

The lengthscale $\ell_c$ maximizing the Laplace log marginal likelihood is selected:

```math
\log q(c \mid X, \ell_c) = -\frac{1}{2} a^\top f + \sum_{i=1}^{n}\left[c_i \log p_i + (1 - c_i)\log(1 - p_i)\right] - \sum_{i=1}^{n} \log L_{ii}
```

Predictive viability probabilities at query points $x_\star$ use the probit approximation:

```math
\bar{f}_\star = k_\star^\top a, \qquad v = L^{-1} W^{1/2} k_\star, \qquad \sigma_\star^2 = \max\!\left(8 - \|v\|_2^2,\, 0\right)
```

```math
p_{\text{feas}}(x_\star) = \sigma\!\left(\frac{\bar{f}_\star}{\sqrt{1 + \frac{\pi}{8}\sigma_\star^2}}\right)
```

### 2. Matérn-5/2 GP Surrogate with Exact Closed-Form LOO-CV (`_matern_loocv`)

On feasible observations $(X_{\text{ok}}, Y_{\text{ok}})$, each objective column $y_j$ is standardized as $\tilde{y}_j = (y_j - \bar{y}_j) / s_j$. Using the Matérn-5/2 kernel with noise $\sigma_n^2 = 2\times 10^{-3}$:

```math
k(x, x') = \left(1 + r + \frac{r^2}{3}\right) e^{-r}, \qquad r = \frac{\sqrt{5}\,\|x - x'\|_2}{\ell}
```

For each $\ell \in \lbrace 0.12, 0.20, 0.30, 0.45, 0.65 \rbrace \sqrt{D}$, the regularized matrix $K_\ell = K + \sigma_n^2 I$ is factored once and shared across all $M$ objectives. Using the closed-form Leave-One-Out identity (Rasmussen & Williams Eq. 5.12), we pick the $\ell$ minimizing:

```math
\alpha = K_\ell^{-1}\tilde{y}_j, \qquad \mathrm{MSE}_{\text{LOO}}(\ell) = \frac{1}{n_{\text{ok}}}\sum_{i=1}^{n_{\text{ok}}} \left(\frac{\alpha_i}{[K_\ell^{-1}]_{ii}}\right)^2
```

Posterior mean and standard deviation are recovered in original units:

```math
\mu_j(x_\star) = \bar{y}_j + s_j\, k_\star^\top \alpha, \qquad \sigma_j(x_\star) = s_j \sqrt{\max\!\left(1 + \sigma_n^2 - \|L_\ell^{-1} k_\star\|_2^2,\; 10^{-8}\right)}
```

### 3. Exact QMC-Fubini EHVI & Fantasy Batch Selection (`_ehvi`)

Feasible objectives and posterior predictions $(\mu, \sigma)$ are normalized to $[0, 1]^M$ using observed feasible bounds $(y_{\min}, y_{\max})$. From `1024` scrambled Sobol points in $[-0.15, 1.10]^M$, we retain points not dominated by the current Pareto front (subsampled to at most `256` targets $U$).

Under independent Gaussian posteriors across objectives, Fubini's theorem yields the exact expected dominance probability matrix:

```math
P_{k,u} = \mathbb{E}\!\left[\mathbf{1}(Y(x_k) \le u)\right] = \prod_{j=1}^{M} \Phi\!\left(\frac{u_j - \hat{\mu}_{kj}}{\hat{\sigma}_{kj}}\right)
```

With current observed failure fraction $r_f = 1 - \bar{c}$, the adaptive viability penalty and sequential batch score are:

```math
\beta = \begin{cases} 0, & r_f = 0 \\ 2 + 4 r_f, & r_f > 0 \end{cases}, \qquad \mathrm{score}(x_k) = \left(\sum_{u \in U} w_u P_{k,u}\right) \cdot p_{\text{feas}}(x_k)^\beta
```

When $r_f \ge 0.25$, candidates are restricted to $p_{\text{feas}}(x_k) \ge \min(0.65, Q_{70}(p_{\text{feas}}))$ whenever at least $\max(n, 6)$ valid candidates satisfy it. After selecting candidate $j^\star$, uncovered target weights are discounted multiplicatively (probabilistic fantasy update) to spread the batch across the Pareto front:

```math
w_u \leftarrow w_u \cdot (1 - P_{j^\star, u})
```

</details>
