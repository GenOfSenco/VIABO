# VIABO — Viability-Aware Bayesian Optimizer

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Dependencies](https://img.shields.io/badge/deps-NumPy%20%2B%20SciPy-brightgreen)
![Single File](https://img.shields.io/badge/size-~357%20lines-informational)
![License](https://img.shields.io/badge/license-All%20Rights%20Reserved-red)

[Quick Start](#quick-start) · [API](#api-reference) · [How It Works](#how-viabo-works) · [Benchmarks](#benchmarks) · [Limitations](#limitations--when-not-to-use-viabo) · [Math Details](#mathematical-details) · [Citation](#citation) · [License](#license--copyright)

![VIABO Hero Banner](figures/hero_banner.png)

**VIABO** is a standalone, single-file multi-objective optimizer for **black-box minimization with hidden binary constraints** (`failed ∈ {0, 1}`, `NaN` objectives on failure, no continuous constraint $`g(x)`$) and **small evaluation budgets** ($`N \in \lbrace 40, 80, 120 \rbrace`$).

* **Pure `NumPy` + `SciPy`** — zero ML framework dependencies (no `scikit-learn`, `PyTorch`, `BoTorch`, `GPyTorch`, `pymoo`, `hebo`, or GPU required).
* **Compact single file** — `viabo.py` (~357 lines, drop directly into any project).
* **Fast** — **~0.37–0.48 s** wall-clock algorithm time per full run (`N=80, b=4`) on CPU.
* **Verified parity** — `0.000e+00` bit-for-bit match against the full development build and original trust-region backbone.

---

## Summary Results (43 Full-Baseline Runs, 22 Tasks)

Combined across two matched evaluations against full-setting BoTorch `qLogNEHVI` (ARD `ModelListGP` + continuous L-BFGS-B `optimize_acqf` + fitted ARD GPC) and `HEBO` (`GeneralBO`, `evo_pop=48, evo_iters=20` + fitted ARD GPC):

| # | Method | Dependencies | Mean `feasHV` (43) | `fail` | Mean `sec` | Speedup | Errors |
|---:|---|---|---:|---:|---:|---:|---:|
| **1** | **VIABO** | **NumPy + SciPy** | **1.2183** | 0.317 | **0.43 s** | **1×** | **0** |
| 2 | `qLogNEHVI-ARD` | PyTorch + BoTorch + sklearn | 1.1821 | 0.360 | 109.39 s | 254× slower | 1 |
| 3 | `HEBO-Full` | hebo + GPy + sklearn | 1.1322 | 0.307 | 26.78 s | 62× slower | 0 |

![VIABO — Quality vs. Speed Pareto Frontier](figures/speed_vs_quality.png)

> **Scope:** VIABO is not claimed to be universally optimal across all optimization domains. Within its target niche (*continuous, small-budget, multi-objective black-box problems with hidden binary failures*), it matches BoTorch `qLogNEHVI` (**~250× faster, 0 errors vs 1**) and statistically outperforms full `HEBO` on blind out-of-sample tasks (**`p = 0.037`, ~49× faster**).

---

## Quick Start

Install the only two dependencies:

```bash
pip install numpy scipy
```

Place `viabo.py` in your project directory and run:

### Option A — One-line `optimize(...)`

```python
import numpy as np
from viabo import optimize

def evaluate(X):
    f1 = (X[:, 0] - 0.5) ** 2 + (X[:, 1] - 0.5) ** 2
    f2 = (X[:, 0] - 1.5) ** 2 + (X[:, 1] + 0.5) ** 2
    failed = ((X[:, 0] - 0.8) ** 2 + (X[:, 1] - 0.1) ** 2) > 1.2
    Y = np.column_stack([f1, f2])
    Y[failed] = np.nan
    return Y, failed

res = optimize(evaluate, bounds=[[-2.0, 3.0], [-2.0, 3.0]], n_evals=80, batch_size=4, seed=0)
print(res["pareto_X"], res["pareto_Y"], f"fail_rate={res['fail_rate']:.2f}")
```

### Option B — `ask` / `tell` Loop

```python
from viabo import VIABO

opt = VIABO(dim=2, n_obj=2, bounds=[[-2.0, 3.0], [-2.0, 3.0]], seed=0)
opt.tell(x_init, y_init, failed_init)  # failed=None auto-detects NaN/Inf rows

for _ in range(18):
    x_next = opt.ask(4)
    y_next, fail_next = evaluate(x_next)
    opt.tell(x_next, y_next, fail_next)

pareto_X, pareto_Y = opt.pareto_front()
```

> **Note:** VIABO **minimizes** all objectives. To maximize a metric (e.g., accuracy or Sharpe ratio), pass its negated value (`-score`). Use `batch_eval=False` in `optimize(...)` if your function accepts a single point `x` of shape `(D,)`.

Built-in self-test:

```bash
python -W error viabo.py
# VIABO OK | N=80 | pareto=43 | fail=0.24 | time=...
```

---

## API Reference

| Symbol | Signature / Returns |
|---|---|
| `VIABO` | `VIABO(dim, n_obj, bounds, seed=0, weights=None)` — `bounds` has shape `(dim, 2)` with `hi > lo` |
| `opt.ask` | `ask(n=4) -> np.ndarray` of shape `(n, dim)` in original `bounds` |
| `opt.tell` | `tell(x, y, failed=None)` — `failed=None` treats any non-finite objective row as failed |
| `opt.pareto_front` | `pareto_front() -> (pareto_X, pareto_Y)` of all feasible non-dominated points seen |
| `optimize` | `optimize(func, bounds, n_evals=80, batch_size=4, n_init=8, seed=0, n_obj=None, batch_eval=True) -> dict` with keys `X`, `Y`, `failed`, `pareto_X`, `pareto_Y`, `fail_rate`, `optimizer` |
| `pareto_mask` | `pareto_mask(y) -> np.ndarray[bool]` — non-dominated mask for minimization |

---

## How VIABO Works

All coordinates are mapped internally to `[0, 1]^D`, and feasible objectives are normalized to `[0, 1]^M` before acquisition scoring. No pretrained weights or offline datasets are used — both lightweight GP models are fit from scratch on the current run's observations in milliseconds.

1. **Adaptive Trust-Region Generator (`_Region`)** — Zero-order trust-region search with phase-aware step modulation, rolling momentum subspace guidance, periodic Augmented-Tchebycheff weight switching, and soft KNN feasibility nudging. When feasible points are extremely rare (`n_ok < 6` or `feasible_rate < 0.08`), VIABO returns pure trust-region proposals without surrogate interference.
2. **Candidate Pool** — Combines generator proposals with local Gaussian perturbations around them (`std ∈ {0.05, 0.12}`), perturbations around the current Pareto front (`std = 0.08`), and an adaptive scrambled Sobol slice (`512` if `fail_rate < 0.05`, `256` if `< 0.30`, else `128`).
3. **Online Feasibility Classifier (`_laplace_gpc`)** — Pure NumPy Newton–Laplace GP classifier trained **solely on binary `failed ∈ {0, 1}` labels** with LML lengthscale selection over `{0.14, 0.22, 0.36} · √D`.
4. **Online Objective Surrogate (`_matern_loocv`)** — Per-objective Matérn-5/2 GP (`noise = 2e-3`) solved via Cholesky with **exact closed-form Leave-One-Out CV** lengthscale selection over `{0.12, 0.20, 0.30, 0.45, 0.65} · √D`.
5. **Exact QMC-Fubini EHVI + Fantasy Batch (`_ehvi`)** — Computes exact expected hypervolume improvement over uncovered scrambled Sobol targets, weights by an adaptive viability exponent, applies a soft safety floor at high failure rates, and greedily selects diverse batches via probabilistic fantasy discounting.

*(Full step-by-step derivations are in [Mathematical Details](#mathematical-details) below.)*

---

## Benchmarks

### Protocol
* **Zero leakage:** Optimizers observe only unit-space coordinates, binary `failed` flags, and `NaN` objectives on failed evaluations.
* **Calibration:** Fixed independent sample (`2048` points, `1%–99%` quantiles of feasible points); `ref_point = [1.2] * M` in calibrated space.
* **Primary metric:** `feasHV = HV × (1 - fail)` (`fail = 1 - mean(feasible)`).
* **Pairing:** Identical scrambled `Sobol(seed)` initial design (`min(8, N)`) and evaluation RNG (`seed + 5678`) across all methods. Timings measure wall-clock optimizer time only (`init + ask + tell`), excluding objective evaluation.
* **Hardware & rival libraries:** Windows 11, Intel Core i7-13620H, 16 GB RAM, Python 3.11. `viabo.py` uses only `NumPy` + `SciPy` (`scipy=1.16.2`); competing baselines and metrics used `torch=2.5.1+cu121`, `gpytorch=1.15.2`, `botorch=0.18.1`, `hebo=0.3.6`, `pymoo=0.6.2`, `scikit-learn=1.7.2`.

> **Baselines:**
> * `qLogNEHVI-ARD` — BoTorch `ModelListGP` (ARD Matérn-5/2, full MLL) + continuous L-BFGS-B `optimize_acqf(sequential=True)` + fitted ARD `GaussianProcessClassifier` (`qLogNEHVI + 2·log(p_feas_ARD)` with `p ≥ 0.5` gate; unconstrained runs use pure continuous `optimize_acqf`).
> * `HEBO-Full` — `hebo.GeneralBO(model_name="multi_task", evo_pop=48, evo_iters=20)` + fitted ARD `GaussianProcessClassifier`.
> * `MORBO-3TR` — custom 3-parallel-trust-region ARD GP + Thompson Sampling adapter (not Meta's official BoTorch `MORBO` implementation).

> **Provenance note:** In raw internal benchmark logs, VIABO was recorded under its development key `PAZO_v12_PureNumPy_EHVI` (unrelated to the 2025 LLM `PaZO` papers). The only change between those logged runs and the final `viabo.py` is switching Sobol sample sizes to powers of two (`random_base2`) to satisfy SciPy balance properties. Spot-checks on 5 tasks confirmed parity (`s096`: `2.424/0.11` exact, `s055`: `1.088` vs `1.051`, `dtlz2`: `1.558` vs `1.523`, `materials`: `2.009/fail=0.12` vs `2.033/fail=0.18`, `osy`: `0.537` vs `0.562`).

### 1. Blind Out-of-Sample Evaluation (10 Unseen Tasks, Seeds `200, 201`, `N=80, b=4`)

VIABO was **frozen** prior to running these unseen tasks (`19/20` fully matched configs; `qLogNEHVI-ARD` errored on 1 run):

| Method | `avgRank` | `ALL` `feasHV` | `CONSTR (8)` | `UNCON (2)` | `fail` | Mean `sec` | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| **VIABO** | 1.84 | **1.4042** | **1.3686** | **1.5378** | **0.177** | **0.37 s** | **0** |
| `qLogNEHVI-ARD` | **1.68** | 1.3773 | 1.3569 | 1.4539 | 0.202 | 101.77 s | 1 |
| `HEBO-Full` | 2.47 | 1.2430 | 1.1908 | 1.4388 | 0.203 | 18.34 s | 0 |

**Head-to-head (task-level paired bootstrap 95% CI & two-sided Wilcoxon signed-rank across 10 tasks):**
* vs **`HEBO-Full`**: `Δ = +0.2171`, 95% CI `[+0.0461, +0.4870]`, **`p = 0.0371`**, `W/T/L = 13/0/6`, **`49.2×` faster** *(task-level mean weights each task equally; unweighted 19-config difference is `1.4042 − 1.2430 = +0.1612`)*
* vs **`qLogNEHVI-ARD`**: `Δ = +0.0254`, 95% CI `[-0.0233, +0.0793]`, `p = 1.0000`, `W/T/L = 9/0/10`, **`273.0×` faster**

| Task | Regime | **VIABO** | `HEBO-Full` | `qLogNEHVI-ARD` |
|---|---|---:|---:|---:|
| `engineering/srn` | constrained | **0.926** | 0.745 | 0.925 |
| `engineering/tnk` | constrained | **0.173** | 0.003 | 0.003 |
| `engineering/bnh` | constrained | 1.216 | 1.158 | **1.224** |
| `engineering/cantilever` | constrained | 1.288 | 1.352 | **1.359** |
| `stress/s071` | `D=5, M=4, pf=0.70, 10% label noise, aniso` | 1.260 | **1.285** | 1.169 |
| `stress/s082` | `D=10, M=3, pf=0.70, perturbed ball, iso` | 1.933 | 1.624 | **1.988** |
| `stress/s101` | `D=20, M=3, pf=0.15, islands, aniso` | 1.570 | 1.502 | **1.606** |
| `stress/s096` | `D=30, M=4, pf=0.45, ellipsoid, iso` | 3.800 | 2.521 | **3.803** |
| `unconstrained/branin_currin` | unconstrained | 1.551 | 1.554 | **1.556** |
| `unconstrained/dtlz2` | unconstrained | **1.525** | 1.324 | 1.352 |

![Blind Out-of-Sample Evaluation — Per-Task Results](figures/blind_per_task.png)

### 2. Full-Baseline Evaluation — Suite A (`24/24` Matched, 12 Tasks, Seeds `100, 101`, `N=80, b=4`)

| # | Method | `avgRank` | `ALL (12)` | `CONSTR (10)` | `UNCON (2)` | `fail` | Mean `sec` |
|---:|---|---:|---:|---:|---:|---:|---:|
| **1** | **VIABO** *(pure NumPy + SciPy)* | **3.92** | **1.0712** | **0.9383** | 1.7357 | 0.428 | **0.48 s** |
| 2 | `VIABO-ARD` *(BoTorch ARD GP)* | 4.12 | 1.0232 | 0.8689 | 1.7946 | 0.431 | 6.29 s |
| 3 | `HEBO-Full` *(48/20 + ARD GPC)* | 4.21 | 1.0444 | 0.8726 | 1.9033 | **0.389** | 33.47 s |
| 4 | `VIABO-Sklearn` *(sklearn GP + ARD GPC)* | 4.33 | **1.0726** | 0.9297 | 1.7866 | 0.456 | 1.80 s |
| 5 | `qLogNEHVI-ARD` *(ARD + `optimize_acqf`)* | 4.58 | 1.0275 | 0.7991 | **2.1696** | 0.485 | 115.42 s |
| 6 | `VIABO-Tcheb` *(MC-Tchebycheff, pure NumPy)* | 4.75 | 0.9395 | 0.8205 | 1.5343 | 0.417 | 0.40 s |
| 7 | `VIABO-Tcheb` *(MC-Tchebycheff, sklearn)* | 4.79 | 0.9963 | 0.8756 | 1.5997 | 0.422 | 0.42 s |
| 8 | `MORBO-3TR` *(custom 3-TR ARD adapter)* | 5.29 | 0.9039 | 0.7411 | 1.7179 | 0.528 | 18.66 s |

![Full-Baseline Evaluation — Quality & Runtime](figures/suite_comparison.png)

*(Note: Fitting a low-noise continuous `SingleTaskGP` directly to binary `{-1, +1}` labels inside BoTorch `qLogNEHVI` degraded feasibility calibration on `materials` (`feasHV=0.566, fail=0.588`); replacing it with a fitted ARD `GaussianProcessClassifier` restored strong constraint handling.)*

### 3. Broader 5-Suite Context (`5,394 / 5,400` Runs + 25-Task Hold-Out of Predecessor)

Prior to introducing QMC-Fubini EHVI, the predecessor (`sklearn` `PoV` + Matérn-5/2 + MC-Tchebycheff EIC) was evaluated across **34 tasks (`270` configs, `N ∈ {40, 80, 120}`)** and **25 blind hold-out tasks (`100/100` configs, `N ∈ {40, 100}`)**:
* **34-task main benchmark (tie-aware `avgRank`, 25 full-coverage methods):** `#1` predecessor (`8.27`, `0.489 s`) vs `HEBO-PoV` (`10.32`, `13.12 s`, `p = 0.0131`), `TuRBO-PoV` (`11.36`, `1.41 s`, `p = 0.0005`), `NSGA2-PoV` (`p = 0.0012`), `SCBO-MO-PoV` (`p = 0.0021`), and pure trust-region backbone (`p = 0.0065`). Against `qLogNEHVI-PoV` (`266/270` common configs): `Δ = +0.0046`, `p = 0.8240` (`24×` faster, 0 timeouts vs 4).
* **25-task blind hold-out:** `#1` predecessor (`avgRank=2.63, mean_feasHV=0.8579, 0.40 s`) vs `HEBO-PoV` (`2.93, 0.7205, 28.89 s`), `qLogNEHVI-PoV` (`2.94, 0.7749, 21.15 s`), trust-region backbone (`3.15, 0.7217, 0.10 s`), and `TuRBO-PoV` (`3.35, 0.6981, 2.66 s`).

---

## Limitations & When Not to Use VIABO

* **Tested scope:** continuous box-bounded spaces (`D = 2..30`), `M = 2..4` objectives, small budgets (`N = 40..120`), batch size `b = 4`, binary hidden failures.
* **Not yet tested:** categorical/discrete parameters (prefer `Optuna`, `SMAC3`, or `HEBO`), noisy stochastic *objectives*, very large budgets (`N = 500–10,000`, prefer `CMA-ES` / `NSGA-III` / `MORBO`), high dimensions (`D ≥ 100`), multi-fidelity, or real industrial simulations (CAD/CFD/FEA/HPO with OOM).
* **Unconstrained smooth tasks:** BoTorch `qLogNEHVI-ARD` with continuous `optimize_acqf` remained stronger on `zdt3` (`1.849` vs `1.225`) and `vehicle_safety` (`2.491` vs `2.247`).
* **Statistical power:** On the 10-task blind evaluation, VIABO statistically outperformed `HEBO-Full` (`p = 0.0371`) and tied `qLogNEHVI-ARD` by rank (`9W–10L`, `p = 1.0000`) while running `273×` faster. Larger sample sizes (30–50+ tasks × 5–10 seeds) are recommended for formal publication claims.
* **Missing baselines:** Official BoTorch `MORBO`, `SMAC3`, `DGEMO`, `MO-CMA-ES`, and `PFNs4BO`/TabPFN were not benchmarked.
* **Practical caveat for backtesting/HPO:** Strong optimizers overfit single historical windows quickly — always evaluate parameters with strict Walk-Forward / Purged CV.

---

## Mathematical Details

### 1. Newton–Laplace GP Feasibility Classifier (`_laplace_gpc`)

Given observed inputs $`X = \lbrace x_i \rbrace_{i=1}^n \subset [0, 1]^D`$ and binary viability labels $`c_i = \mathbf{1}[\text{not failed}_i] \in \lbrace 0, 1 \rbrace`$, we use an RBF covariance matrix with amplitude $`s = 8`$ and candidate lengthscales $`\ell_c \in \lbrace 0.14, 0.22, 0.36 \rbrace \sqrt{D}`$:

```math
K_{ij} = 8 \exp\!\left(-\frac{\|x_i - x_j\|_2^2}{2\ell_c^2}\right) + 10^{-6}\delta_{ij}
```

Following Rasmussen & Williams (Algorithm 3.1), Newton–Raphson iterations (up to 7 steps, tolerance $`10^{-4}`$) find the mode of the latent vector $`f`$:

```math
p_i = \sigma(f_i), \qquad W = \mathrm{diag}\!\left(\max(p_i(1 - p_i),\, 10^{-9})\right)
```

```math
B = I + W^{1/2} K W^{1/2} = L L^\top, \qquad b = W f + (c - p)
```

```math
a = b - W^{1/2} B^{-1} W^{1/2} K b, \qquad f \leftarrow K a
```

The lengthscale $`\ell_c`$ maximizing the Laplace log marginal likelihood is selected:

```math
\log q(c \mid X, \ell_c) = -\frac{1}{2} a^\top f + \sum_{i=1}^{n}\left[c_i \log p_i + (1 - c_i)\log(1 - p_i)\right] - \sum_{i=1}^{n} \log L_{ii}
```

Predictive viability probabilities at query points $`x_\star`$ use the probit approximation:

```math
\bar{f}_\star = k_\star^\top a, \qquad v = L^{-1} W^{1/2} k_\star, \qquad \sigma_\star^2 = \max\!\left(8 - \|v\|_2^2,\, 0\right)
```

```math
p_{\text{feas}}(x_\star) = \sigma\!\left(\frac{\bar{f}_\star}{\sqrt{1 + \frac{\pi}{8}\sigma_\star^2}}\right)
```

### 2. Matérn-5/2 GP Surrogate with Exact Closed-Form LOO-CV (`_matern_loocv`)

On feasible observations $`(X_{\text{ok}}, Y_{\text{ok}})`$, each objective column $`y_j`$ is standardized as $`\tilde{y}_j = (y_j - \bar{y}_j) / s_j`$. Using the Matérn-5/2 kernel with noise $`\sigma_n^2 = 2\times 10^{-3}`$:

```math
k(x, x') = \left(1 + r + \frac{r^2}{3}\right) e^{-r}, \qquad r = \frac{\sqrt{5}\,\|x - x'\|_2}{\ell}
```

For each $`\ell \in \lbrace 0.12, 0.20, 0.30, 0.45, 0.65 \rbrace \sqrt{D}`$, the regularized matrix $`K_\ell = K + \sigma_n^2 I`$ is factored once and shared across all $`M`$ objectives. Using the closed-form Leave-One-Out identity (Rasmussen & Williams Eq. 5.12), we pick the $`\ell`$ minimizing:

```math
\alpha = K_\ell^{-1}\tilde{y}_j, \qquad \mathrm{MSE}_{\text{LOO}}(\ell) = \frac{1}{n_{\text{ok}}}\sum_{i=1}^{n_{\text{ok}}} \left(\frac{\alpha_i}{[K_\ell^{-1}]_{ii}}\right)^2
```

Posterior mean and standard deviation are recovered in original units:

```math
\mu_j(x_\star) = \bar{y}_j + s_j\, k_\star^\top \alpha, \qquad \sigma_j(x_\star) = s_j \sqrt{\max\!\left(1 + \sigma_n^2 - \|L_\ell^{-1} k_\star\|_2^2,\; 10^{-8}\right)}
```

### 3. Exact QMC-Fubini EHVI & Fantasy Batch Selection (`_ehvi`)

Feasible objectives and posterior predictions $`(\mu, \sigma)`$ are normalized to $`[0, 1]^M`$ using observed feasible bounds $`(y_{\min}, y_{\max})`$. From `1024` scrambled Sobol points in $`[-0.15, 1.10]^M`$, we retain points not dominated by the current Pareto front (subsampled to at most `256` targets $`U`$).

Under independent Gaussian posteriors across objectives, Fubini's theorem yields the exact expected dominance probability matrix:

```math
P_{k,u} = \mathbb{E}\!\left[\mathbf{1}(Y(x_k) \le u)\right] = \prod_{j=1}^{M} \Phi\!\left(\frac{u_j - \hat{\mu}_{kj}}{\hat{\sigma}_{kj}}\right)
```

With current observed failure fraction $`r_f = 1 - \bar{c}`$, the adaptive viability penalty and sequential batch score are:

```math
\beta = \begin{cases} 0, & r_f = 0 \\ 2 + 4 r_f, & r_f > 0 \end{cases}, \qquad \mathrm{score}(x_k) = \left(\sum_{u \in U} w_u P_{k,u}\right) \cdot p_{\text{feas}}(x_k)^\beta
```

When $`r_f \ge 0.25`$, candidates are restricted to $`p_{\text{feas}}(x_k) \ge \min(0.65, Q_{70}(p_{\text{feas}}))`$ whenever at least $`\max(n, 6)`$ valid candidates satisfy it. After selecting candidate $`j^\star`$, uncovered target weights are discounted multiplicatively (probabilistic fantasy update) to spread the batch across the Pareto front:

```math
w_u \leftarrow w_u \cdot (1 - P_{j^\star, u})
```

---

## Citation

If you reference VIABO in research, reports, or benchmarks, use the **Cite this repository** button on GitHub or [`CITATION.cff`](CITATION.cff).

---

## License & Copyright

Copyright (c) 2026 **GenOfSenco**. All rights reserved.

This repository is published for viewing, academic reference, and benchmark verification only. No permission is granted to copy, modify, redistribute, or use this code in commercial or non-commercial products without explicit written permission from the author.
