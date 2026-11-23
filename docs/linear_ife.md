# Linear IFE: least squares (`LinearIFE`, `method="ls"`)

**Status:** implemented. Balanced and unbalanced panels, optional additive
unit and time effects, any $R \ge 0$, homoskedastic standard errors.

Code: [`estimators/ls.py`](../src/pyife/estimators/ls.py) (solver),
[`estimators/linear.py`](../src/pyife/estimators/linear.py) (estimator),
[`data/panel.py`](../src/pyife/data/panel.py) (within transform).
Symbols follow [notation.md](notation.md).

## 1. Model

$$
Y_{it} = \mu + X_{it}'\beta + \alpha_i + \gamma_t + \lambda_i' f_t + \varepsilon_{it},
\qquad (i,t) \in \mathcal{O}.
$$

- $\mu$, $\alpha_i$, and $\gamma_t$ are included only when `intercept`,
  `additive_unit_fe`, and `additive_time_fe` are set. `intercept=True` is
  the default; unit or time effects contain the level, so either one implies
  it. This is Bai (2009) eq. (1) and (5), or eq. (26) with additive effects.
- **The intercept is a flag, not a column of ones in $X$.** A constant
  regressor varies over neither $i$ nor $t$, so the factors can absorb it
  ($f_t = 1$, $\lambda_i = c$). Bai's identification condition $D(F) > 0$
  then fails ("$\iota_T \in \mathcal{F}$ and $D(\iota_T) = 0$", §4). Like
  $\alpha_i$ and $\gamma_t$, $\mu$ is removed by the within transform.
- $R = 0$ is allowed: pooled OLS, or the within (one-way / two-way FE)
  estimator when flags are on.

**Normalization** (Bai eq. (6)–(7)): $F'F/T = I_R$ and $\Lambda'\Lambda$
diagonal, columns ordered by decreasing singular value. The remaining sign is
fixed so that the largest-magnitude entry of each column of $F$ is positive.
The reported $\alpha$ and $\gamma$ are centered (Bai eq. (27)), and the
level is `IFEResults.intercept`.

**Orientation.** pyife stores panels as $N \times T$ and writes the
interactive term $\Lambda F'$. Bai, `xtife`, and `fect` use $T \times N$ and
$F\Lambda'$. Every formula here is the transpose of theirs; $\beta$ is
unchanged.

## 2. Estimator

Least squares over $(\beta, \Lambda, F)$ (Bai eq. (8)):

$$
\mathrm{SSR}(\beta, \Lambda, F) = \sum_{(i,t)\in\mathcal{O}}
\bigl(Y_{it} - X_{it}'\beta - \lambda_i' f_t\bigr)^2 .
$$

It splits into two easy blocks:

| Given | Solve | Bai (2009) |
|-------|-------|------------|
| $\beta$ | $W = Y - X\beta$ is a pure factor model. $F$ is $\sqrt{T}$ times the top-$R$ right singular vectors of $W$; $\Lambda = WF/T$ | eq. (9)–(10), (12) |
| $\Lambda F'$ | $\beta$ is OLS of $Y - \Lambda F'$ on $X$ | paragraph after eq. (13) |

pyife alternates these two blocks. This is the scheme Bai recommends after
eq. (13) and uses in his simulations ("a more robust iteration scheme"). It
is also `fect`'s `beta_iter`. The concentrated iteration (11)–(12), used by
`xtife`, has the same fixed point on a balanced panel but follows a
different path.

The problem is not convex. The start is pooled OLS, as in both R packages.

## 3. Algorithm

### 3.1 Complete panel, or missing cells with no level

`iterative_least_squares` in `ls.py`. On a complete panel the within
transform runs once up front (Bai §8, the "dotted" variables). With
`intercept=False` and no additive effects, missing cells are filled with the
current $\Lambda F'$ before each factor step (Bai Remark 3 and the
Supplemental Material).

```text
input: panel, R, intercept, unit, time, tol, max_iter

intercept = intercept or unit or time
y, X = panel.y, panel.X                       # observed rows only
if intercept:
    y = panel.demean(y, unit, time, intercept=True)   # within transform, once
    X = panel.demean(X, unit, time, intercept=True)

β = ols(y, X)                                 # start: pooled OLS
Γ = zeros(N, T)                               # current Λ F'

repeat up to max_iter:
    W = Γ;  W[observed] = y - Xβ              # fill missing cells with Γ
    F, Λ = factor_step(W, R)                  # section 3.3
    Γ = Λ F'
    β_new = ols(y - Γ[observed], X)
    stop if K == 0 or max |β_new - β| < tol
    β = β_new

F, Λ = factor_step(W(β), R)                   # factors that match the final β
μ, α, γ = means of Y - Xβ                     # only if intercept
```

### 3.2 Missing cells with a level or additive effects

`_unbalanced_effects` in `ls.py`. Demeaning the observed cells and then
filling the holes with $\lambda_i' f_t$ is a different, biased estimator. So
$\mu$, $\alpha$, and $\gamma$ are re-estimated together with the factors on
a completed grid. This follows `xtife`'s `.ife_fe_em_unb`.

```text
β = ols(Y, X)                                 # levels, no demeaning
fitted = zeros(N, T)

repeat up to max_iter:                        # outer loop on β
    repeat up to 500:                         # inner EM loop
        G = fitted;  G[observed] = Y - Xβ
        μ = mean(G)
        α = row_means(G) - μ                  # only if unit
        γ = col_means(G) - μ                  # only if time
        F, Λ = factor_step(G - μ - α - γ, R)
        fitted = μ + α + γ + Λ F'
        stop when the observed cells of fitted move < 1e-7
    β_new = ols(Y - fitted[observed], X)
    stop if K == 0 or max |β_new - β| < tol
    β = β_new
```

### 3.3 Factor step

`factor_step` in `ls.py`. One SVD of the completed $N \times T$ residual:

```text
U, S, Vt = svd(W, full_matrices=False)        # S descending
F = Vt[:R].T * sqrt(T)                        # T×R, F'F/T = I
Λ = U[:, :R] * S[:R] / sqrt(T)                # N×R, equals W F / T
flip the sign of column r of F and Λ if the largest |F[:, r]| is negative
```

$\Lambda'\Lambda$ is diagonal by construction. Compare $\beta$ and
$\Lambda F'$ across packages, not $F$ entry by entry; signs and the
normalization branch differ.

### 3.4 Standard errors

Homoskedastic:

$$
\widehat{\mathrm{Var}}(\hat\beta) = \hat\sigma^2 \bigl(\tilde X'\tilde X\bigr)^{-1},
\qquad
\hat\sigma^2 = \frac{\mathrm{SSR}}{n_{\text{obs}} - K - R(N+T-R) - \mathbb{1}_{\mu} - (N-1)\,\mathbb{1}_{\text{unit}} - (T-1)\,\mathbb{1}_{\text{time}}} .
$$

$\tilde X$ is $X$ after the within transform, with each unit's observed path
projected off the factor rows at those times ($M_F X_i$). On the path in 3.2
the covariates are centered at their grand mean and the projection basis also
holds the additive directions.

**Known gap.** Bai's Theorem 2 / Corollary 1 variance uses
$Z_i = M_F X_i - \frac{1}{N}\sum_k a_{ik} M_F X_k$, with
$a_{ik} = \lambda_i'(\Lambda'\Lambda/N)^{-1}\lambda_k$. pyife applies only the
first term. Leaving out the second term makes the standard errors too small.
In the benchmark grid, mean SE is about 10% below the sampling SD, and 95%
coverage is about 0.91–0.94.

## 4. Differences from the R reference implementations

| Topic | pyife | `xtife` / `fect` |
|-------|-------|------------------|
| No additive effects | `intercept=True` removes the grand mean; `False` removes nothing | `force="none"`: balanced `ife` and `fect` remove the grand mean; `ife_unbalanced` does not |
| Iteration | Alternating (Bai, after eq. 13) | `xtife`: concentrated (11)–(12). `fect`: alternating |
| Stopping rule | $\max_k \lvert\Delta\beta_k\rvert < $ `tol` | `fect`: $\lVert\Delta\beta\rVert_2$ |
| Factor normalization | Always $F'F/T = I$ | Switches to $\Lambda'\Lambda/N = I$ when $N < T$ |
| OLS solve | `numpy.linalg.lstsq` | `xtife`: normal equations |

Only the intercept row changes $\beta$ at the fixed point.

## 5. Validation

**Unit tests** (`tests/test_linear_ls.py`):

1. $R = 0$, `intercept=False`, no flags: $\beta$ and its covariance equal
   OLS with no intercept.
2. $R = 0$, both flags: two-way FE recovers $\beta$, $\alpha$, $\gamma$, and
   the intercept.
3. $K = 0$: $\Lambda F'$ equals the rank-$R$ truncated SVD of $Y$.
4. $F'F/T = I_R$ and $\Lambda'\Lambda$ diagonal.
5. Noiseless panels recover $\beta$: complete, missing cells, and missing
   cells with unit or two-way effects.
6. The intercept recovers the level, on complete and incomplete panels.

**Monte Carlo** ([benchmarks/README.md](../benchmarks/README.md)). One Python
DGP feeds pyife, `xtife::ife(method="static", bias_corr=FALSE)`, and
`fect::interFE`. The report gives bias, RMSE, sampling SD, mean SE,
coverage, and fit time.

```bash
uv run python benchmarks/benchmark.py --suite core --reps 100
# report: benchmarks/output/core/report.md
```

## 6. Not implemented

| Feature | Reference | Note |
|---------|-----------|------|
| Full Bai variance ($Z_i$ term) | Bai (2009) Thm. 2, Cor. 1 | See 3.4 |
| Heteroskedastic / clustered SEs | Bai (2009) Thm. 2–3 | |
| Bias correction | Bai (2009) §7, Thm. 4 | Post-processing on the converged fit; `xtife` `bias_corr=TRUE` |
| Bias correction, unbalanced | Su, Wang & Wang (2025); Czarnowske & Stammann | |
| Predetermined regressors | Moon & Weidner (2017) | Extra projection on $M_\Lambda$; `xtife` `method="dynamic"` |
| Choosing $R$ | Moon & Weidner (2015) | Under their conditions, over-specifying $R$ leaves $\beta$'s limit distribution unchanged |
| Nuclear-norm and two-step | Moon & Weidner (2018) | Reserved as `method="nuclear"` and `"two_step"` |
| `predict` | | Raises `NotImplementedError` |

## References

- Bai, J. (2009). Panel data models with interactive fixed effects.
  *Econometrica* 77(4), 1229–1279.
  [PDF](papers/bai-2009-panel-interactive-fixed-effects.pdf).
  Model eq. (1), (5). Normalization (6)–(7). Objective (8). Factor step
  (9)–(12). Alternating scheme: paragraph after (13). Unbalanced: Remark 3
  and Supplemental Material. Variance: Theorem 2, Corollary 1. Bias: §7.
  Additive plus interactive effects: §8, eq. (26)–(29).
- Moon, H. R., & Weidner, M. (2015, 2017, 2018). See
  [papers/README.md](papers/README.md).
- `xtife`, `R/ife.R`: `.demean_panel`, `.ife_fit`, `.ife_fe_em_unb`.
  <https://github.com/Rickchen0910/xtife>
- `fect`, `src/ife.cpp` `beta_iter`, `src/fe_sub.cpp` `panel_factor`.
  <https://github.com/xuyiqing/fect>
