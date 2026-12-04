# Linear IFE: method

How `LinearIFE` estimates the model, computes standard errors, and corrects
the bias. For what to call, see [api.md](api.md). Each algorithm below is
pseudocode for the function linked next to it.

## 1. Model

$$
Y_{it} = \mu + X_{it}'\beta + \alpha_i + \gamma_t + \lambda_i' f_t + \varepsilon_{it},
\qquad (i,t) \in \mathcal{O}.
$$

| Symbol | Meaning | In code |
|--------|---------|---------|
| $i = 1..N$, $t = 1..T$ | Units and periods | `unit`, `time` |
| $\mathcal{O}$ | Observed cells; balanced when $\lvert\mathcal{O}\rvert = NT$ | `observation_mask()` |
| $X_{it} \in \mathbb{R}^K$, $\beta$ | Regressors and slopes | `X`, `params` |
| $\lambda_i, f_t \in \mathbb{R}^R$; $\Lambda$ ($N \times R$), $F$ ($T \times R$) | Loadings and factors | `loadings`, `factors` |
| $\mu$, $\alpha_i$, $\gamma_t$ | Level, unit effects, time effects | `intercept`, `unit_fe`, `time_fe` |
| $w_{it}$ | Observation weights (optional) | `weights` |

- $\mu$, $\alpha_i$, $\gamma_t$ enter only when `intercept`,
  `additive_unit_fe`, `additive_time_fe` are set. Unit or time effects
  contain the level. $R = 0$ gives pooled OLS or the one- or two-way within
  estimator.
- The intercept is a flag, not a column of ones in $X$: a constant regressor
  is not identified next to the factors (Bai 2009, §4).
- Normalization (Bai 2009, eq. 6–7): $F'F/T = I_R$, $\Lambda'\Lambda$
  diagonal, columns by decreasing singular value, and the largest entry of
  each column of $F$ positive. $\alpha$ and $\gamma$ are reported centered.
- Bai writes panels as $T \times N$ and the interactive term as
  $F\Lambda'$; pyife uses $N \times T$ and $\Lambda F'$. $\beta$ is the same.

## 2. Estimation

$\hat\beta$ minimizes the (weighted) sum of squared residuals over the
observed cells (Bai 2009, eq. 8):

$$
\mathrm{SSR} = \sum_{(i,t)\in\mathcal{O}} w_{it}
\bigl(Y_{it} - \mu - X_{it}'\beta - \alpha_i - \gamma_t - \lambda_i' f_t\bigr)^2,
\qquad w_{it} = 1 \text{ without weights}.
$$

The problem is not convex. Every solver below alternates exact
least-squares blocks, so the SSR never rises from one sweep to the next.

### 2.1 Which solver runs

[`iterative_least_squares`](../src/pyife/linear/solver.py) picks the path:

| Panel | Solver | Section |
|-------|--------|---------|
| Complete, or $R = 0$, no weights | Bai's iteration after the within transform | 2.2 |
| Missing cells with $R > 0$, or weights | Regressions per unit and per period on the observed cells | 2.3 |

With a level and no unit or time effects, $\mu$ is fitted as a column of
ones beside $X$ (`_with_level_regressor`). Removing the grand mean first is
least squares only when $\lambda_i'f_t$ has mean zero: subtracting a
constant from a rank-$R$ matrix gives rank $R + 1$. Unit and time effects
have no such issue: the within transform keeps the rank at $R$.

### 2.2 Complete panel: Bai's iteration

[`_complete_least_squares`](../src/pyife/linear/solver.py). Given $\beta$,
the residual is a pure factor model; given the factors, $\beta$ is OLS. This
is the alternating scheme after Bai's eq. (13).

```text
y, X = within transform of Y and X (unit and/or time effects), once
P = pinv(X)
β = P y                                    # or the start

sweep(β):
    F, Λ = factor_step(y - Xβ, R)          # 2.4
    return P (y - Λ F')

after convergence: F, Λ = factor_step(y - Xβ, R); μ, α, γ = means of Y - Xβ
```

### 2.3 Missing cells or weights: alternating regressions

[`_weighted_least_squares`](../src/pyife/linear/solver.py). Least squares on
the observed cells only; missing cells are never filled. Without weights,
every observed cell has weight 1.

```text
sweep(β, μ, F, γ):
    E = Y - Xβ - μ                                       # observed cells
    for each unit i:   (λ_i, α_i) = weighted LS of E_i - γ on [F, 1] over its periods
    for each period t: (f_t, γ_t) = weighted LS of E_t - α on [Λ, 1] over its units
    μ = weighted mean of Y - Xβ - α - γ - Λ F'           # level without effects
    β = weighted LS of Y - μ - α - γ - Λ F' on X
    center F (unit effects) and Λ (time effects); rotate Λ F' to the normalization
```

The columns of ones appear only for the requested effects. All units (and
all periods) are solved at once with a stacked solve.

The usual alternative for missing cells is EM: fill them with the current
fit and refit on the full grid (Bai 2009, Remark 3; `fect`, `xtife`). It
minimizes the same SSR and reaches the same estimate (tests), but when the
factors are weakly identified each sweep corrects only a small part of the
filled cells. On the benchmark's hardest draws EM needed over 100,000
sweeps where these regressions needed a few hundred.
[`_em_least_squares`](../src/pyife/linear/solver.py) runs the complete
path (2.4) and stays the test reference for missing cells.

### 2.4 Factor step

[`factor_step`](../src/pyife/linear/solver.py): the top $R$ principal
components of a complete $N \times T$ residual $W$ (Bai 2009, eq. 9–12).

```text
if a warm start Q0 is given:
    Q = orth(Q0); repeat up to 10: Q = orth(W'W Q)     # block power steps
    if Q settled: U, S, V = svd(W Q); V = Q V           # Rayleigh–Ritz
else: U, S, V = svd(W)
F = sqrt(T) V[:, :R];  Λ = U[:, :R] S[:R] / sqrt(T)     # = W F / T
fix signs: the largest |F[:, r]| is positive
```

Near convergence one or two power steps replace a full SVD. The final fit
always uses the full SVD.

The complete path (2.2) is the EM sweep on the demeaned panel, where no cell
is missing. Both take the low-rank step as a parameter; least squares passes
this one with $R$ fixed
([`principal_components`](../src/pyife/linear/solver.py)).

### 2.5 Acceleration, stopping, starts

[`accelerated_fixed_point`](../src/pyife/linear/solver.py): SQUAREM
(Varadhan & Roland 2008, step S3) around any sweep.

```text
repeat:
    θ1 = sweep(θ0); θ2 = sweep(θ1)            # stop when a plain sweep moves < tol
    r = θ1 - θ0;  v = θ2 - θ1 - r;  a = min(-|r| / |v|, -1)
    θ' = sweep(θ0 - 2a r + a² v)
    θ0 = θ' if SSR(θ') <= SSR(θ2) else θ2      # keeps the SSR falling
```

A fit stops when one plain sweep moves no entry of the state ($\beta$ and
the fit, or $\beta$, $\mu$, $F$, $\gamma$) by more than `tol`, or after
`max_iter` sweeps, with a `ConvergenceWarning`.

`start="best"` (default) runs from pooled OLS and from $\beta = 0$ and keeps
the lower SSR. Pooled OLS alone can land in a poor local minimum when $X$
loads heavily on the factors.

`start="nuclear"` starts from nuclear norm regression (Moon & Weidner 2018,
[`nuclear_norm_regression`](../src/pyife/linear/solver.py)), which needs no
$R$ and is convex:

$$
\min_{\beta,\,\mu,\,\alpha,\,\gamma,\,\Gamma}\;
\tfrac12 \sum_{(i,t)\in\mathcal{O}}
\bigl(Y_{it} - \mu - X_{it}'\beta - \alpha_i - \gamma_t - \Gamma_{it}\bigr)^2
+ \tau \lVert \Gamma \rVert_* .
$$

It runs the complete or EM path of 2.4 with a different low-rank step,
[`soft_thresholded`](../src/pyife/linear/solver.py): shrink every singular
value by $\tau$ (Mazumder, Hastie & Tibshirani 2010). With missing cells
this is soft-impute. SQUAREM checks the penalized objective.

```text
sweep(β, G):
    W = Y - Xβ on observed cells, G on missing ones
    remove the means of W (the requested effects)
    U, S, V = svd(W);  Γ = U max(S - τ, 0) V'          # rank set by τ
    G = means + Γ;  β = P (y - G)
```

The default $\tau = \hat\sigma(\sqrt N + \sqrt T)$ is about the largest
singular value of the noise ([`nuclear_threshold`](../src/pyife/linear/solver.py)).
$\hat\sigma$ is the median singular value of the pooled OLS residual grid
over the Marchenko–Pastur median (Gavish & Donoho 2014). The nuclear start
ignores weights.

The penalty shrinks $\Gamma$, so the nuclear $\beta$ is biased; it is only
a start. On the benchmark it gives least squares the same estimate as
`"best"` on every `solver` design but `strong_x`. There $X$ loads three times
on $\lambda_i'f_t$, so $X\beta$ and $\Gamma$ are hard to tell apart. The
convex fit then puts the factor into $X\beta$, its $\beta$ is close to pooled
OLS at any $\tau$, and least squares lands in pooled OLS's local minimum
(bias $+0.23$, coverage $0.18$). `"best"` stays the default.

## 3. Standard errors

The estimator supplies scores $s_{it} = w_{it} z_{it}\hat\varepsilon_{it}$
and the bread $B = (Z'WZ)^{-1}$
([`LinearIFE.scores_and_bread`](../src/pyife/linear/estimator.py)). Every
analytic covariance is built from them in
[`covariance.py`](../src/pyife/covariance.py).

### 3.1 Bai's $Z$

$Z$ is $X$ minus its least-squares projection, on the observed cells, on
the directions the fitted factors and effects can move the fit in:
$\lambda_i'a_t + b_i'f_t$, plus $c_i$ and $d_t$ with unit and time effects,
plus a constant with a lone level. On a balanced panel it is
$M_\Lambda X M_F$ (Bai 2009, §6).

[`bai_z`](../src/pyife/linear/estimator.py), via the shared kernel
[`project_out`](../src/pyife/projection.py), which also does the within
transform and the bias terms' projection:

```text
G = X on the observed cells, 0 elsewhere           # N × T × K
repeat until a sweep moves G by < 1e-10 (relative):
    G -= fit of each unit's observed path on [F, 1 if unit]
    G -= fit of each period's observed cross section on [Λ, 1 if time]
    G -= mean of G                                  # lone level only
Z = G on the observed cells
```

On a balanced, unweighted panel one sweep is exact.

### 3.2 Covariance types

Every analytic type is $B\,\Omega\,B$ (Bai 2009, Thm. 2–4), scaled with the
IFE degrees of freedom

$$
\mathrm{df} = n_{\text{obs}} - K - R(N+T-R) - \mathbb{1}_{\mu} - (N-1-R)\,\mathbb{1}_{\text{unit}} - (T-1-R)\,\mathbb{1}_{\text{time}}.
$$

| `cov_type` | `cov_kwds` | $\Omega$ | Scale |
|------------|------------|----------|-------|
| `nonrobust` | | $\hat\sigma^2 B^{-1}$, $\hat\sigma^2 = \mathrm{SSR}/\mathrm{df}$ | 1 |
| `HC0`, `HC1` | | $\sum s_{it}s_{it}'$ | 1; $n/\mathrm{df}$ |
| `cluster` | `groups`: one or two columns (default: unit) | $\sum_g S_g S_g'$ | $\frac{G}{G-1}\frac{n-1}{\mathrm{df}}$ |
| `hac-panel` | `maxlags` | Newey–West within each unit | $n/\mathrm{df}$ |
| `hac-groupsum` | `maxlags` | Driscoll–Kraay: sum by period, then Newey–West | $n/\mathrm{df}$ |
| `bootstrap` | `reps`, `seed` | 3.3 | |

Two `groups` give $V_a + V_b - V_{ab}$ (Cameron, Gelbach & Miller 2011).
`maxlags` defaults to $\lfloor 4(T/100)^{2/9} \rfloor$ with Bartlett
weights (Newey & West 1994). `hac-panel` orders each unit's rows by period
and ignores gaps.

### 3.3 Bootstrap

[`unit_bootstrap`](../src/pyife/resampling.py), the nonparametric bootstrap
of `fect`:

```text
repeat reps times (default 199):
    draw N units with replacement; duplicates get new labels
    refit with the same settings, starting from the full-sample β̂
cov = sample covariance of the refitted β̂
```

A unit keeps its whole time path, so the bootstrap allows serial
correlation within a unit. Starting from the full-sample $\hat\beta$ keeps
refits in its basin: from fresh starts some fall into another local minimum
and inflate the spread.

## 4. Bias correction

`bias_correction="analytic"` or `"dynamic"`
([`analytic_bias_correction`](../src/pyife/linear/bias.py)), Bai (2009,
§7, eq. 23–24) on balanced panels and Su, Wang & Wang (2025) on missing
cells:

$$
\hat\beta^\dagger = \hat\beta + \hat D^{-1}\Bigl(\frac{b}{N} + \frac{c}{T} + \frac{b_1}{T}\Bigr),
\qquad \hat D = Z'Z/NT.
$$

| Term | Captures | Source |
|------|----------|--------|
| $b$ | Heteroskedasticity across units | Bai eq. (23) |
| $c$ | Heteroskedasticity over time; with `bias_lags` $L > 0$, serial correlation (Bartlett weights) | Bai eq. (24), Remark 6 |
| $b_1$ | Predetermined regressors such as a lagged outcome (`"dynamic"`) | Moon & Weidner (2017), §4.3 |

The terms project $X$ on the same directions as $Z$ (3.1); the formulas are
in the docstring of [`bias_numerators`](../src/pyife/linear/bias.py). They do
not take weights.

`bias_correction="jackknife"`
([`split_panel_jackknife`](../src/pyife/resampling.py), Fernández-Val &
Weidner 2016) works on any panel:

```text
β̄_units = mean of β̂ on the first and second half of the units
β̄_time  = mean of β̂ on the first and second half of the periods (contiguous)
β̃ = 3 β̂ − β̄_units − β̄_time
```

It needs half panels large enough for the leading bias terms (about 40 or
more in each dimension). Both corrections keep the covariance of the
uncorrected estimator; the raw estimate is `params_uncorrected`.

Both corrections expand in $1/N$ and $1/T$ with every $\beta$ common to many
units and periods. A $\beta$ identified by one unit, such as a unit-specific
trend in $X$, is an incidental parameter like $\lambda_i$: its bias is not
$O(1/N) + O(1/T)$, and through $\hat D^{-1}$ the error moves every other
coefficient. So both corrections first count the effective units and periods
behind each $\beta$
([`identifying_spread`](../src/pyife/linear/bias.py)):

```text
r_k   = column k of Z net of the other columns (Frisch–Waugh)
u_i   = Σ_t r_k,it²            (same over i for periods)
N_eff = (Σ_i u_i)² / Σ_i u_i²  (m for variation spread evenly over m units)
refuse when N_eff or T_eff < 2.2
```

Net of time effects, a unit-specific control is that unit against the
reference unit, so $N_\text{eff} \le 2$; controls for pairs of units give
about 4 and groups of four about 8 (benchmarks `unit_trends`, `pair_trends`,
`group_trends`). Least squares and the standard errors do not need the
check: unit trends in $X$ give the same $\hat\beta$ as projecting them out
of $Y$ and $X$ first. The jackknife also refuses a control that vanishes
from a half panel, such as a group that sits in one half of the units.

## 5. Choosing $R$

[`select_n_factors`](../src/pyife/selection.py) fits $r = 0, \ldots, r_{\max}$:

- Bai & Ng (2002) IC1–IC3, minimized: $\ln V(r) + r\,g_j$, with
  $V(r) = \mathrm{SSR}(r)/n_{\text{obs}}$.
- Ahn & Horenstein (2013) ER and GR, maximized, from the eigenvalues of the
  residual at $r_{\max}$.
- With `cv_folds`, the error on held-out cells, minimized.

IC2 and ER are the usual defaults. When they disagree, prefer the larger
$R$: too many factors leave $\hat\beta$'s limit distribution unchanged
(Moon & Weidner 2015); too few can bias it.

## 6. Factor diagnostics

[`factors.py`](../src/pyife/factors.py):

- `factor_standard_errors`: pointwise standard errors of each $\hat f_t$ and
  $\hat\lambda_i$ from the observed cells (Bai 2003, Thm. 1–2). They hold
  for the factor space, up to rotation.
- `varimax`: Kaiser's (1958) rotation of $\Lambda$, with $F$ rotated to
  keep $\Lambda F'$. For reading factors, not for testing them.
- `observed_factor_r2`: the $R^2$ of observed series on the factors, which
  does not depend on the rotation (Bai & Ng 2006).

## 7. Differences from `xtife` and `fect`

| | pyife | `xtife` / `fect` |
|---|---|---|
| Level without effects | Fitted beside the factors | Grand mean removed first (`xtife` unbalanced: no level) |
| Missing cells | Alternating regressions | EM |
| Starts | Pooled OLS and $\beta = 0$ | Pooled OLS |
| $Z$ for standard errors | $M_\Lambda X M_F$ | `xtife`: $M_F X$ |

## 8. Validation

Unit tests ([tests/](../tests/)) check known answers: noise-free panels
recover $\beta$ and $\mu$ exactly on every path, $Z$ equals Bai's formula on
balanced panels, the covariances at $R = 0$ equal statsmodels' OLS (and
Driscoll–Kraay written out by hand), the bias terms equal Bai's formulas and `xtife`'s, and EM and the alternating
regressions reach the same estimate. The Monte Carlo
([benchmarks/README.md](../benchmarks/README.md)) scores pyife, `xtife`,
and `fect` against the true $\beta$ on the same draws.

## References

- Ahn, S. C., & Horenstein, A. R. (2013). Eigenvalue ratio test for the
  number of factors. *Econometrica*, 81(3), 1203–1227.
- Bai, J. (2009). Panel data models with interactive fixed effects.
  *Econometrica*, 77(4), 1229–1279. <https://doi.org/10.3982/ECTA6135>
- Bai, J. (2003). Inferential theory for factor models of large dimensions.
  *Econometrica*, 71(1), 135–171.
- Bai, J., & Ng, S. (2002). Determining the number of factors in approximate
  factor models. *Econometrica*, 70(1), 191–221.
- Bai, J., & Ng, S. (2006). Evaluating latent and observed factors in
  macroeconomics and finance. *Journal of Econometrics*, 131(1–2), 507–537.
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust inference
  with multiway clustering. *Journal of Business & Economic Statistics*,
  29(2), 238–249.
- Driscoll, J. C., & Kraay, A. C. (1998). Consistent covariance matrix
  estimation with spatially dependent panel data. *Review of Economics and
  Statistics*, 80(4), 549–560.
- Fernández-Val, I., & Weidner, M. (2016). Individual and time effects in
  nonlinear panel models with large N, T. *Journal of Econometrics*, 192(1),
  291–312.
- Gavish, M., & Donoho, D. L. (2014). The optimal hard threshold for
  singular values is $4/\sqrt{3}$. *IEEE Transactions on Information
  Theory*, 60(8), 5040–5053.
- Kaiser, H. F. (1958). The varimax criterion for analytic rotation in
  factor analysis. *Psychometrika*, 23(3), 187–200.
- Mazumder, R., Hastie, T., & Tibshirani, R. (2010). Spectral
  regularization algorithms for learning large incomplete matrices.
  *Journal of Machine Learning Research*, 11, 2287–2322.
- Moon, H. R., & Weidner, M. (2015). Linear regression for panel with
  unknown number of factors as interactive fixed effects. *Econometrica*,
  83(4), 1543–1579. <https://doi.org/10.3982/ECTA9382>
- Moon, H. R., & Weidner, M. (2017). Dynamic linear panel regression models
  with interactive fixed effects. *Econometric Theory*, 33(1), 158–195.
  <https://doi.org/10.1017/S0266466615000328>
- Moon, H. R., & Weidner, M. (2018). Nuclear norm regularized estimation
  of panel regression models. arXiv:1810.10987.
  <https://arxiv.org/abs/1810.10987>
- Newey, W. K., & West, K. D. (1994). Automatic lag selection in covariance
  matrix estimation. *Review of Economic Studies*, 61(4), 631–653.
- Su, L., Wang, F., & Wang, Y. (2025). Estimation and inference for
  unbalanced panel data models with interactive fixed effects. Working
  paper. <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5177283>
- Varadhan, R., & Roland, C. (2008). Simple and globally convergent methods
  for accelerating the convergence of any EM algorithm. *Scandinavian
  Journal of Statistics*, 35(2), 335–353.
