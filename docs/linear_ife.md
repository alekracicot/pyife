# Linear IFE: least squares (`LinearIFE`)

**Status:** implemented. Balanced and unbalanced panels, optional additive
unit and time effects, any $R \ge 0$. Standard errors from Bai's full $Z$
with every statsmodels-style `cov_type`: nonrobust, HC0/HC1, one- or two-way
clusters on any column, Newey–West within unit, Driscoll–Kraay, and a unit
bootstrap. Analytic and split-panel jackknife bias corrections.

Code: [`linear/solver.py`](../src/pyife/linear/solver.py) (solver),
[`linear/estimator.py`](../src/pyife/linear/estimator.py) (estimator and
Bai's $Z$), [`linear/bias.py`](../src/pyife/linear/bias.py) (analytic bias
corrections), [`projection.py`](../src/pyife/projection.py) (the projection
kernel behind the within transform, $Z$, and the bias terms),
[`covariance.py`](../src/pyife/covariance.py) and
[`resampling.py`](../src/pyife/resampling.py) (shared by all estimators).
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
- **Level only.** With `intercept=True` and no unit or time effects, $\mu$
  is fitted beside the factors: it enters the $\beta$ step as a column of
  ones, on every path. That is the least-squares estimate of the model
  above. Removing the grand mean first, as `xtife` and `fect` do, is least
  squares only when the interactive term has mean zero ($\iota'\Lambda = 0$
  or $\iota'F = 0$, the restriction in Bai §8): "constant plus rank $R$" is
  not "demean, then rank $R$", since $\lambda_i'f_t - \overline{\lambda'f}$
  has rank up to $R + 1$. On a noise-free panel with
  $\overline{\lambda'f} \ne 0$, demean-first misses $\beta$ (tests); and
  on an incomplete panel, re-demeaning the completed grid each EM sweep is
  not a descent step, so the SSR can rise (3.2). Unit, time, and two-way
  effects have no such issue: the within transform keeps the rank at $R$
  and is orthogonal to the centered factor term.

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

The problem is not convex. Both R packages start from pooled OLS, which can
land in a poor local optimum when $X$ loads heavily on the factors (the
`strong_x` design: bias 0.22 in every package). `start="best"` (default)
also runs from $\beta = 0$, which takes the factors of $Y$ first, and keeps
the fit with the lower SSR. On `strong_x` that cuts the bias to about 0.02;
elsewhere both starts reach the same fit. `start="ols"` or `"zero"` runs one.

## 3. Algorithm

`iterative_least_squares` in `linear/solver.py` picks one of three paths.
Each is a map, one *sweep*, iterated to its fixed point with SQUAREM (3.5).
A fit stops when one plain sweep moves no entry of the solver state by
more than `tol` (absolute, in the units of $Y$ and $\beta$), or after
`max_iter` sweeps. The state is $\beta$ and the fitted values (3.1, 3.2;
on the EM path only the observed cells are checked), or
$(\beta, \mu, F, \gamma)$ on the weighted path (3.4).

| Panel | Path | Section |
|-------|------|---------|
| Unweighted, complete, or without factors | Demean once, Bai's iteration | 3.1 |
| Unweighted, complete, level only (no unit or time effects) | 3.1 with $\mu$ as a column of ones in $X$ | 2 |
| Missing cells with factors, or weighted | Regressions per unit and per period on the observed cells (weight 1 when unweighted) | 3.4 |

### 3.1 Complete panel

`_complete_least_squares`. The within transform runs once up front (Bai §8,
the "dotted" variables). $P = (X'X)^{-1}X'$ is computed once.

```text
intercept = intercept or unit or time
y, X = sample.y, sample.X                     # arrays from PanelData
if intercept:
    y, X = within(y, X, unit, time)           # within transform, once (project_out)
P = pinv(X)
β = P y                                       # start: pooled OLS

sweep(β):
    F, Λ = factor_step(y - Xβ, R, start=F)    # section 3.3, warm-started
    return P (y - Λ F')

F, Λ = factor_step(y - Xβ, R)                 # full SVD at the final β
μ, α, γ = means of Y - Xβ                     # only if intercept
```

### 3.2 Missing cells: why not EM

Missing cells go to the alternating regressions of 3.4, with weight 1 per
observed cell. EM, described here, minimizes the same SSR and reaches the
same estimate (tests), but each sweep corrects only part of the imputed
cells. Near the solution the error shrinks by a factor $\rho$ per sweep, and
$\rho \to 1$ when the observed cells pin the factors down weakly. On the
`weighted_miss20` draws fitted without weights, EM needed more than 100,000
sweeps on 10 of 50 draws (669 s in all); the regressions converged on all
50 (28 s in all, median 23 sweeps). `_em_least_squares` stays as the test
reference.

`_em_least_squares`. Demeaning the observed cells and then filling the
holes with $\lambda_i' f_t$ is a different, biased estimator. So $\mu$,
$\alpha$, and $\gamma$ are re-estimated with the factors on a completed
grid, as in `xtife`'s `.ife_fe_em_unb`. The state is $(\beta, G)$ with
$G = \mu + \alpha + \gamma + \Lambda F'$ on the full grid.

```text
sweep(β, G):
    G[observed] = Y - Xβ                      # missing cells keep G
    μ = mean(G)                               # only with unit or time effects
    α = row_means(G) - μ                      # only if unit
    γ = col_means(G) - μ                      # only if time
    F, Λ = factor_step(G - μ - α - γ, R, start=F)
    G = μ + α + γ + Λ F'
    return P (Y - G[observed]), G
```

Why the SSR on the observed cells never rises. Write $Z$ for the filled
grid and $M$ for the current fit. For any candidate fit $M'$,
$\lVert Z - M' 
Vert^2 = \sum_{\mathcal{O}} (r - M')^2 + \sum_{	ext{missing}} (M - M')^2
\ge \mathrm{SSR}(M')$, with equality at $M' = M$. So if the refit $M_{	ext{new}}$
minimizes $\lVert Z - M' 
Vert^2$ over the model, then
$\mathrm{SSR}(M_{	ext{new}}) \le \lVert Z - M_{	ext{new}} 
Vert^2 \le \lVert Z - M 
Vert^2 = \mathrm{SSR}(M)$,
and the $eta$ step only lowers it further. Means then $R$ components are
that minimizer with unit or time effects (the within transform is
orthogonal to the centered factor term), but not with a lone $\mu$, where
the best constant depends on the factors. A lone $\mu$ therefore enters $X$
as a column of ones (§2), and the refit removes nothing.

One refit of $G$ per $\beta$ update. An inner loop that refits $G$ to
convergence for each $\beta$ reaches the same fixed point with many more
SVDs. Convergence ignores the imputed cells: along a factor that only fits
noise they can drift long after $\beta$ and the observed fit have settled.

### 3.3 Factor step

`factor_step` in `linear/solver.py`. The top $R$ singular vectors of the
completed $N \times T$ residual $W$:

```text
if start is given:                            # warm start, inside the loop
    Q = orth(start)
    repeat up to 10:  Q = orth(W' W Q)        # block power steps
    if Q settled (moved < 1e-10): U, S, V = svd(W Q); V = Q V   # Rayleigh–Ritz
otherwise:  U, S, Vt = svd(W)                 # full SVD
F = V[:, :R] * sqrt(T)                        # T×R, F'F/T = I
Λ = U[:, :R] * S[:R] / sqrt(T)                # N×R, equals W F / T
flip the sign of column r of F and Λ if the largest |F[:, r]| is negative
```

Near the fixed point one or two power steps settle, at $O(NTR)$ each against
$O(NT\min(N,T))$ for the SVD (165× cheaper at 2000 × 300, R = 3). When
$\sigma_R$ and $\sigma_{R+1}$ are close the steps do not settle and the full
SVD runs. The final fit always uses the full SVD.

$\Lambda'\Lambda$ is diagonal by construction. Compare $\beta$ and
$\Lambda F'$ across packages, not $F$ entry by entry; signs and the
normalization branch differ.

### 3.4 Observation weights

A weight column in the panel gives weighted least squares,
$\sum_{(i,t)\in\mathcal{O}} w_{it}(Y_{it} - \cdots)^2$, with missing cells at
weight 0. `_weighted_least_squares` solves it by alternating exact block
regressions. The state is $(\beta, \mu, F, \gamma)$.

```text
sweep(β, μ, F, γ):
    E = Y - Xβ - μ                            # observed cells
    for each unit i:   (λ_i, α_i) = weighted LS of E_i - γ on [F, 1] over its cells
    for each period t: (f_t, γ_t) = weighted LS of E_t - α on [Λ, 1] over its cells
    μ = weighted mean of Y - Xβ - α - γ - Λ F'          # only with a level alone
    β = weighted LS of Y - μ - α - γ - Λ F' on X
    center F (with unit effects) and Λ (with time effects); rotate Λ F' as in 3.3
```

The columns of ones appear only for the requested effects. Each block is
solved exactly, all units (periods) at once with a stacked solve, so the
weighted SSR never goes up, however spread the weights. (Majorization,
Kiers 1997, pulls each cell $w/\max w$ of the way to the data per sweep and
stalls when weights span orders of magnitude.)

With an intercept and no additive effects, this path fits $\mu$ and
$\Lambda F'$ jointly, as the unweighted paths do (§2, level only).

Weights of 1 reproduce the unweighted fit with additive effects; at
$R = 0$ the fit equals statsmodels' WLS. $Z$ (4.1) uses weighted per-unit and
per-period regressions, the scores are $w_{it} z_{it}\hat\varepsilon_{it}$,
the bread is $(Z'WZ)^{-1}$, and `ssr`, `scale`, and `rsquared` are weighted.

### 3.5 Acceleration

`accelerated_fixed_point` in `linear/solver.py`: SQUAREM (Varadhan & Roland
2008, step length S3) around any sweep.

```text
repeat:
    θ1 = sweep(θ0);  θ2 = sweep(θ1)           # stop if a plain sweep moved < tol
    r = θ1 - θ0;  v = θ2 - θ1 - r
    α = min(-|r| / |v|, -1)
    θ' = sweep(θ0 - 2α r + α² v)
    θ0 = θ' if objective(θ') <= objective(θ2) else θ2
```

The check keeps the iteration monotone. Measured once (November 2026, 8
draws of each of the 26 benchmark designs, against the plain iteration
without warm starts): `strong_x` needs 12 sweeps instead of about 135, and
the 26 designs fit 22× faster in total, with the same $\hat\beta$ to
$10^{-7}$.

## 4. Inference

Inference is split in two. The linear estimator supplies per-observation
scores $s_{it} = z_{it}\hat\varepsilon_{it}$ and the bread $(Z'Z)^{-1}$
(`LinearIFE.scores_and_bread`). The shared modules `covariance.py` and
`resampling.py` turn those, or refits, into every covariance and the
jackknife, for any estimator. Only Bai's $Z$ (`bai_z` in `linear/estimator.py`) and the
analytic bias (`linear/bias.py`) are linear-specific.

### 4.1 Bai's $Z$

The fit profiles out $\Lambda$, $F$, and the additive effects. The part of
$X$ that identifies $\beta$ is $X$ minus its least-squares projection on the
directions those nuisance parameters can move the fit in, on the observed
cells:

$$
\mathcal{T} = \bigl\{\, \lambda_i' a_t + b_i' f_t
\;(+\, c_i \text{ if unit})\;(+\, d_t \text{ if time})\;(+\, m \text{ if level only}) \,\bigr\}.
$$

On a balanced panel the residual is $M_\Lambda X M_F$ (Bai §6), which is
Bai's

$$
Z_i = M_F X_i - \frac{1}{N}\sum_{k} a_{ik} M_F X_k,
\qquad a_{ik} = \lambda_i'(\Lambda'\Lambda/N)^{-1}\lambda_k .
$$

`bai_z` in `linear/estimator.py`, which calls the shared kernel `project_out`
in `projection.py` (also used for the within transform and the bias terms):

```text
G = X on the observed cells, 0 elsewhere            # N × T × K
unit side: basis [F, 1 if unit]    (T × q)          # one regression per unit
time side: basis [Λ, 1 if time]    (N × p)          # one regression per period
repeat until a sweep moves G by < 1e-10:
    G -= mask · (fit of each unit's observed path on the unit basis)
    G -= mask · (fit of each period's observed cross section on the time basis)
    G -= mask · mean(G)                              # level only
Z = G on the observed cells
```

On a balanced panel the two sides commute, so one sweep is exact. On an
unbalanced panel the sweeps are alternating projections; they converge to
the projection on the sum of the subspaces.

### 4.2 Covariance

Every type is $B\,\Omega\,B$ with $B = (Z'Z)^{-1}$ (Bai Thm. 2–4). The middle
$\Omega$ is computed in `covariance.py` (`cluster_meat`, `newey_west_meat`,
which match `statsmodels.stats.sandwich_covariance`); the scale uses the IFE
degrees of freedom

$$
\mathrm{df} = n_{\text{obs}} - K - R(N+T-R) - \mathbb{1}_{\mu} - (N-1-R)\,\mathbb{1}_{\text{unit}} - (T-1-R)\,\mathbb{1}_{\text{time}},
$$

because the usual corrections assume only $K$ parameters. The count
is the dimension of $\mathcal{T}$ in 4.1. Unit effects take the mean of each
factor ($\iota'F = 0$) and time effects the mean of each loading
($\iota'\Lambda = 0$), so each gives $R$ parameters back. On a balanced panel
with both effects, $\mathrm{df} = (N-1-R)(T-1-R) - K$.

| `cov_type` | `cov_kwds` | $\Omega$ | Scale |
|------------|------------|----------|-------|
| `nonrobust` | | $\hat\sigma^2 Z'Z$, $\hat\sigma^2 = \mathrm{SSR}/\mathrm{df}$ | 1 |
| `HC0` | | $\sum s_{it} s_{it}'$ | 1 |
| `HC1` | | $\sum s_{it} s_{it}'$ | $n/\mathrm{df}$ |
| `cluster` | `groups`: one or two columns (default: unit) | $\sum_g S_g S_g'$, $S_g = \sum_{(i,t)\in g} s_{it}$ | $\frac{G}{G-1}\cdot\frac{n-1}{\mathrm{df}}$ |
| `hac-panel` | `maxlags` | Newey–West within each unit | $n/\mathrm{df}$ |
| `hac-groupsum` | `maxlags` | Driscoll–Kraay: sum by period, then Newey–West | $n/\mathrm{df}$ |
| `bootstrap` | `reps`, `seed` | see 4.4 | |

Two `groups` give two-way clustering, $V_a + V_b - V_{ab}$ (Cameron, Gelbach
& Miller 2011). `groups` can be any column of the panel's table, such as an
airport or a market, not only the unit or period. `maxlags` defaults to
$\lfloor 4 (T/100)^{2/9} \rfloor$. `hac-panel` orders each unit's rows by
period and ignores gaps.

`IFEResults.get_robustcov_results(cov_type, **cov_kwds)` recomputes the
covariance without refitting, as in statsmodels.

**Which one.** `nonrobust` assumes no heteroskedasticity and no correlation.
`HC1` allows heteroskedasticity in both dimensions (Bai Thm. 4's $D_3$).
`cluster` by unit, or `hac-panel`, also allows serial correlation within a
unit; `cluster` by period allows correlation across units within a period;
`hac-groupsum` allows both, with correlation across units that decays over
time. Correlation and heteroskedasticity also bias $\hat\beta$ by
$O(1/N) + O(1/T)$ (Bai Thm. 3); a robust covariance does not remove that
bias, so pair it with 4.3 when $T/N$ is bounded.

### 4.3 Bias correction

`bias_correction="analytic"`, Bai (2009) §7, eq. (23)–(24), extended to
missing cells by Su, Wang & Wang (2025, Thm. 4.1, §4.2):

$$
\hat\beta^\dagger = \hat\beta + \hat D^{-1}\Bigl(\frac{b}{N} + \frac{c}{T} + \frac{b_1}{T}\Bigr),
\qquad \hat D = Z'Z/NT .
$$

`linear/bias.py` builds the terms on the observed cells ($d_{it} = 1$), with
unit-side basis $g_t = (f_t, 1)$ and time-side basis $h_i = (\lambda_i, 1)$
(the ones only with unit or time effects), $G_i = \sum_t d_{it} g_t g_t'$, and
$H_t = \sum_i d_{it} h_i h_i'$. $X$ is projected on
$\delta_i' g_t + \omega_t' h_i$ (SWW eq. 4.3); $\delta^*$ and $\omega^*$ are
its factor parts, and $M_{\Lambda,t}\delta^*$, $M_{F,i}\omega^*$ their residuals
across the units seen at $t$ and the periods seen for $i$:

| Term | Formula | Source |
|------|---------|--------|
| $b$ (cross-section heteroskedasticity) | $\frac{1}{T}\sum_{it} \hat\varepsilon_{it}^2\,(M_{\Lambda,t}\delta^*)_i' H_t^{-1} h_i$ | Bai eq. (23); SWW $-(b_3 + b_5)$ |
| $c$ (time heteroskedasticity, serial correlation) | $\frac{1}{N}\sum_i \sum_{\lvert s-t\rvert \le L} k_{ts}\,\hat\varepsilon_{it}\hat\varepsilon_{is}\,(M_{F,i}\omega^*)_t' G_i^{-1} g_s$ | Bai eq. (24), Remark 6; SWW $-(b_4 + b_6)$ |
| $b_1$ (predetermined regressors, `"dynamic"` only) | $\frac{1}{N}\sum_i \sum_{0 < s-t \le M} \hat\varepsilon_{it}\, x_{is}\, g_t' G_i^{-1} g_s$ | Moon & Weidner (2017) §4.3; SWW $-b_2$ |

$L$ = `bias_lags` with Bartlett weights $k_{ts} = 1 - \lvert s-t\rvert/(L+1)$
($L = 0$ is Bai's diagonal $\hat\Omega$), and $M = \max(L, 1)$. On a balanced
panel the formulas are exactly Bai's and Moon–Weidner's. They match `xtife`
to $10^{-8}$ once both use the same $\hat D$ (tests). `xtife` uses
$(M_F X)'(M_F X)/NT$ for $\hat D$; pyife keeps Bai's $Z$. The analytic forms do
not take observation weights.

`bias_correction="jackknife"`, the split-panel jackknife (Fernández-Val &
Weidner 2016), works on any panel:

```text
β̄_units = mean of β̂ on the first and the second half of the units (code order)
β̄_time  = mean of β̂ on the first and the second half of the periods
β̃ = 3 β̂ − β̄_units − β̄_time
```

Time is split into contiguous halves so serial dependence stays intact. Each
half must still have more than $R$ units and periods.

Both report the covariance of the uncorrected estimator, which has the same
limit (Bai Thm. 4). The raw estimate is `params_uncorrected`.

### 4.4 Bootstrap

`cov_type="bootstrap"` draws `reps` panels (default 199) by resampling units with
replacement (duplicates get new labels), refits each with the same settings,
and returns the sample covariance of the draws. Each draw re-estimates
$\Lambda$ and $F$, and a unit keeps its whole time path, so this allows
serial correlation within a unit, like clustering by unit. It is the
nonparametric bootstrap of `fect` and `gsynth`. `seed` defaults to the
estimator's `random_state`.

### 4.5 Choosing $R$

`select_n_factors` in [`selection.py`](../src/pyife/selection.py) fits
$r = 0, \ldots, r_{\max}$ with the same additive effects.

- **Bai & Ng (2002) IC1–IC3**, minimized:
  $\mathrm{IC}_j(r) = \ln V(r) + r\,g_j$ with $V(r) = \mathrm{SSR}(r)/n_{\text{obs}}$,
  $C^2 = \min(N, T)$,
  $g_1 = \frac{N+T}{NT}\ln\frac{NT}{N+T}$,
  $g_2 = \frac{N+T}{NT}\ln C^2$, $g_3 = \ln C^2 / C^2$.
  Matches `xtife::ife_select_r` to $10^{-6}$ (tests).
- **Ahn & Horenstein (2013) ER and GR**, maximized, from the eigenvalues
  $\mu_k = s_k^2/NT$ of the residual at the $r_{\max}$ fit:
  $\mathrm{ER}(k) = \mu_k/\mu_{k+1}$,
  $\mathrm{GR}(k) = \ln\frac{V(k-1)}{V(k)} \big/ \ln\frac{V(k)}{V(k+1)}$ with
  $V(k) = \sum_{j>k}\mu_j$. A mock $\mu_0 = V(0)/\ln\min(N,T)$ lets $R = 0$ win.

IC2 and ER are the usual defaults. When they disagree, prefer the larger
$R$: over-specifying $R$ leaves $\hat\beta$'s limit distribution unchanged
(Moon & Weidner 2015), while under-specifying can bias it.

### 4.6 Tests and prediction

`t_test`, `wald_test`, and `f_test` take a matrix $R$ or a pair $(R, q)$. $R$
may be a DataFrame with coefficient names as columns, so
`pd.DataFrame([{"x1": 1, "x2": -1}])` tests $\beta_1 = \beta_2$. `t_test`
returns a table (estimate, std_err, z, p_value); the joint tests return a
`JointTest` (statistic, pvalue, df_num, df_denom). They use whatever
`cov_type` the result holds. The F test divides the Wald statistic by the
number of restrictions $J$ and uses $(J, \mathrm{df})$ degrees of freedom.

`predict(data)` returns $\hat\mu + \hat\alpha_i + \hat\gamma_t +
\hat\lambda_i'\hat f_t + X_{it}'\hat\beta$ for any row whose unit and period
were in the fit, observed or not. That fills missing cells, and gives
counterfactuals: fit on untreated cells, predict the treated ones (the
`gsynth` / `fect` idea). It does not give prediction intervals yet.

### 4.7 Factor diagnostics

`pyife.factors`:

- `factor_standard_errors`: heteroskedasticity-robust standard errors of
  each $\hat f_t$ and $\hat\lambda_i$ (Bai 2003, Thm. 1–2), from the observed
  cells. They are pointwise bands for the space up to the rotation $H$.
- `varimax`: Kaiser's varimax rotation of $\Lambda$, with $F$ rotated so
  $\Lambda F'$ and $F'F/T = I$ are unchanged. Use it to read factors, not to
  test them.
- `observed_factor_r2`: the $R^2$ of each observed series (fuel price, GDP)
  on all factors, which is rotation invariant (Bai & Ng 2006), and of each
  factor on the observed series.

## 5. Differences from the R reference implementations

| Topic | pyife | `xtife` / `fect` |
|-------|-------|------------------|
| No additive effects | `intercept=True` fits $\mu$ beside the factors (least squares); `False` fits no level | `force="none"`: balanced `ife` and `fect` remove the grand mean first; `ife_unbalanced` fits no level |
| Iteration | Alternating (Bai, after eq. 13) | `xtife`: concentrated (11)–(12). `fect`: alternating |
| Stopping rule | Largest move of $\beta$ or the fitted values < `tol` (§3) | `fect`: $\lVert\Delta\beta\rVert_2$ |
| Factor normalization | Always $F'F/T = I$ | Switches to $\Lambda'\Lambda/N = I$ when $N < T$ |
| OLS solve | Pseudo-inverse of $X$, computed once | `xtife`: normal equations |
| Covariance regressor | Bai's $Z = M_\Lambda X M_F$ | `xtife`: $M_F X$ only, so its SEs run small |
| Bias correction $\hat D$ | $Z'Z/NT$ | `xtife`: $(M_F X)'(M_F X)/NT$ |

Only the intercept row changes $\beta$ at the fixed point.

## 6. Validation

**Unit tests.**

- `tests/test_linear_ls.py` (solver):
  1. $R = 0$, `intercept=False`, no flags: $\beta$ and its covariance equal
     OLS with no intercept.
  2. $R = 0$, both flags: two-way FE recovers $\beta$, $\alpha$, $\gamma$,
     and the intercept.
  3. $K = 0$: $\Lambda F'$ equals the rank-$R$ truncated SVD of $Y$.
  4. $F'F/T = I_R$ and $\Lambda'\Lambda$ diagonal.
  5. Noiseless panels recover $\beta$: complete, missing cells, and missing
     cells with unit or two-way effects.
  6. The intercept recovers the level, on complete and incomplete panels,
     also when $\lambda_i'f_t$ has a nonzero mean (noise-free, exact $\beta$
     and $\mu$), and a longer EM run never has a higher SSR.
  7. The warm-started factor step equals the SVD; SQUAREM reaches the fixed
     point of a slow linear map in a tenth of the plain steps.
  8. Weighted fits: two-way $R = 0$ equals statsmodels WLS with dummies, and
     fits with weights spread over six orders of magnitude meet their
     first-order conditions.
- `tests/test_linear_projection.py`:
  1. Balanced $Z$ equals Bai's $Z_i$ written with $a_{ik}$ (no level, unit,
     two-way).
  2. $R = 0$, two-way: $Z$ is the within transform.
  3. Unbalanced $Z$ is orthogonal to every tangent direction on the observed
     cells, and projecting twice changes nothing.
- `tests/test_linear_bias.py`:
  1. Every correction returns the true $\beta$ on noiseless panels (balanced,
     unbalanced, `bias_lags > 0`, dynamic).
  2. On a balanced panel the general code equals Bai's eq. (23)–(24).
  3. Against `xtife`: balanced and unbalanced numerators, the HAC $c$, and the
     dynamic $b_1$ agree to $10^{-8}$ (needs R).
- `tests/test_covariance.py`:
  1. $R = 0$: `nonrobust`, `HC0`, `HC1`, `cluster` (unit, another column,
     two-way), and `hac-panel` equal statsmodels' OLS covariances exactly.
  2. `hac-groupsum` equals Driscoll–Kraay written out by hand, and the cluster
     and Newey–West meats equal statsmodels' `S_crosssection`, `S_hac_simple`,
     and `S_nw_panel`.
  3. The bootstrap is reproducible and close to clustering by unit at $R = 0$.
  4. Shuffling the rows of an unbalanced panel leaves `cluster`, `hac-panel`,
     and `hac-groupsum` unchanged.
- `tests/test_results.py`: labels, `tidy`, fit statistics, warnings, weights
  (weights of 1, WLS at $R = 0$, near-zero weights act like missing cells),
  starts, `predict`, and hypothesis tests.
- `tests/test_estimators.py`: settings are checked, planned methods raise,
  and the summary table lines up.
- `tests/test_factors.py`: factor standard errors, varimax, and observed-factor
  $R^2$.
- `tests/test_selection.py`: strong two-factor panels select 2, noise selects
  0, hand-computed ER/GR, and IC1–IC3 equal `xtife::ife_select_r` (needs R).
- `tests/test_plotting.py`: each plot draws and returns its axes.

**Monte Carlo** ([benchmarks/README.md](../benchmarks/README.md)). One Python
DGP feeds pyife, `xtife`, and `fect`. The report gives bias, RMSE, sampling
SD, mean SE, coverage, and fit time per design and estimator.

```bash
uv run python benchmarks/benchmark.py   # report: benchmarks/output/report.md
```

## 7. Not implemented

| Feature | Reference | Note |
|---------|-----------|------|
| Dynamic estimator | Moon & Weidner (2017) | `"dynamic"` corrects the bias of the static estimator; the extra $M_\Lambda$ projection of `xtife` `method="dynamic"` is not implemented |
| Nuclear-norm and two-step | Moon & Weidner (2018) | Planned |
| Prediction intervals | | `predict` returns point predictions |

## References

- Bai, J. (2009). Panel data models with interactive fixed effects.
  *Econometrica* 77(4), 1229–1279.
  [PDF](papers/bai-2009-panel-interactive-fixed-effects.pdf).
  Model eq. (1), (5). Normalization (6)–(7). Objective (8). Factor step
  (9)–(12). Alternating scheme: paragraph after (13). Unbalanced: Remark 3
  and Supplemental Material. $Z$ and $D(F)$: §4, §6. Variance: Theorem 2–4,
  Corollary 1. Bias: Theorem 3, §7 eq. (21)–(24), Theorem 4. Additive plus
  interactive effects: §8, eq. (26)–(29).
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust inference
  with multiway clustering. *Journal of Business & Economic Statistics*
  29(2), 238–249.
- Kiers, H. A. L. (1997). Weighted least squares fitting using ordinary
  least squares algorithms. *Psychometrika* 62(2), 251–266.
- Varadhan, R., & Roland, C. (2008). Simple and globally convergent methods
  for accelerating the convergence of any EM algorithm. *Scandinavian
  Journal of Statistics* 35(2), 335–353. SQUAREM.
- Fernández-Val, I., & Weidner, M. (2016). Individual and time effects in
  nonlinear panel models with large N, T. *Journal of Econometrics* 192(1),
  291–312. Split-panel jackknife.
- Ahn, S. C., & Horenstein, A. R. (2013). Eigenvalue ratio test for the
  number of factors. *Econometrica* 81(3), 1203–1227.
- Su, L., Wang, F., & Wang, Y. (2025). Unbalanced panel models with
  interactive fixed effects. [PDF](papers/su-wang-wang-2025-unbalanced-ife.pdf).
- Bai, J. (2003). Inferential theory for factor models of large dimensions.
  *Econometrica* 71(1), 135–171.
- Bai, J., & Ng, S. (2006). Evaluating latent and observed factors in
  macroeconomics and finance. *Journal of Econometrics* 131, 507–537.
- Bai, J., & Ng, S. (2002). Determining the number of factors in approximate
  factor models. *Econometrica* 70(1), 191–221.
- Moon, H. R., & Weidner, M. (2015, 2017, 2018). See
  [papers/README.md](papers/README.md).
- `xtife`, `R/ife.R`: `.demean_panel`, `.ife_fit`, `.ife_fe_em_unb`,
  `.ife_se`, `.bias_correct`. <https://github.com/Rickchen0910/xtife>
- `fect`, `src/ife.cpp` `beta_iter`, `src/fe_sub.cpp` `panel_factor`.
  <https://github.com/xuyiqing/fect>
