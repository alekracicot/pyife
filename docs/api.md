# API

What you can call. How each part works, with references: [linear_ife.md](linear_ife.md).

```python
import numpy as np
import pandas as pd

from pyife import LinearIFE, PanelData

rng = np.random.default_rng(0)
firms, years = np.meshgrid(np.arange(50), np.arange(2000, 2040), indexing="ij")
common = rng.normal(size=(50, 2)) @ rng.normal(size=(2, 40))  # λ_i' f_t
x1 = rng.normal(size=(50, 40)) + common
x2 = rng.normal(size=(50, 40))
y = 1.0 * x1 - 0.5 * x2 + rng.normal(size=(50, 1)) + rng.normal(size=(1, 40)) + common
y = y + rng.normal(size=(50, 40))
df = pd.DataFrame(
    {
        "firm": firms.ravel(),
        "year": years.ravel(),
        "y": y.ravel(),
        "x1": x1.ravel(),
        "x2": x2.ravel(),
    }
).sample(frac=0.9, random_state=0)  # 10% of firm-years missing

panel = PanelData(df, unit="firm", time="year", outcome="y", covariates=["x1", "x2"])
fit = LinearIFE(
    n_factors=2,
    additive_unit_fe=True,
    additive_time_fe=True,
    cov_type="cluster",
    cov_kwds={"groups": "firm"},
).fit(panel)
print(fit.summary())
```

```text
Interactive Fixed Effects Results
============================================================
Model:           LinearIFE
N units:         50
T periods:       40
Observations:    1800
Factors (R):     2
Balanced:        False
Intercept:       0.0840
R-squared:       0.9238
Factor shares:   0.435, 0.268
Covariance:      cluster (groups=firm)
Converged:       True (21 iter)
------------------------------------------------------------
                       coef    std err          z      P>|z|
              x1     0.9941     0.0232    42.9089     0.0000
              x2    -0.5296     0.0244   -21.7049     0.0000
============================================================
```

## `PanelData`

A long-format panel: one row per observed `(i, t)`. A missing row means the
cell is not observed. A NaN in an observed row is an error.

```python
PanelData(
    data,                      # DataFrame or dict of columns
    *,
    unit, time, outcome,       # column names
    covariates=(),             # regressor columns
    weights=None,              # observation weight column
)
```

| Member | Returns |
|--------|---------|
| `n_obs`, `n_units`, `n_times`, `n_covariates` | Sizes |
| `units`, `times` | Labels in code order (units by first appearance, times sorted) |
| `is_balanced`, `balance_ratio` | Whether all $N \times T$ cells are observed, and the share that are |
| `y`, `X`, `weights` | Long arrays in row order |
| `unit_codes`, `time_codes` | Integer code of each row |
| `observation_mask()` | Boolean $N \times T$ |
| `to_dense(values, fill=nan)` | Scatter a long array to $N \times T$ or $N \times T \times K$; `to_dense(panel.y)` is the outcome grid |
| `demean(values, *, unit, time, intercept, weights)` | Within transform of a long array |
| `subset(rows)` | Panel of selected rows (mask or positions); codes are rebuilt |
| `with_frame(frame)` | Panel of another table with the same column roles |


## `LinearIFE`

```python
LinearIFE(
    n_factors=1,               # R; 0 gives pooled OLS or the FE within estimator
    *,
    intercept=True,            # μ; unit or time effects already contain it
    additive_unit_fe=False,    # α_i
    additive_time_fe=False,    # γ_t
    cov_type="nonrobust",      # nonrobust | HC0 | HC1 | cluster | hac-panel | hac-groupsum | bootstrap | None
    cov_kwds=None,             # e.g. {"groups": "route"}, {"groups": ["route", "week"]}, {"maxlags": 4}, {"reps": 199}
    bias_correction=None,      # None | "analytic" | "dynamic" | "jackknife"
    bias_lags=0,               # serial correlation lags in the analytic correction
    start="best",              # "best" | "ols" | "zero" | "nuclear" | array: starting β
    max_iter=1000,             # most solver sweeps
    tol=1e-8,                  # stop when a sweep moves β and the fit by less
    random_state=None,         # default bootstrap seed
)
```

The model is a frozen dataclass of settings. Use
`dataclasses.replace(model, n_factors=3)` for a copy with other settings.

- `fit(panel) -> IFEResults`. The model itself does not change. A panel with
  a weight column gives weighted least squares. Hitting `max_iter` emits
  `pyife.ConvergenceWarning`. A covariate that is collinear with the others,
  or constant within the additive effects, raises `ValueError`. The solvers:
  [method §2](linear_ife.md#2-estimation).
- `scores_and_bread(results)` returns the per-observation scores and the
  bread that every covariance is built from.
- `df_resid(panel)` counts the residual degrees of freedom.

`cov_type` and `cov_kwds` follow statsmodels. `groups` names one or two
columns of the panel's table (default: the unit column). Every covariance
uses Bai's $Z$ and the IFE degrees of freedom:
[method §3](linear_ife.md#3-standard-errors). Bias corrections:
[method §4](linear_ife.md#4-bias-correction). They raise `ValueError` when a
covariate is identified by about one unit or period, such as a unit trend
in `X`.

## `IFEResults`

Names follow statsmodels. Coefficient output is labeled by covariate.

| Member | Type | Meaning |
|--------|------|---------|
| `params` | Series | $\hat\beta$, bias-corrected if asked |
| `bse`, `tvalues`, `pvalues` | Series | Standard errors, $z$, two-sided normal p-values |
| `cov_params()` | DataFrame | Covariance of type `cov_type` (NaN when there is none) |
| `conf_int(alpha=0.05)` | DataFrame | `lower`, `upper` per coefficient |
| `tidy(alpha=0.05)` | DataFrame | `estimate`, `std_err`, `z`, `p_value`, `ci_lower`, `ci_upper` |
| `get_robustcov_results(cov_type, **cov_kwds)` | IFEResults | Same fit, another covariance |
| `t_test(r)` | DataFrame | `estimate`, `std_err`, `z`, `p_value` per restriction. `r` is `R` or `(R, q)`; `R` may be a DataFrame with coefficient names as columns |
| `wald_test(r)`, `f_test(r)` | `JointTest` | `statistic`, `pvalue`, `df_num`, `df_denom` |
| `predict(data=None)` | Series | $\hat\mu + \hat\alpha_i + \hat\gamma_t + \hat\lambda_i'\hat f_t + X'\hat\beta$ for any cell of known unit and period |
| `cov_type`, `cov_kwds`, `bias_correction` | | What was computed |
| `resid`, `fittedvalues` | `(n_obs,)` | On the observed rows, in panel row order |
| `nobs`, `df_resid`, `ssr`, `scale`, `rsquared` | | Fit statistics (weighted with weights); $R^2$ counts $X\beta$, effects, and factors |
| `weights` | `(n_obs,)` | Observation weights, ones without them |
| `loadings`, `factors` | `(N, R)`, `(T, R)` | $\hat\Lambda$, $\hat F$ with $F'F/T = I$ |
| `loadings_frame()`, `factors_frame()` | DataFrame | The same, indexed by unit and period labels |
| `intercept` | float or None | $\hat\mu$ |
| `unit_fe`, `time_fe` | `(N,)`, `(T,)` or None | Centered $\hat\alpha$, $\hat\gamma$ |
| `singular_values` | `(min(N, T),)` | Of $Y - X\hat\beta$ net of additive effects |
| `factor_shares` | `(R,)` | Each factor's share of that variance |
| `n_factors` | int | $R$ |
| `n_iter`, `converged` | int, bool | Solver sweeps, and whether it met `tol` |
| `params_uncorrected` | Series or None | $\hat\beta$ before the bias correction |
| `summary()` | str | Coefficient table and fit details |

## `select_n_factors`

```python
choice = select_n_factors(
    panel,
    r_max=None,                # default min(8, min(N, T) // 2)
    *,
    intercept=True, additive_unit_fe=False, additive_time_fe=False,
    tol=1e-8, max_iter=1000,
    cv_folds=0, random_state=None,   # cv_folds >= 2 adds a CV column (as in fect)
)
choice.table      # one row per r: ssr, V, IC1, IC2, IC3, ER, GR, converged
choice.selected   # {"IC1": 2, "IC2": 2, "IC3": 2, "ER": 2, "GR": 2}
print(choice.summary())
```

Fits `LinearIFE` for `r = 0 .. r_max` and scores each `r`:
[method §5](linear_ife.md#5-choosing-r). IC2 and ER are the usual defaults.

## Factor diagnostics

```python
from pyife import factor_standard_errors, observed_factor_r2, varimax

factor_se, loading_se = factor_standard_errors(fit)  # pointwise bands, labeled like the frames
loadings, factors = varimax(fit)  # rotated; Λ F' unchanged
r2 = observed_factor_r2(fit, macro)  # macro: DataFrame indexed by period
r2.observed  # R² of each observed series on the factors (rotation invariant)
r2.factors  # R² of each factor on the observed series
```

Details: [method §6](linear_ife.md#6-factor-diagnostics).

## `pyife.plotting`

Needs matplotlib, the `plot` extra: `uv sync --extra plot` in a checkout, or
`uv add "pyife[plot] @ git+https://github.com/alekracicot/pyife"`.
Each function draws on `ax` (a new figure when None) and returns the axes.

| Function | Draws |
|----------|-------|
| `plot_factors(results, ax=None, bands=False, alpha=0.05)` | Each factor over time, labeled with its variance share; optional confidence bands |
| `plot_loadings(results, components=(0, 1), ax=None, labels=None)` | One dot per unit; `labels` = n farthest units or a list |
| `plot_scree(results, ax=None, max_components=None)` | Variance share per component, with the chosen $R$ marked |
| `plot_observation_pattern(panel, ax=None, sort=True)` | Observed and missing cells; sorted units show entry and exit |
| `plot_unit_fit(results, unit, ax=None)` | Actual and fitted $Y$ for one unit, with unobserved periods shaded |

Factors are identified only up to rotation: read the space they span, not
one factor alone.
