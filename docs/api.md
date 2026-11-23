# API

What you can call today. Everything here is implemented. The last section
lists the names that exist but raise `NotImplementedError`.

```python
from pyife import PanelData, LinearIFE

panel = PanelData.from_long(df, unit="firm", time="year", outcome="y", covariates=["x1", "x2"])
fit = LinearIFE(n_factors=2, additive_unit_fe=True, additive_time_fe=True).fit(panel)
print(fit.summary())
```

```text
Interactive Fixed Effects Results
============================================================
Model:           LinearIFE
N units:         50
T periods:       40
Observations:    1803
Factors (R):     2
Balanced:        False
Intercept:       -0.1844
------------------------------------------------------------
            coef    std err          z      P>|z|
              x1     0.9823     0.0239    41.0502     0.0000
              x2    -0.5120     0.0248   -20.6809     0.0000
============================================================
```

## `PanelData`

A long-format panel: one row per observed `(i, t)`. A missing row means the
cell is not observed. A NaN in an observed row is an error.

```python
PanelData.from_long(
    data,                      # DataFrame or dict of columns
    *,
    unit, time, outcome,       # column names
    covariates=(),             # regressor columns
    exposure=None,             # count-model exposure column
    log_exposure=False,        # True if exposure is already log(o_it)
    weights=None,              # observation weight column
)
```

| Member | Returns |
|--------|---------|
| `n_obs`, `n_units`, `n_times`, `n_covariates` | Sizes |
| `units`, `times` | Labels in code order (units by first appearance, times sorted) |
| `is_balanced`, `balance_ratio` | Whether all $N \times T$ cells are observed, and the share that are |
| `y`, `X`, `exposure`, `weights` | Long arrays in row order. `exposure` is $\log o_{it}$ |
| `unit_codes`, `time_codes` | Integer code of each row |
| `observation_mask()` | Boolean $N \times T$ |
| `to_dense(values, fill=nan)` | Scatter a long array to $N \times T$ or $N \times T \times K$ |
| `to_dense_outcome()`, `to_dense_covariates()`, `to_dense_offset()` | Dense views of `y`, `X`, `exposure` |
| `demean(values, *, unit, time, intercept, weights, return_info)` | Within transform. Same type as the input (array, Series, DataFrame) |
| `restore(demeaned, info)` | Inverse of `demean` |

`demean` follows `linearmodels`' `PanelData.demean`. Two-way demeaning is
exact on a balanced panel. On an unbalanced panel it alternates unit and time
means until they converge.

## `LinearIFE`

```python
LinearIFE(
    n_factors=1,               # R; 0 gives pooled OLS or the FE within estimator
    *,
    method="ls",               # only "ls" is implemented
    intercept=True,            # μ; unit or time effects already contain it
    additive_unit_fe=False,    # α_i
    additive_time_fe=False,    # γ_t
    max_iter=1000,
    tol=1e-8,                  # on max |Δβ|
)
```

- `fit(panel) -> IFEResults`. Also stored on `results_`.
- `summary()` prints the last fit.
- `get_params()` and `set_params(**params)` work as in scikit-learn.

The intercept is a flag, not a column of ones in `X`: a constant regressor
is not identified next to the factors. Method details are in
[linear_ife.md](linear_ife.md).

## `IFEResults`

| Attribute | Shape | Meaning |
|-----------|-------|---------|
| `params` | `(K,)` | $\hat\beta$ |
| `cov_params` | `(K, K)` or None | Homoskedastic covariance of $\hat\beta$ |
| `loadings` | `(N, R)` | $\hat\Lambda$ |
| `factors` | `(T, R)` | $\hat F$, with $F'F/T = I$ |
| `intercept` | float or None | $\hat\mu$ |
| `unit_fe`, `time_fe` | `(N,)`, `(T,)` or None | Centered $\hat\alpha$, $\hat\gamma$ |
| `fit_meta` | dict | `ssr`, `n_iter`, `converged`, `method` |
| `param_names` | | Covariate names |
| `summary()` | | Coefficient table |

## Not implemented

These names exist so the interface is fixed. Calling them raises
`NotImplementedError`.

| Name | Planned method |
|------|----------------|
| `LinearIFE(method="nuclear")`, `LinearIFE(method="two_step")` | Moon & Weidner (2018) |
| `NonlinearIFE(link=...)` | Chen, Fernández-Val & Weidner (2021); Zeleneev & Zhang (2025) |
| `PoissonIFE` | Same, with `link="poisson"` and the exposure offset |
| `IFEEstimator.predict` | |
| `IFEEstimator.average_partial_effects` | Chen, Fernández-Val & Weidner (2021) |
