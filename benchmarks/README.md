# Benchmarks

Monte Carlo for the linear interactive fixed effects model
([method](../docs/linear_ife.md)). One Python DGP feeds every estimator, and
each estimator fits the same draws.

```bash
uv run python benchmarks/benchmark.py                 # standard suite, 50 reps, about a minute
uv run python benchmarks/benchmark.py --suite smoke --reps 20 --extras-reps 0
uv run python benchmarks/benchmark.py --suite core --reps 200
uv run python benchmarks/benchmark.py --design miss20_unit twoway_fe --reps 100
uv run python benchmarks/benchmark.py --design ar1 --estimators linear_ife,linear_ife_boot
uv run python benchmarks/benchmark.py --suite solver --estimators linear_ife,linear_ife_nn,xtife
uv run python benchmarks/benchmark.py --suite solver --estimators linear_ife,nuclear_norm,fect_mc
uv run python benchmarks/benchmark.py --list          # designs and suites
```

Every run writes one file, `benchmarks/output/report.md` (`--out` to move
it), and prints its first three sections:

1. **pyife against R**: each pyife estimator next to its R reference on the
   same draws, each scored against the true β (mean estimate, RMSE, coverage
   of its own 95% interval), with median time, non-convergence, and a plain
   verdict (pyife, tie, or R) for accuracy and speed.
2. **Failures and non-convergence**: every estimator, pyife or R, that
   failed on a draw or stopped at `--max-iter`.
3. **Statistical flags**: where a pyife estimator is biased, covers badly,
   or has SEs off scale, beyond Monte Carlo error.

Designs run in parallel (`--jobs`, default all cores). Fits stop after
`--max-iter 200` iterations; fits that stop early still count, and the
report gives their share. `--extras-reps 20` sets the draws for the studies
in `extras.py`; 0 skips them.

| Suite | Designs |
|-------|---------|
| `standard` | Default. One design per thing that can go wrong: 18 designs |
| `smoke` | `baseline`, `twoway_fe`, `miss20_twoway` |
| `core` | The 16 point-estimate designs, `baseline` to `miss20_twoway` |
| `inference` | `baseline` and the nine designs for bias corrections and standard errors |
| `features` | `baseline`, weights, dynamic panel, missing not at random |
| `solver` | `baseline`, `strong_x`, a weak factor, a wrong `R`, four factors, a slope per unit |
| `all` | Everything |

## Large panels

`scale.py` times large panels where units enter and exit, such as airline
routes, against `xtife` and `fect` on the same draws. It prints a table and
writes nothing. The R columns need `Rscript` with `xtife` and `fect`.

```bash
uv run python benchmarks/scale.py --t 52 150 300 --reps 3
```

Each panel has 2,500 units, two factors, and unit and time effects. Each
unit is active over its own window, with 5% random gaps besides.

## Files

| File | Role |
|------|------|
| `dgp.py` | The data-generating process (`LinearIFEDGP`) |
| `designs.py` | Named designs and suites. Add a design here |
| `benchmark.py` | Simulates, fits every estimator, runs designs in parallel, writes the report |
| `extras.py` | Choosing R, factor bands, imputation; one design per call |
| `scale.py` | Time and memory on large panels with entry and exit |
| `report.py` | Flags, summary tables, agreement, `report.md` |
| `r/fit_linear_ife.R` | Fits all replications of a design with `xtife` or `fect`, in one R call |

## Design

```text
X_it = x_loading * (lambda_i' f_t)
       + x_unit_loading * sum_r lambda_ir + x_time_loading * sum_r f_tr + eta_it
Y_it = X_it' beta + alpha_i + gamma_t + lambda_i' f_t + epsilon_it

epsilon_it = sigma * s_i * g_t * u_it
s_i = exp(hetero_unit * lambda_i1 / 2)
g_t = exp(hetero_time * f_t1 / 2)
```

`lambda_i` and `f_t` are standard normal. `eta_it` and `u_it` have variance 1
and follow an AR(1) over time within each unit with coefficient `ar1` and a
stationary start; at `ar1 = 0` they are iid standard normal. `alpha_i` and
`gamma_t` are drawn only when the design asks for them, and the same choice
goes to every estimator (`force` in R).
`x_loading` makes the regressor correlate with the factors, so ignoring the
factors biases `beta`.

The other knobs default to 0 or None, draw no extra random numbers, and leave the
`core` draws unchanged. They target inference, following Bai (2009, §7; his §11
simulation uses `X_it = c lambda_i' f_t + iota' lambda_i + iota' f_t + eta_it`):

| Knob | Effect |
|------|--------|
| `x_time_loading` + `hetero_unit` | Noise variance rises with `lambda_i1` and `X` loads on `f_t`: bias `B / N` |
| `x_unit_loading` + `hetero_time` | Noise variance rises with `f_t1` and `X` loads on `lambda_i`: bias `C / T` |
| `ar1` | `X` and the noise are serially correlated: iid and heteroskedastic SEs are too small |
| `cell_hetero` | Each cell's noise SD is scaled by `h_it`; the panel gets precision weights `w = 1 / h²`: WLS beats unweighted LS |
| `lag_y` | `Y` depends on its own lag, which becomes the regressor `ylag`; the first period is dropped: Nickell-type `O(1/T)` bias |
| `missing_on_shock` | Cells with bad shocks drop out more often: missing not at random, so every estimator is biased |
| `trend_group` + `x_trend_loading` | Groups of this size get their own linear and quadratic trends, in `Y` and as controls in `X`; `X` trends with them. Size 1 is unit trends, which both corrections refuse |
| `factor_strength` | Scales the last factor's loadings; at 0.3 that factor is near the noise level. None: full strength |
| `fit_r` | Every estimator, pyife and R, fits this many factors instead of the true `R`. None: the true `R` |
| `unit_slope_sd` | The slope on `x1` differs by unit, `beta_i = beta_1 + unit_slope_sd · N(0, 1)`, from the stream `default_rng([seed, 2])`; the panel carries `x1_0 .. x1_{N-1}`, `x1` times each unit's indicator, instead of `x1`. Both corrections refuse |

The variance rises with the loading itself: a symmetric function of
`lambda_i`, such as `lambda_i^2`, would leave `B` at zero.
`missing_rate` drops cells at random but keeps at least one cell per unit and
per period. Replication `r` uses seed `seed + r` in every design.

## Estimators

| Name | What it is |
|------|------------|
| `linear_ife` | `LinearIFE(method="ls")` with the design's `R` and additive effects, the default `intercept=True`, and `cov_type="nonrobust"` |
| `linear_ife_hc1` | Same `β̂`, `cov_type="HC1"` |
| `linear_ife_cluster` | Same `β̂`, `cov_type="cluster"` (by unit) |
| `linear_ife_boot` | Same `β̂`, `cov_type="bootstrap"`, 99 unit draws seeded by the draw's seed. Opt-in: not in the default list |
| `linear_ife_bc` | `bias_correction="analytic"` (Bai 2009; Su, Wang & Wang 2025 with missing cells), `cov_type="HC1"` |
| `linear_ife_dyn` | `bias_correction="dynamic"`, `bias_lags=1` (adds Moon & Weidner 2017's predetermined-regressor term), `cov_type="HC1"` |
| `linear_ife_unweighted` | `linear_ife` with the panel's weight column dropped; differs from `linear_ife` only on weighted designs |
| `linear_ife_jk` | `bias_correction="jackknife"` (split panel), `cov_type="HC1"` |
| `linear_ife_nn` | `linear_ife` with `start="nuclear"`: least squares from the nuclear norm regression `β` (Moon & Weidner 2018). Opt-in: equal to `linear_ife` on every `solver` design but `strong_x`, where it lands in pooled OLS's local optimum |
| `nuclear_norm` | The raw nuclear norm regression `β` at the default penalty `τ = σ̂(√N + √T)` (Moon & Weidner 2018), no SE. Opt-in: biased by its penalty, a check of the solver against `fect_mc` |
| `xtife` | `xtife::ife(method="static", bias_corr=FALSE)`, or `ife_unbalanced` with missing cells. Homoskedastic SE |
| `xtife_bc` | The same with `bias_corr=TRUE` and `se="robust"` |
| `fect` | `fect::interFE`, point estimate only |
| `fect_mc` | `fect::fect(method="mc")` at `nuclear_norm`'s penalty, `λ = τ / (N T)`, point estimate only. fect needs a treated cell, so the last row of each draw is marked treated and leaves the fit. Opt-in |

R estimators need `Rscript` and the packages `xtife` and `fect`. If either is
missing, its rows record the error and the run continues. Covariance variants reuse
`linear_ife`'s fit. An estimator runs only where it applies: the analytic
corrections and `nuclear_norm` skip weighted designs, `linear_ife_dyn` runs on `dynamic`, and
`linear_ife_unweighted` on weighted designs. Both corrections skip unit trends
and unit slopes, which they refuse, and the R estimators skip unit slopes. The report leaves
the covariance variants out of the bias and RMSE tables, since they share
`β̂` with `linear_ife`.

## Reading the report

- **Bias, RMSE**: of `beta_hat - beta` over replications.
- **Coverage**: share of replications where `beta` is inside
  `beta_hat ± 1.96 SE`. Should be 0.95.
- **SE / SD**: mean reported SE divided by the sampling SD of `beta_hat`.
  Should be 1; below 1 means the SEs are too small.
- **Unit slopes**: the N slopes on `x1` are scored as two rows. `x1_mean` is
  their average, with SE `sqrt(a'Va)` for `a = 1/N`. `x1_unit` pools every
  unit's slope, so its Monte Carlo bands count `N × reps` values and are tight.
- **Agreement**: largest `|beta_hat - beta_hat_ref|` across replications,
  as a share of the reference's sampling SD. Near zero means the two found
  the same estimate. On `miss20` and `miss40` (missing cells, no additive
  effects) `xtife::ife_unbalanced` drops the grand mean even with
  `force = "none"`, while `linear_ife` and `fect` keep it (see the
  `fect vs xtife` column). `linear_ife_bc` and `xtife_bc` are expected to
  differ: pyife builds the bias from Bai's `Z = M_Λ X M_F`, xtife from
  `M_F X` only. `nuclear_norm` and `fect_mc` agree to about 1e-4, from
  fect's one treated cell, except on `level` and `level_miss20` (no additive
  effects, `Γ` with a mean): fect sets the grand mean to `mean(Y - Xβ)`,
  while `nuclear_norm` fits it jointly with `Γ` and reaches a lower penalized
  objective. On `unit_trends` and `group_trends` fect stops at `max_iter`.
- **Time**: median per fit, in milliseconds. R times exclude R startup and
  have 1 ms resolution.

A `*` marks a value outside Monte Carlo error: bias more than two Monte Carlo
standard errors from zero, coverage outside `0.95 ± 2·sqrt(0.95·0.05/reps)`,
SE/SD outside `1 ± 2/sqrt(2(reps − 1))`, or agreement above 0.05.
