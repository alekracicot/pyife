# Benchmarks

Monte Carlo for the linear interactive fixed effects model
([method](../docs/linear_ife.md)). One Python
data-generating process feeds every estimator. The results table is the only
input to the summary and the graphs.

The design is

```text
X_it = x_loading * (lambda_i' f_t) + eta_it
Y_it = X_it' beta + alpha_i + gamma_t + lambda_i' f_t + epsilon_it
```

`x_loading` is the endogeneity knob. `alpha_i` and `gamma_t` are drawn only
when the matching flag is on, and that same choice is passed to every
estimator as `force` (`none`, `unit`, `time`, or `two-way`). The flags add
those effects beside the `R` interactive factors. Two-way fixed effects are
the special case `--r 0 --additive-unit-fe --additive-time-fe`.

`--missing-rate` drops that share of cells at random and keeps at least one
cell in every unit and every time. `xtife` then calls `ife_unbalanced`.
`fect::interFE` takes its own unbalanced path. `ols` uses the observed rows.

Estimators, in one result schema:

| Name | What it is |
|------|------------|
| `ols` | Slopes from ordinary least squares with an intercept |
| `linear_ife` | `LinearIFE(method="ls")`, alternating least squares. Homoskedastic standard errors. Missing cells are filled with the current fit; additive effects on an incomplete panel are re-estimated on that grid |
| `xtife` | Bai (2009) least squares, raw coefficient (`bias_corr = FALSE`) and homoskedastic SE |
| `fect` | `interFE` point estimate. Bootstrap standard errors are left off |

`seconds` is fit time only. It excludes data generation and, for R, package load.

```bash
uv run python benchmarks/benchmark.py --reps 20
uv run python benchmarks/benchmark.py --n 50 --t 50 --r 2 --beta 1 3 --reps 100
uv run python benchmarks/report.py benchmarks/output/linear_ife.csv
```

Run `uv sync` first; matplotlib comes with the dev group. R estimators need
`Rscript` plus the packages `xtife` and `fect`. A missing
package is written on that estimator's rows.

Outputs land in `benchmarks/output/`:

* `linear_ife.csv` — one row per replication, estimator, and coefficient
* `linear_ife_summary.csv` — bias, RMSE, sampling SD, mean SE, coverage, fail rate, median time
* `linear_ife_error.png` — sampling distribution of `beta_hat - beta`
* `linear_ife_time.png` — fit time
* `linear_ife_se.png` — mean reported SE against the sampling SD
