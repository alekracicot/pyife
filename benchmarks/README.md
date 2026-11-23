# Benchmarks

Monte Carlo for the linear interactive fixed effects model
([method](../docs/linear_ife.md)). One Python DGP feeds every estimator, and
each estimator fits the same draws.

```bash
uv sync                                                    # matplotlib comes with the dev group
uv run python benchmarks/benchmark.py --list               # designs and suites
uv run python benchmarks/benchmark.py --suite smoke --reps 20
uv run python benchmarks/benchmark.py --suite core --reps 100
uv run python benchmarks/benchmark.py --design miss20_unit twoway_fe --reps 200
uv run python benchmarks/report.py benchmarks/output/core  # rebuild the report only
```

`core` runs all 16 designs and takes a few minutes with R. Read the result in
`benchmarks/output/<suite>/report.md`.

## Files

| File | Role |
|------|------|
| `dgp.py` | The data-generating process (`LinearIFEDGP`) |
| `designs.py` | Named designs and suites. Add a design here |
| `benchmark.py` | Simulates, fits every estimator, writes the run folder |
| `report.py` | Summary tables, agreement, `report.md`, `overview.png` |
| `r/fit_linear_ife.R` | Fits all replications of a design with `xtife` or `fect`, in one R call |

## Design

```text
X_it = x_loading * (lambda_i' f_t) + eta_it
Y_it = X_it' beta + alpha_i + gamma_t + lambda_i' f_t + epsilon_it
```

`lambda_i`, `f_t`, `eta_it` are standard normal; `epsilon_it` has SD
`sigma`. `alpha_i` and `gamma_t` are drawn only when the design asks for
them, and the same choice goes to every estimator (`force` in R).
`x_loading` makes the regressor correlate with the factors, so ignoring the
factors biases `beta`.
`missing_rate` drops cells at random but keeps at least one cell per unit and
per period. Replication `r` uses seed `seed + r` in every design.

## Estimators

| Name | What it is |
|------|------------|
| `linear_ife` | `LinearIFE(method="ls")` with the design's `R` and additive effects, and the default `intercept=True` |
| `xtife` | `xtife::ife(method="static", bias_corr=FALSE)`, or `ife_unbalanced` with missing cells. Homoskedastic SE |
| `fect` | `fect::interFE`, point estimate only |

R estimators need `Rscript` and the packages `xtife` and `fect`. If either is
missing, its rows record the error and the run continues.

## Run folder

| File | Content |
|------|---------|
| `results.csv` | One row per design, replication, estimator, and coefficient |
| `designs.csv` | Settings of each design |
| `run.json` | Reps, seed, tolerances, package versions |
| `summary.csv` | Bias, RMSE, SD, mean SE, SE/SD, coverage, failures, time, iterations |
| `agreement.csv` | Each estimator against `xtife` on the same draws |
| `report.md` | All tables plus the figure. The same tables print to the console |
| `overview.png` | RMSE, coverage, SE/SD, and time across designs |

## Reading the report

- **Bias, RMSE**: of `beta_hat - beta` over replications.
- **Coverage**: share of replications where `beta` is inside
  `beta_hat ± 1.96 SE`. Should be 0.95.
- **SE / SD**: mean reported SE divided by the sampling SD of `beta_hat`.
  Should be 1; below 1 means the SEs are too small.
- **Agreement**: largest `|beta_hat - beta_hat_xtife|` across replications,
  as a share of `xtife`'s sampling SD. Near zero means the two found the
  same estimate. On `miss20` and `miss40` (missing cells, no additive
  effects) `xtife::ife_unbalanced` drops the grand mean even with
  `force = "none"`, while `linear_ife` and `fect` keep it; those two agree
  to about 1e-8 there.
- **Time**: median per fit, in milliseconds. R times exclude R startup and
  have 1 ms resolution.

A `*` marks a value outside Monte Carlo error: bias more than two Monte Carlo
standard errors from zero, coverage outside `0.95 ± 2·sqrt(0.95·0.05/reps)`,
SE/SD outside `1 ± 2/sqrt(2(reps − 1))`, or agreement above 0.05.
