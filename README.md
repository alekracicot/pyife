# pyife

**Interactive fixed effects** (IFE) panel regression for large, incomplete
panels, such as airline routes that open and close, with robust inference.

$$
Y_{it} = X_{it}'\beta + \alpha_i + \gamma_t + \lambda_i' f_t + \varepsilon_{it}
$$

**Status.** Linear IFE by least squares (Bai 2009) is implemented:
`LinearIFE(method="ls")` handles balanced and unbalanced panels, observation
weights, and optional additive unit and time effects. It reports nonrobust,
heteroskedasticity-robust, one- or two-way clustered, HAC, Driscoll–Kraay, or
bootstrap standard errors, offers analytic, dynamic, and jackknife bias
corrections, and comes with factor-number selection, factor diagnostics, and
plots. On a 2,500 × 300 panel with 42% of cells missing it fits in about 3 s,
against about 55 s for R's `fect` ([benchmarks](benchmarks/README.md)).
Nuclear-norm and nonlinear (Poisson, logit) models are planned. See the
[status table](docs/README.md#status).

## Install

Requires Python ≥ 3.10. pyife is not on PyPI yet; install from GitHub:

```bash
uv add "pyife @ git+https://github.com/alekracicot/pyife"          # or: pip install git+https://...
uv add "pyife[plot] @ git+https://github.com/alekracicot/pyife"    # with matplotlib for plots
```

For development, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync            # the package plus the dev group: pytest, ruff, matplotlib
uv run pytest
```

## Example

```python
from pyife import LinearIFE, PanelData, select_n_factors

panel = PanelData.from_long(df, unit="firm", time="year", outcome="y", covariates=["x1", "x2"])
choice = select_n_factors(panel, r_max=6)  # Bai–Ng and Ahn–Horenstein criteria
fit = LinearIFE(
    n_factors=2,
    additive_unit_fe=True,
    additive_time_fe=True,
    cov_type="cluster",
    cov_kwds={"groups": "firm"},
    bias_correction="analytic",
).fit(panel)

fit.tidy()  # estimate, std_err, z, p_value, interval
fit.get_robustcov_results("hac-groupsum")  # same fit, Driscoll–Kraay
fit.factors_frame()  # F, indexed by period
fit.loadings_frame()  # Λ, indexed by unit
print(fit.summary())

from pyife.plotting import plot_factors, plot_scree

plot_factors(fit)
plot_scree(fit)
```

## Layout

```text
src/pyife/
  panel.py               PanelData: long-format panel, dense views, within transform
  base.py                IFEEstimator: settings shared by every estimator
  results.py             IFEResults, with statsmodels names
  covariance.py          every cov_type, from an estimator's scores and bread
  resampling.py          unit bootstrap and split-panel jackknife
  exceptions.py          ConvergenceWarning
  linear/
    estimator.py         LinearIFE
    solver.py            least squares: complete, EM, and weighted paths
    projection.py        Bai's Z, for standard errors
    bias.py              analytic bias corrections
  selection.py           select_n_factors: choosing R
  factors.py             factor standard errors, varimax, observed-factor R²
  plotting.py            diagnostic plots (optional, needs matplotlib)
  nonlinear.py           NonlinearIFE, PoissonIFE: planned, not implemented
tests/                   unit tests
benchmarks/              Monte Carlo against the truth and R
docs/                    API, method notes, notation, papers
```

## Documentation

* [API](docs/api.md)
* [Linear IFE: least squares](docs/linear_ife.md)
* [Notation](docs/notation.md)
* [Benchmarks](benchmarks/README.md)
* [Papers](docs/papers/README.md)
* [Contributing and code conventions](CONTRIBUTING.md)

## License

MIT. See [LICENSE](LICENSE).
