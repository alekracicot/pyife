# pyife

**Interactive fixed effects** (IFE) panel regression for large, incomplete
panels, such as airline routes that open and close, with robust inference.

$$
Y_{it} = X_{it}'\beta + \alpha_i + \gamma_t + \lambda_i' f_t + \varepsilon_{it}
$$

**Status.** Linear IFE by least squares (Bai 2009) is implemented, on
balanced and unbalanced panels, with robust and bootstrap standard errors,
bias corrections, and factor-number selection. On a 2,500 × 300 panel with
42% of cells missing it fits in about 3 s, against about 55 s for R's `fect`
([benchmarks](benchmarks/README.md)). What is implemented and what is planned:
the [status table](docs/README.md#status).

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

panel = PanelData(df, unit="firm", time="year", outcome="y", covariates=["x1", "x2"])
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
  panel.py               PanelData: long-format table, codes, dense views
  projection.py          one projection kernel: within transform, Bai's Z, bias terms
  results.py             IFEResults, with statsmodels names
  covariance.py          every cov_type, from an estimator's scores and bread
  resampling.py          unit bootstrap and split-panel jackknife
  exceptions.py          ConvergenceWarning
  linear/
    estimator.py         LinearIFE (settings, plumbing) and Bai's Z
    solver.py            least squares on arrays: complete, EM, and weighted paths
    bias.py              analytic bias corrections on arrays
  selection.py           select_n_factors: choosing R
  factors.py             factor standard errors, varimax, observed-factor R²
  plotting.py            diagnostic plots (optional, needs matplotlib)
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
