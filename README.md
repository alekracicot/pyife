# pyife

Linear and nonlinear **interactive fixed effects** (IFE) for large panel and
network data.

$$
Y_{it} = X_{it}'\beta + \alpha_i + \gamma_t + \lambda_i' f_t + \varepsilon_{it}
$$

**Status.** Linear IFE by least squares (Bai 2009) is implemented:
`LinearIFE(method="ls")` handles balanced and unbalanced panels, optional
additive effects, and homoskedastic standard errors. Nuclear-norm, bias
correction, and nonlinear models are not implemented yet. See the
[status table](docs/README.md#status).

## Install (development)

Requires Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync            # package, plus the dev group: pytest, ruff, matplotlib
uv run pytest
```

## Example

```python
from pyife import PanelData, LinearIFE

panel = PanelData.from_long(df, unit="firm", time="year", outcome="y", covariates=["x1", "x2"])
fit = LinearIFE(n_factors=2, additive_unit_fe=True, additive_time_fe=True).fit(panel)

fit.params  # β
fit.cov_params  # homoskedastic covariance of β
fit.factors  # F, shape (T, R)
fit.loadings  # Λ, shape (N, R)
print(fit.summary())
```

## Layout

```text
src/pyife/
  data/panel.py          PanelData: long-format panel, dense views, within transform
  estimators/base.py     IFEEstimator, IFEResults
  estimators/linear.py   LinearIFE
  estimators/ls.py       least-squares solver
  estimators/nonlinear.py  NonlinearIFE, PoissonIFE (not implemented)
tests/                   unit tests
benchmarks/              Monte Carlo against the truth, OLS, and R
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
