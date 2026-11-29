# pyife

**Interactive fixed effects** (IFE) panel regression for large, incomplete
panels, such as airline routes that open and close, with robust inference.

$$
Y_{it} = \mu + X_{it}'\beta + \alpha_i + \gamma_t + \lambda_i' f_t + \varepsilon_{it}
$$

On a 2,500 × 300 panel with 42% of cells missing, pyife fits in about 2 s,
against about 55 s for R's `fect` ([benchmarks](benchmarks/README.md)).

## Install

Requires Python ≥ 3.10. pyife is not on PyPI yet; install from GitHub:

```bash
uv add "pyife @ git+https://github.com/alekracicot/pyife"          # or: pip install git+https://...
uv add "pyife[plot] @ git+https://github.com/alekracicot/pyife"    # with matplotlib for plots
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

print(fit.summary())
fit.tidy()  # estimate, std_err, z, p_value, interval
fit.get_robustcov_results("hac-groupsum")  # same fit, Driscoll–Kraay
fit.factors_frame()  # F, indexed by period
```

## Status

| Feature | Status |
|---------|--------|
| Linear IFE by least squares (Bai 2009): balanced and missing cells, unit and time effects, observation weights | Implemented |
| Standard errors: nonrobust, HC0/HC1, one- and two-way clusters, Newey–West, Driscoll–Kraay, unit bootstrap | Implemented |
| Bias corrections: analytic, dynamic (lagged outcome), split-panel jackknife | Implemented |
| Choosing $R$, factor standard errors, varimax, `predict`, Wald / F tests, plots | Implemented |
| Nuclear-norm and two-step estimators (Moon & Weidner) | Planned |
| Nonlinear IFE: Poisson, logit (Chen, Fernández-Val & Weidner 2021) | Planned |

## Documentation

- [API](docs/api.md): what you can call.
- [Method](docs/linear_ife.md): the model, the algorithms in pseudocode, standard errors, bias corrections, references.
- [Example](docs/example/divorce_kim_oka.ipynb): Moon & Weidner (2015) Table III on Kim & Oka's (2014) divorce data, reproduced.
- [Benchmarks](benchmarks/README.md): Monte Carlo against the truth and R (`xtife`, `fect`).
- [Contributing](CONTRIBUTING.md): setup, layout, and code conventions.

## License

MIT. See [LICENSE](LICENSE).
