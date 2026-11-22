# pyife

Linear and nonlinear **interactive fixed effects** (IFE) for large panel and
network data.

Phase 1 scaffolds the package layout, mathematical notation map, panel data
containers, and sklearn/statsmodels-style estimator API stubs. Solvers are not
implemented yet.

## Install (development)

```bash
pip install -e ".[dev]"
```

Requires Python ≥ 3.10.

## Quick sketch (API stubs)

```python
from pyife import PanelData
from pyife.estimators import LinearIFE, PoissonIFE

panel = PanelData.from_long(
    df,
    unit="i",
    time="t",
    outcome="y",
    covariates=["x1", "x2"],
    exposure="population",  # optional Poisson offset
    additive_unit_fe=True,
)

# Solvers raise NotImplementedError until later phases
# LinearIFE(n_factors=2, method="two_step").fit(panel)
# PoissonIFE(n_factors=2).fit(panel)
```

## Layout

```
src/pyife/          # package
tests/              # unit tests
benchmarks/         # timing harness placeholders
docs/
  MATH_SPEC.md      # notation map (linear / nonlinear / unbalanced / nuclear)
  papers/           # legal free PDFs + citation README
```

## Documentation

* [Mathematical specification](docs/MATH_SPEC.md) — shared notation across Bai
  (2009), Moon–Weidner, Chen–Fernández-Val–Weidner (2021), unbalanced-panel
  refs, and nuclear-norm / two-step methods.
* [Papers](docs/papers/README.md) — obtained free PDFs vs citation-only entries.

## License

MIT — see [LICENSE](LICENSE).
