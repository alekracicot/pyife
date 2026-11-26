# Contributing

## Setup

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format .
```

Dependencies live in `pyproject.toml`. Runtime: numpy, scipy, pandas, statsmodels, patsy. Dev
tools are in the `dev` dependency group, which `uv sync` installs. Do not add
`requirements*.txt` files.

## Dependencies

- **numpy** for all numerics inside solvers.
- **scipy** for what numpy lacks; today only distributions (`scipy.stats`).
- **statsmodels** for the middle of every sandwich covariance
  (`statsmodels.stats.sandwich_covariance`, given scores and a bread). Import
  it inside functions: it takes about a second to load. **patsy**, which
  statsmodels already needs, parses string constraints in `t_test` and
  `wald_test`.
- **pandas** only at the edges: reading the user's table in `PanelData` and
  returning labeled output. Solvers take and return numpy arrays.

Adding another runtime dependency needs a reason in the pull request.

## Code conventions

- **Docstrings:** numpy style, checked by ruff (`D` rules). Every public
  module, class, function, and property has one. Types go in annotations,
  not in the docstring. Use `Parameters`, `Returns`, and `Raises` where they
  say something; one line is fine for simple members.
- **Math names:** follow [docs/notation.md](docs/notation.md). `X`, `F`,
  `Λ`-style names are fine where they match the paper.
- **Dataclasses:** use them for plain records of values with no invariants
  (`PanelSpec`, `IFEResults`, `LSFit`, `Projection`). Use `frozen=True`
  for configuration. Use a regular class when the constructor computes
  derived state (`PanelData`).
- **Estimators:** frozen dataclasses of settings, checked in
  `__post_init__`. `fit(panel)` takes data only, returns an `IFEResults`, and
  leaves the model unchanged. Analytic standard errors come from
  `scores_and_bread(results)`, and the bootstrap and jackknife refit copies
  made with `dataclasses.replace`, so a new estimator gets every `cov_type`
  and both resampling methods for free.
- **Planned features** appear only in the status table in `docs/README.md`.
  Do not add stub classes, options, or columns for them; add the code when
  the feature is built.
- **Docs:** a method is documented in `docs/` once it is implemented: model,
  pseudocode that matches the code, references to paper sections and
  equations, and how it is validated. Math uses GitHub syntax (`$...$` and
  `$$...$$`).
