# Contributing

## Setup

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format .
```

Dependencies live in `pyproject.toml`. Runtime: numpy, scipy, pandas. Dev
tools are in the `dev` dependency group, which `uv sync` installs. Do not add
`requirements*.txt` files.

## Dependencies

- **numpy** for all numerics inside solvers.
- **scipy** for what numpy lacks; today only distributions (`scipy.stats`).
- **statsmodels** is a dev dependency only: tests check our covariances
  and contrasts against it.
- **pandas** only at the edges: reading the user's table in `PanelData` and
  returning labeled output. Solvers take and return numpy arrays.

Adding another runtime dependency needs a reason in the pull request.

## Layout

```text
src/pyife/
  panel.py               PanelData: long-format table, codes, dense views
  projection.py          one projection kernel: within transform, Bai's Z, bias terms
  results.py             IFEResults, with statsmodels names
  covariance.py          every cov_type, from an estimator's scores and bread
  resampling.py          unit bootstrap and split-panel jackknife
  selection.py           select_n_factors: choosing R
  factors.py             factor standard errors, varimax, observed-factor R²
  plotting.py            diagnostic plots (optional, needs matplotlib)
  exceptions.py          ConvergenceWarning
  linear/
    estimator.py         LinearIFE (settings, plumbing) and Bai's Z
    solver.py            least squares on arrays: Bai's iteration, alternating regressions
    bias.py              analytic bias corrections on arrays
tests/                   unit tests with known answers
benchmarks/              Monte Carlo against the truth and R
docs/                    api.md (what to call), linear_ife.md (method), example notebook
```

## Code conventions

- **Docstrings:** numpy style, checked by ruff (`D` rules). Every public
  module, class, function, and property has one. Types go in annotations,
  not in the docstring. Use `Parameters`, `Returns`, and `Raises` where they
  say something; one line is fine for simple members.
- **Math names:** follow the symbol table in
  [docs/linear_ife.md](docs/linear_ife.md#1-model). `X`, `F`, `Λ`-style
  names are fine where they match the paper.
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
- **Planned features** appear only in the status table in `README.md`.
  Do not add stub classes, options, or columns for them; add the code when
  the feature is built.
- **Docs:** `docs/api.md` says what to call; `docs/linear_ife.md` says how
  it works, in a fixed order (model, estimation, standard errors, bias,
  choosing R), with pseudocode that matches the code, a link to the function
  it describes, and the paper's section or equation. Cite published papers
  in the references list; do not link to local PDFs. Math uses GitHub syntax
  (`$...$` and `$$...$$`).
