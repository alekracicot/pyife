# Agent guide

pyife estimates interactive fixed effects panel models. Read
[README.md](README.md) for the layout and [CONTRIBUTING.md](CONTRIBUTING.md)
for code conventions.

## Commands

```bash
uv sync                                                  # install
uv run pytest                                            # tests
uv run ruff check . && uv run ruff format --check .      # lint
uv run python benchmarks/benchmark.py                          # Monte Carlo, ~1 min, one report
```

## Rules

- Start from the method doc ([docs/linear_ife.md](docs/linear_ife.md)) and
  the paper in [docs/papers/](docs/papers/). Cite the equation you implement.
- Layout: shared code at the top (`panel`, `base`, `results`, `covariance`,
  `resampling`, `selection`, `factors`, `plotting`), one package per model
  (`linear/`). Solvers return numpy arrays. An estimator provides `scores_and_bread(results)`; shared code
  builds every covariance from it and never calls solver internals.
- Names follow statsmodels (`cov_type`, `cov_kwds`, `bse`, `resid`, ...).
- Every feature gets a unit test with a known answer, and a Monte Carlo
  check when it changes estimates or standard errors.
- When behavior changes, update the method doc, [docs/api.md](docs/api.md),
  and the status table in [docs/README.md](docs/README.md).
- Keep diffs small and match the local style. Short plain names, numpy
  docstrings, no clever code.
- Use `uv` only. No pip, venv, or conda.

## Agent files

Agent material lives in [.agent/](.agent/), whatever the tool.

- Next steps and the work log: [.agent/tasklog.md](.agent/tasklog.md).
  Add to the log, newest first.
- Plans for larger work: `.agent/plans/<date>-<topic>.md` (goal, phases,
  tests, benchmarks, done-when). Delete a plan once it is done.
- Before calling a change done, run [.agent/validate.md](.agent/validate.md).
