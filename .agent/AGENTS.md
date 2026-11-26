# Agent guide

pyife estimates interactive fixed effects panel models. Read
[README.md](../README.md) for the layout and [CONTRIBUTING.md](../CONTRIBUTING.md)
for code conventions. This file lives in `.agent/`; the root `AGENTS.md` is a
symlink to it. Paths below are relative to the repository root.

## Commands

```bash
uv sync                                                  # install
uv run pytest                                            # tests
uv run ruff check . && uv run ruff format --check .      # lint
uv run python benchmarks/benchmark.py                    # Monte Carlo, ~1 min, one report
```

## Rules

- Start from the method doc (`docs/linear_ife.md`) and the paper in
  `docs/papers/`. Cite the equation you implement.
- **Separate math from plumbing.** Math lives in pure functions: numpy arrays
  in, numpy arrays out. No `PanelData`, pandas, settings objects, or
  warnings inside them; return a `converged` flag instead of warning. Each
  cites the equation it implements. Plumbing (validation, labels, pandas,
  choosing a path, warnings) lives in classes and calls the math. A reviewer
  should be able to check a math function against the paper alone.
- Layout: shared code at the top (`panel`, `results`, `covariance`,
  `resampling`, `selection`, `factors`, `plotting`), one package per model
  (`linear/`). An estimator provides `fit(panel)` and
  `scores_and_bread(results)`; shared code builds every covariance from
  them and never calls solver internals.
- Names follow statsmodels (`cov_type`, `cov_kwds`, `bse`, `resid`, ...).
- Every feature gets a unit test with a known answer, and a Monte Carlo
  check when it changes estimates or standard errors.
- When behavior changes, update the method doc, `docs/api.md`, and the
  status table in `docs/README.md`.
- Keep diffs small and match the local style. Short plain names, numpy
  docstrings, no clever code.
- Use `uv` only. No pip, venv, or conda.

## Agent files

Agent material lives in `.agent/`, whatever the tool.

- Next steps and the work log: `.agent/tasklog.md`. Add to the log, newest
  first.
- Plans for larger work: `.agent/plans/<date>-<topic>.md` (goal, phases,
  tests, benchmarks, done-when). Delete a plan once it is done.
- Before calling a change done, run `.agent/validate.md`.
