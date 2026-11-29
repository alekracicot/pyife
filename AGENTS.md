# Agent guide

pyife estimates interactive fixed effects panel models. Read
[README.md](README.md) and [CONTRIBUTING.md](CONTRIBUTING.md) first.

## Style

- Short plain sentences, short plain names, numpy docstrings.
- Math in pure functions: numpy arrays in, numpy arrays out, citing the
  paper's equation. Validation, pandas, and warnings live in the classes
  that call them.
- Names follow statsmodels (`cov_type`, `bse`, `resid`, ...).
- Small diffs that match the local style. No clever code.
- `uv` only.

## Skills

- [`testing`](.agents/skills/testing/SKILL.md): writing and running tests.
- [`benchmark`](.agents/skills/benchmark/SKILL.md): the Monte Carlo check,
  when estimates or standard errors change.

## Files

- Plans: `.agents/plans/<date>-<topic>.md`. Delete a plan once it is done.
- `.agents/tasklog.md` is a local scratch log and is not tracked.
