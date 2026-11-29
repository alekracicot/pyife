---
name: testing
description: How pyife unit tests are written and run. Use when adding or changing a test, or before calling a change done.
---

# Testing

## Run

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

## Write

- One claim per test, and the name states it:
  `test_noiseless_interactive_effects_recover_beta`.
- Every test has a known answer: an exact case (noiseless data, `R = 0`
  equals OLS) or a trusted reference (statsmodels, an EM fit).
- Build small panels with `tests/simulate.py`. Seed each test with its own
  `np.random.default_rng(n)`.
- Compare with `np.testing.assert_allclose` and an explicit tolerance:
  tight (`1e-8`) for exact identities, looser (`1e-5`) for iterative fits.
- Same claim across settings: `pytest.mark.parametrize`.
- Errors: `pytest.raises(ValueError, match="...")`.
- A `ConvergenceWarning` fails the test. Silence it only where the test
  stops early on purpose, with a comment saying so.
- Test math functions on arrays directly; test plumbing through the public
  API.
- Bias, coverage, and SE/SD are not unit tests. They belong in the
  `benchmark` skill.
