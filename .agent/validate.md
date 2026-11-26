
# Validate a pyife change

1. **Tests and lint**

   ```bash
   uv run pytest -q
   uv run ruff check . && uv run ruff format --check .
   ```

2. **Monte Carlo** (about a minute, one report).

   ```bash
   uv run python benchmarks/benchmark.py
   ```

3. **Read `benchmarks/output/report.md`** from the top. A `*` marks a value
   outside Monte Carlo error.
   - pyife against R: no new `R` verdict for accuracy, and the largest gap
     near zero where both fit the same model.
   - Failures and non-convergence: no new pyife rows.
   - Statistical flags: bias unflagged unless the design targets bias and
     the estimator is uncorrected; coverage and SE/SD unflagged for the
     covariance that matches the design's errors.
   - Time: no large jump against the last run.

4. **Record** what changed in `.agent/tasklog.md`, and add any new flag
   to its next steps.
