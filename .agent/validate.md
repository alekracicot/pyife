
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

3. **Read `benchmarks/output/report.md`**, starting with the Flags list.
   A `*` marks a value outside Monte Carlo error.
   - Bias: should be unflagged, unless the design targets bias and the
     estimator is uncorrected.
   - Coverage and SE/SD: should be unflagged for the covariance that matches
     the design's errors.
   - Agreement with the R reference: near zero.
   - Time: no large jump against the last run.

4. **Record** what changed in `.agent/tasklog.md`, and add any new flag
   to its next steps.
