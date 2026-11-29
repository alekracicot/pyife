---
name: benchmark
description: Run the pyife Monte Carlo and read its report. Use when a change can move estimates, standard errors, or run time.
---

# Benchmark

1. Run it (about a minute, one report):

   ```bash
   uv run python benchmarks/benchmark.py
   ```

2. Read `benchmarks/output/report.md` from the top. A `*` marks a value
   outside Monte Carlo error.
   - pyife against R: no new `R` verdict for accuracy, and the largest gap
     near zero where both fit the same model.
   - Failures and non-convergence: no new pyife rows.
   - Statistical flags: bias unflagged unless the design targets bias and
     the estimator is uncorrected; coverage and SE/SD unflagged for the
     covariance that matches the design's errors.
   - Time: no large jump against the last run.

3. Put new flags in the pull request description.
