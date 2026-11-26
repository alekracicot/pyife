# Task log

Next steps first, then the work log (newest first). Each next step is
written to become a GitHub issue: the problem, the evidence, and when it is
done. Numbers come from `benchmarks/benchmark.py` (50 draws per design unless
noted) and are reproducible from it.

## Next steps for `LinearIFE`

### Inference

1. **The split-panel jackknife is unreliable at 40 × 40.**
   - Evidence: coverage 0.46 and SE/SD 0.19 on `strong_x`, coverage 0.70 on
     `hetero_miss20`, and significant bias on `k2_r2`, `wide`, and
     `hetero_both`.
   - Diagnosis (2026-11-25): the code is right; the method needs bigger
     half-panels. The half fits reach the lowest SSR from four starts and
     all converge. On fresh draws the uncorrected bias does not scale like
     `B/N + C/T` at these sizes: `strong_x` is unbiased at 40 × 40 but
     +0.04 at 20 × 40 and 40 × 20 (SD 3.5× larger), so the jackknife
     subtracts a bias that only the halves have. On `hetero_both`, `N · bias`
     is −1.1 at 40, −2.0 at 80, and −2.5 at 320, so the 20-unit halves are far
     from the leading term and show almost no extra bias. With N = T = 80 the
     jackknife is fine on `strong_x` (coverage 0.99); on `hetero_both` the
     bias left falls from −0.034 at 40 to −0.008 at 80 and −0.003 at 160
     (coverage 0.73, 0.88, 0.92). The analytic correction's bias is at most
     0.007 in size at every N. Neither `xtife` nor `fect` has this estimator;
     `fect`'s `vartype = "jackknife"` is a leave-one-unit-out variance.
   - Done when: the docs say the jackknife needs half-panels of about 40 or
     more in each dimension (N, T ≥ 80), with homogeneous halves (no
     staggered treatment), and recommend the analytic correction otherwise.
2. **Standard errors are too small when `X` loads heavily on the factors.**
   - Evidence: on `strong_x`, SE/SD is about 0.50 and coverage 0.82–0.86 for
     every `cov_type`, bias corrected or not.
   - Done when: SE/SD is about 1, or the reason is known and documented
     (finite-sample bias in `Z`, or the start).
3. **Standard errors are too large for the second regressor of `k2_r2`.**
   - Evidence: SE/SD 1.23 for `x2` (β = 3) under every `cov_type`; `x1` is
     fine.
   - Done when: the cause is found and SE/SD is about 1.
4. **Weighted standard errors are slightly small.**
   - Evidence: SE/SD 0.91 on `weighted` and 0.87 on `weighted_miss20` (200
     draws, HC1).
   - Done when: SE/SD is about 1, or the gap is explained.
5. **Confirm the borderline coverage flags with 200 draws.**
   - Evidence: coverage 0.88 on `dynamic` (every `cov_type`) and 0.88 for
     `cluster` on `baseline`. At 50 draws the Monte Carlo band is ±0.06.
   - Done when: they are confirmed as real and filed, or cleared.
6. **The 95% bands of `f̂_t` under-cover.**
   - Evidence: `factor_standard_errors` covers 0.91 on `baseline`, 0.92 on
     `miss20`, and 0.87 on `hetero_both` (20 draws).
   - Done when: coverage is about 0.95, for example with heteroskedasticity-
     robust bands (Bai 2003, Theorem 2).

### Choosing R

7. **Make `select_n_factors` reliable.**
   - Evidence (share of draws picking the true R):
     - IC3 is right in 0–5% of draws; it over-selects.
     - IC1 is right in 15% under heteroskedastic noise (`hetero_both`).
     - ER and GR drop to 75% with 20% missing cells.
   - Done when: the default criterion picks the true R in at least 95% of
     draws on every selection design; IC3 is documented or dropped.
8. **Make cross-validation affordable.**
   - Evidence: `cv_folds=5` costs 80–300 times the information criteria per
     draw.
   - Evidence: on Kim & Oka's balanced divorce file (48 × 33, log rates,
     two-way effects), the folds hit `max_iter` and the CV error is 0.07 at
     r = 0 but 5.7 at r = 1, so CV picks r = 0 where ER picks 2. Unconverged
     fold fits are the likely cause; not yet checked.
   - Done when: each fold warm-starts from the full-sample fit, CV is back
     in the default benchmark, and the divorce example's CV curve is smooth.

### Estimator and solver

9. **Done (2026-11-26): the intercept-only convention.** A lone `μ` is now
   fitted beside the factors as a column of ones, on every path. See the
   log entry of that date.
10. **Done (2026-11-26): one path for every incomplete panel.** Missing
    cells use the alternating regressions with weight 1. See the log.
11. **Store only the observed cells.**
    - Evidence: the solvers hold dense `N × T` grids. At 2,500 × 300 with 42%
      missing the peak is 91 MB, but a network panel with 50,000 routes and
      95% of cells empty would not fit.
    - Done when: memory scales with the number of observed cells, with a
      benchmark at 50,000 units.
12. **Make the default start cheaper.**
    - Evidence: `start="best"` runs two full fits. On complete panels the
      second rarely changes the answer, but it doubles the time. It is why
      xtife is 2–4× faster on small balanced designs (`k2_r2` 17 vs 7 ms,
      `wide` 11 vs 4 ms; 2026-11-26 benchmark), while pyife is 3–10× faster
      wherever cells are missing.
    - Done when: the second start runs only when it can matter (for example
      when the two starts disagree after a few sweeps), with `strong_x`
      still fixed.

### Benchmarks and validation

13. **Compare against more implementations.**
    - Evidence: the benchmark covers only R's `xtife` and `fect`.
    - Done when: Julia's `InteractiveFixedEffectModels.jl`, Stata's `regife`,
      and R's `phtt` are in the report where installed.
14. **Add an airline-scale suite.**
    - Evidence: `benchmarks/scale.py` times one panel shape at a time, and
      the default suite stops at 80 × 80.
    - Done when: `benchmark.py --suite scale` reports time and peak memory
      against N, T, and the missing share, next to the R packages.
15. **Reproduce a published application.**
    - Evidence: [docs/example/divorce_kim_oka.ipynb](../docs/example/divorce_kim_oka.ipynb)
      runs Kim & Oka (2014) on their public data and finds their qualitative
      result, but the paper's tables are not open, so no number is checked.
    - Done when: the notebook's IFE estimates are compared with Kim & Oka's
      published table, matching their sample (they use the interpolated
      balanced panel).

### Methods

16. **Nuclear-norm and two-step estimators** (Moon & Weidner 2018).
17. **Instrumental variables** for endogenous regressors.
18. **More than two sets of additive effects**, such as route × season.
19. **Poisson IFE.** It can reuse the weighted solver, since each IRLS step
    is a weighted linear fit.

## Log

### 2026-11-26 · Bootstrap refits start from the full-sample β̂

From fresh starts (two per refit) some bootstrap refits landed in another
local minimum, which inflated the spread. Starting each refit from the
full-sample least-squares β̂ (50 draws, 99 refits each):

| design | coverage before → after | SE/SD before → after |
|---|---|---|
| `strong_x` | 0.98 → 0.96 | 2.41 → 0.83 |
| `hetero_miss20` | 0.92 → 0.90 | 1.34 → 1.28 (still too large) |
| baseline, `miss40`, `ar1`, `level_miss20` | unchanged | unchanged (±0.01) |

Bootstrap fits take half the time (one start per refit). Writing the test
found that at R = 0 a start array was returned as the estimate; fixed.

### 2026-11-26 · Missing cells use alternating regressions

Unweighted panels with missing cells and factors now go to the weighted
solver with weight 1 per observed cell, instead of EM. Same SSR, same
estimate (a test checks both against each other at tol 1e-12 for every kind
of additive effect, to 1e-7 in β). On `weighted_miss20` without weights,
EM needed over 100,000 sweeps on 10 of 50 draws (669 s); the regressions
converged on all 50 (28 s). Monte Carlo: no pyife mean β̂, RMSE, or coverage
changed in the report; missing-cell designs fit faster (`miss40` 13 → 8 ms,
`miss20_twoway` 13 → 11 ms); `linear_ife_unweighted` on `weighted_miss20`
stops at 200 sweeps on 20% of draws (was 30%). Large panels: 2,500 × 300 in
2.0 s (was 3.4 s), peak 56 MB (was 91 MB); 2,500 × 52 in 0.42 s (was 0.35 s);
β̂ matches fect to 2e-8. Open: the stopping rule measures the last move, not
the distance to the optimum.

### 2026-11-26 · Lone intercept fitted beside the factors

With an intercept and no unit or time effects, μ now enters the β step as a
column of ones; before, the grand mean was removed first (balanced) or
re-removed from the completed grid each sweep (EM). Removing the mean of
λ'f raises its rank, so the old fit was not least squares when λ'f has a
nonzero mean, and the EM step was not a descent step (its SSR rose with
more sweeps on 8 of 50 `weighted_miss20` draws). The benchmark now scores
pyife and R against the true β, and two designs give λ'f a mean of 1:

| design | true β | pyife | xtife | fect |
|---|---|---|---|---|
| `level` (balanced) | 1 | 1.007, RMSE 0.030, coverage 0.96 | 1.270, RMSE 0.276, coverage 0.00 | 1.270, RMSE 0.276 |
| `level_miss20` | 1 | 1.007, RMSE 0.032, coverage 0.94 | 1.007 (fits no level; right here, μ = 0) | 0.912, RMSE 0.119 |

Elsewhere the change is small and mixed (same draws): `strong_x` bias
+0.0145 → +0.0133; `hetero_both` uncorrected bias −0.0296 → −0.0328 (RMSE
0.0432 → 0.0466, now behind xtife), but its analytic correction still
covers 0.92 against xtife_bc's 0.84; `k2_r2 · x2` bias −0.0052 → −0.0065,
now just flagged. `linear_ife_unweighted` on `weighted_miss20` still stops
at 200 sweeps on 30% of draws: that part is EM's slowness (item 10).

### 2026-11-26 · Simplify the package

Done on `refactor/simplify`, one commit per step (the plan is deleted). Removed the nonlinear stubs, exposure columns, and the
`method` switch; `LinearIFE` is a frozen dataclass of settings (no
`results_`, `clone`, `get_params`; `fit_meta` became fields); one projection
kernel (`projection.py`) serves the within transform, Bai's `Z`, and the
bias tangent fit; `PanelData` is a table, codes, and dense views; solver and
bias take arrays only; covariances are numpy, so statsmodels and patsy left
the runtime (statsmodels stays for tests); the benchmark report leads with
pyife against R. Estimates match the old code to 6e-9 (solver tolerance),
standard errors to 1e-11. Monte Carlo flags are unchanged; the analytic bias
correction got about 2× faster; large panels time the same (3.4 s at
2,500 × 300, fect 9–19× slower). The example notebook failed on main: its
state-trend design was exactly collinear, which the collinearity check
rejects. It now drops one state's trend and runs end to end.


### 2026-11-25 · Summary table without a covariance

`summary()` printed `std err`, `z`, and `P>|z|` headers even when `cov` was
missing, so the header did not match the coefficient column. Those columns
are now omitted together.

### 2026-11-25 · Audit: normalization, df, covariance, convergence

Checked the four usual IFE pitfalls against the code. Normalization
(`F'F/T = I`, `Λ'Λ` diagonal, sign) is the same on all three solver paths,
and the SE and bias formulas use explicit Grams, so they do not depend on
it. Covariances and convergence checks were already sound. Two fixes:

- `df_resid` subtracted `R` too many parameters for each additive effect.
  Unit effects center the factors and time effects center the loadings.
  df now equals the rank of the space `Z` is projected off (new test). SEs
  move by about 0.1% at 40 × 40; the benchmark flags are unchanged.
- A covariate absorbed by the additive effects got `β = 0` and SE ≈ 1e15
  with no warning. `fit` now raises `ValueError` for absorbed or collinear
  covariates.

### 2026-11-25 · Worked example: Kim & Oka (2014) divorce reforms

`docs/example/divorce_kim_oka.ipynb` with the replication data in
`docs/example/data/`. Covers TWFE vs state trends vs IFE, choosing R,
every `cov_type`, bias corrections, Wald tests, factor diagnostics, and a
`gsynth`-style counterfactual on the untreated cells. Found 15 interpolated
cells in the data (one negative divorce rate) and fits on the observed cells
instead. Library findings went to items 8, 10, and 15.

### 2026-11-24 · Linear IFE least squares, first complete version

Estimator, inference, bias corrections, weights, factor tools, and a
benchmark against `xtife` and `fect`. See the pull request for details.
