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
   - Done when: the jackknife's coverage is within Monte Carlo error of 0.95
     wherever the analytic correction's is, or the docs say where not to use
     it.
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
   - Done when: each fold warm-starts from the full-sample fit, and CV is back
     in the default benchmark.

### Estimator and solver

9. **Decide the intercept-only convention.**
   - Evidence: with `intercept=True` and no additive effects, the unweighted
     paths demean first and then fit the factors, as Bai, `xtife`, and `fect`
     do. The weighted path fits `μ` and `λ'f` jointly, which is exact least
     squares. The two differ by about 1e-3 in β̂.
     The same split shows up in Bai's `Z`: `project_out_factors` takes the
     constant out of the tangent directions (the `Z` of the joint fit), so
     with an intercept alone it differs from `M_Λ (X - x̄) M_F` (the `Z` of
     demean-first).
   - Done when: one convention is used for the fit and for `Z`, documented in
     `docs/linear_ife.md` §2, with a test of `Z` for the intercept-only model.
10. **Use one path for every incomplete panel.**
    - Evidence: the weighted alternating regressions converge in 22–78 sweeps
      on over-specified fits, where EM can hit `max_iter=1000` (the CV test
      warns). They need item 9 first.
    - Done when: unweighted missing-cell fits use the same path as weighted
      fits, and the benchmark shows no loss.
11. **Store only the observed cells.**
    - Evidence: the solvers hold dense `N × T` grids. At 2,500 × 300 with 42%
      missing the peak is 91 MB, but a network panel with 50,000 routes and
      95% of cells empty would not fit.
    - Done when: memory scales with the number of observed cells, with a
      benchmark at 50,000 units.
12. **Make the default start cheaper.**
    - Evidence: `start="best"` runs two full fits. On complete panels the
      second rarely changes the answer, but it doubles the time.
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
    - Done when: one empirical result from Bai (2009) or a later IFE paper is
      reproduced in `docs/` from public data.

### Methods

16. **Nuclear-norm and two-step estimators** (Moon & Weidner 2018), now
    reserved as `method="nuclear"` and `method="two_step"`.
17. **Instrumental variables** for endogenous regressors.
18. **More than two sets of additive effects**, such as route × season.
19. **Poisson IFE** (`PoissonIFE` is a stub). It can reuse the weighted
    solver, since each IRLS step is a weighted linear fit.

## Log

### 2026-11-24 · Linear IFE least squares, first complete version

Estimator, inference, bias corrections, weights, factor tools, and a
benchmark against `xtife` and `fect`. See the pull request for details.
