# Mathematical specification — pyife Phase 1

This note maps notation across the linear and nonlinear interactive fixed effects
(IFE) literatures that pyife targets. Symbols below are the **package canon**;
paper-specific aliases are listed in each section.

## 1. Panel indices and observables

| Symbol | Meaning |
|--------|---------|
| \(i = 1,\ldots,N\) | Cross-sectional unit (firm, country, sender, …) |
| \(t = 1,\ldots,T\) | Time period (or receiver in a directed network) |
| \(Y_{it}\) | Outcome |
| \(X_{it}\in\mathbb{R}^K\) | Observed regressors |
| \(\beta\in\mathbb{R}^K\) | Common slope parameters (object of interest) |
| \(\mathcal{O}\) | Set of observed \((i,t)\) cells (unbalanced panels) |
| \(o_{it}>0\) | Exposure / offset for count models (Poisson) |
| \(w_{it}\) | Optional observation weight |

**Balanced panel:** \(\lvert\mathcal{O}\rvert = NT\).
**Unbalanced panel:** \(\lvert\mathcal{O}\rvert < NT\); missingness may be MCAR,
selection on observables / factors / loadings, or block / staggered patterns.

Long-format storage keeps one row per \((i,t)\in\mathcal{O}\). Dense views use
an observation mask \(M_{it}=\mathbf{1}\{(i,t)\in\mathcal{O}\}\).

---

## 2. Interactive and additive fixed effects

### 2.1 Multiplicative (interactive) factors

\[
\lambda_i^\prime f_t
= \sum_{r=1}^{R} \lambda_{ir}\, f_{tr},
\qquad
\lambda_i\in\mathbb{R}^R,\quad f_t\in\mathbb{R}^R.
\]

Matrix form: \(\Lambda F^\prime\) with \(\Lambda\in\mathbb{R}^{N\times R}\)
(loadings) and \(F\in\mathbb{R}^{T\times R}\) (factors). Rank \(R\ll\min(N,T)\).

**Aliases**

| This note | Bai (2009) | Moon–Weidner | Chen–Fernández-Val–Weidner (2021) |
|-----------|------------|--------------|-------------------------------------|
| \(\lambda_i\) | \(\lambda_i\) | \(\lambda_i\) | \(\lambda_i\) (loadings) |
| \(f_t\) | \(F_t\) | \(f_t\) | \(\gamma_t\) or \(f_t\) (factors) |
| \(R\) | \(r\) | \(R\) / \(R_0\) | \(R\) |

### 2.2 Optional additive fixed effects

\[
\alpha_i + \gamma_t
\]

may be included **alongside** interactive factors. Additive two-way FE are
nested in IFE when, e.g., \(R=2\) with \(\lambda_i=(\alpha_i,1)^\prime\) and
\(f_t=(1,\gamma_t)^\prime\). pyife exposes explicit `additive_unit_fe` /
`additive_time_fe` flags so users can request nested or explicit additive
effects without forcing them into the factor count.

---

## 3. Linear IFE (Bai 2009; Moon–Weidner)

### 3.1 Model

\[
Y_{it}
= X_{it}^\prime\beta
+ \alpha_i + \gamma_t
+ \lambda_i^\prime f_t
+ \varepsilon_{it},
\qquad (i,t)\in\mathcal{O}.
\]

Bai (2009) writes \(u_{it}=\lambda_i^\prime F_t+\varepsilon_{it}\) without
separate additive terms (nested as above). Moon & Weidner (2015, 2017) use the
same linear structure; 2017 allows predetermined / lagged regressors and
derives bias corrections.

### 3.2 Least-squares IFE estimator

For known \(R\), minimize sum of squared residuals over \((\beta,\Lambda,F)\)
(and additive FE if included), subject to normalization
(e.g. \(F^\prime F/T=I_R\), \(\Lambda^\prime\Lambda\) diagonal).

**Moon & Weidner (2015):** if estimation uses \(R\ge R_0\) factors, the LS
estimator of \(\beta\) has the **same** limiting distribution as the oracle
\(R=R_0\) estimator under stated conditions (over-factorization is OK for
inference on \(\beta\)).

### 3.3 Nuclear-norm / two-step (Moon–Weidner 2018)

Let \(\Gamma=\Lambda F^\prime\) (low-rank interactive component). Convex
relaxations replace \(\mathrm{rank}(\Gamma)\le R\) by the nuclear norm
\(\lVert\Gamma\rVert_*=\sum_s \sigma_s(\Gamma)\):

1. **Nuclear-norm regularized LS:** minimize
   \(\tfrac{1}{2NT}\lVert Y-\beta\cdot X-\Gamma\rVert_F^2
   + \psi\,\lVert\Gamma\rVert_*\).
2. **Nuclear-norm residual minimization** (related convex program).
3. **Two-step / iterative refinement:** use the convex estimator as a starting
   value for a finite number of LS iterations to match the Bai / Moon–Weidner
   LS asymptotic distribution while avoiding non-convex cold starts.

pyife `LinearIFE(method="nuclear"|"two_step")` targets this pipeline.

---

## 4. Nonlinear single-index IFE (Chen, Fernández-Val & Weidner 2021)

### 4.1 Model

Conditional distribution of \(Y_{it}\) given covariates and effects depends on
a scalar index:

\[
\eta_{it}
= X_{it}^\prime\beta
+ \alpha_i + \gamma_t
+ \lambda_i^\prime f_t
+ \underbrace{\log o_{it}}_{\text{Poisson offset (optional)}}.
\]

Families (examples): logit, probit, ordered probit, Poisson. Log-likelihood
contribution \(\ell(Y_{it}\mid\eta_{it})\). Factors/loadings are fixed effects
(no distributional restriction; may correlate with \(X\)).

**Network reading:** \(i\) = sender, \(t\) = receiver; factors capture degree
heterogeneity, reciprocity, homophily, clustering (e.g. gravity / trade
Poisson).

### 4.2 Objects of interest

| Object | Definition |
|--------|------------|
| \(\beta\) | Index coefficients |
| APE | Average partial effect:
  \(\mathbb{E}[\partial\mathbb{E}(Y_{it}\mid\eta_{it})/\partial X_{it,k}]\)
  averaged over observed cells (and estimated effects) |

Incidental-parameter bias may appear for \(\beta\) and APEs when \(N,T\to\infty\)
jointly; CFW develop analytical and split-sample corrections (bias scales with
\(R\)). Poisson \(\beta\) is asymptotically unbiased in their baseline results;
logit/probit generally are not.

### 4.3 Tractable nonlinear IFE (Zeleneev & Zhang 2025)

Direct FE-MLE is a high-dimensional non-convex problem. Two-step strategy:

1. **NNR step** — convexify via nuclear-norm regularization; obtain preliminary
   \((\hat\beta,\hat\Gamma)\).
2. **Local polish** — gradient descent on the original likelihood from the NNR
   start → estimator asymptotically equivalent to CFW FE-MLE, computationally
   feasible in large panels.

pyife `NonlinearIFE(method="nnr_two_step")` / `PoissonIFE` target this path;
`method="fe_mle"` reserves the direct CFW estimator.

---

## 5. Unbalanced panels

Observed cells \(\mathcal{O}\) only. Estimation typically:

* restricts the objective to \((i,t)\in\mathcal{O}\);
* uses EM / zero-fill + PCA / projection / nuclear-norm methods for pure factor
  extraction under missingness;
* applies bias corrections that depend on the **missingness pattern**.

Key references (see `docs/papers/`):

| Theme | References |
|-------|------------|
| Handbook treatment | Bai, Liao & Yang (2015), *Oxford Handbook of Panel Data* ch. 5 |
| IFE + random attrition | Czarnowske & Stammann (arXiv:2004.03414) |
| IFE theory under general missing | Su, Wang & Wang (2025 WP) |
| Factor models + missing | Jin, Miao & Su (2021 JoE); Xiong & Pelger (2022); Cahan, Bai & Ng |
| Sparse / matched two-way FE (related) | Verdier (2020 REST) — not full IFE; cited for unbalanced FE practice |

pyife `PanelData` exposes `observation_mask()`, dense views with fill values,
and `is_balanced` / `balance_ratio` for these algorithms.

---

## 6. Poisson exposure / offset

For count outcomes with exposure \(o_{it}\):

\[
\mathbb{E}[Y_{it}\mid\eta_{it}^{\mathrm{reg}}]
= o_{it}\,\exp(\eta_{it}^{\mathrm{reg}})
= \exp(\eta_{it}^{\mathrm{reg}}+\log o_{it}).
\]

Canonical index includes \(\mathrm{offset}_{it}=\log o_{it}\). In `PanelData`:

* `exposure` column with `log_exposure=False` → raw \(o_{it}\), logged internally;
* `log_exposure=True` → column is already \(\log o_{it}\).

---

## 7. Estimator API mapping

| Method | Role |
|--------|------|
| `fit(panel)` | Estimate \((\beta,\Lambda,F)\) (and additive FE); return `IFEResults` |
| `summary()` | Text table of coefficients / SEs / APEs |
| `predict(...)` | Fitted conditional means or indices |
| `average_partial_effects(...)` | Empirical APE vector (nonlinear; linear APE \(=\beta\) under identity link) |

Phase 1 provides **stubs only** (structure + validation). Solvers arrive in
later phases.

---

## 8. Notation cheat sheet

| Concept | Canon | Common aliases |
|---------|-------|----------------|
| Loadings | \(\lambda_i\), \(\Lambda\) | factor loadings |
| Factors | \(f_t\), \(F\) | \(F_t\), \(\gamma_t\) (CFW / Zeleneev–Zhang) |
| Interactive term | \(\lambda_i^\prime f_t\) | \(\Lambda F^\prime\), \(\Gamma\) |
| Additive unit FE | \(\alpha_i\) | individual FE |
| Additive time FE | \(\gamma_t\) | time FE |
| Rank / # factors | \(R\) | \(r\), \(R_0\) (true), \(R\) (used) |
| Nuclear norm | \(\lVert\Gamma\rVert_*\) | \(\lVert\Gamma\rVert_1\) in some MW notes |
| Offset | \(\log o_{it}\) | exposure, population, duration |

---

## 9. Bibliography (canonical)

1. Bai, J. (2009). Panel data models with interactive fixed effects. *Econometrica*.
2. Moon, H. R., & Weidner, M. (2015). Linear regression for panel with unknown number of factors as interactive fixed effects. *Econometrica*.
3. Moon, H. R., & Weidner, M. (2017). Dynamic linear panel regression models with interactive fixed effects. *Econometric Theory*.
4. Moon, H. R., & Weidner, M. (2018/WP). Nuclear norm regularized estimation of panel regression models. arXiv:1810.10987.
5. Chen, M., Fernández-Val, I., & Weidner, M. (2021). Nonlinear factor models for network and panel data. *Journal of Econometrics*. arXiv:1412.5647.
6. Bai, J., Liao, Y., & Yang, J. (2015). Unbalanced panel data models with interactive effects. In Baltagi (ed.), *Oxford Handbook of Panel Data*.
7. Czarnowske, D., & Stammann, A. Inference in unbalanced panel data models with interactive fixed effects. arXiv:2004.03414.
8. Su, L., Wang, F., & Wang, Y. (2025). Estimation and inference for unbalanced panel data models with interactive fixed effects. Working paper.
9. Jin, S., Miao, K., & Su, L. (2021). On factor models with random missing. *Journal of Econometrics*.
10. Xiong, R., & Pelger, M. Large dimensional latent factor modeling with missing observations. arXiv:1910.08273.
11. Zeleneev, A., & Zhang, W. (2025). Tractable estimation of nonlinear panels with interactive fixed effects. arXiv:2511.15427.

Legal free PDFs and citation-only entries: `docs/papers/README.md`.
