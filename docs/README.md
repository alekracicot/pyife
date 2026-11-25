# Documentation

| Page | Read it for |
|------|-------------|
| [api.md](api.md) | What you can call, with an example |
| [example/divorce_kim_oka.ipynb](example/divorce_kim_oka.ipynb) | A worked study: Kim & Oka (2014) divorce reforms, from data to factors and counterfactuals |
| [linear_ife.md](linear_ife.md) | Linear IFE least squares: model, pseudocode, standard errors, validation, references |
| [notation.md](notation.md) | Symbols and how they map to the papers |
| [../benchmarks/README.md](../benchmarks/README.md) | Monte Carlo against the truth and R (`xtife`, `fect`) |
| [papers/README.md](papers/README.md) | Reference PDFs and citations |

## Status

| Model | Method | Status | Reference |
|-------|--------|--------|-----------|
| Linear IFE | Least squares, `LinearIFE(method="ls")` | **Implemented**: balanced and unbalanced, additive effects; warm-started factor step and SQUAREM | Bai (2009); Varadhan & Roland (2008) |
| Linear IFE | Standard errors: nonrobust, HC0/HC1, one- and two-way clusters, Newey–West, Driscoll–Kraay, bootstrap | **Implemented**, with Bai's full $Z$ | Bai (2009) Thm. 2–4 |
| Linear IFE | Bias correction: analytic (any panel, serial correlation), dynamic (predetermined regressors), split-panel jackknife | **Implemented** | Bai (2009) §7; Su, Wang & Wang (2025); Moon & Weidner (2017); Fernández-Val & Weidner (2016) |
| Linear IFE | Choosing $R$: `select_n_factors`, with optional cross-validation | **Implemented** | Bai & Ng (2002); Ahn & Horenstein (2013) |
| Plots | `pyife.plotting` (extra `pyife[plot]`) | **Implemented** | |
| Linear IFE | Observation weights (weighted regressions per unit and period), multiple starts, `predict`, `t_test` / `wald_test` / `f_test` | **Implemented** | — |
| Factors | Standard errors, varimax, observed-factor $R^2$ | **Implemented** | Bai (2003); Bai & Ng (2006) |
| Linear IFE | Nuclear norm, two-step, `method="nuclear"` / `"two_step"` | Not implemented | Moon & Weidner (2018) |
| Nonlinear IFE | `NonlinearIFE`, `PoissonIFE` | Not implemented | Chen, Fernández-Val & Weidner (2021); Zeleneev & Zhang (2025) |

A method gets its own page, like [linear_ife.md](linear_ife.md), when it is
implemented. Until then it appears only in this table.
