# Documentation

| Page | Read it for |
|------|-------------|
| [api.md](api.md) | What you can call, with an example |
| [linear_ife.md](linear_ife.md) | Linear IFE least squares: model, pseudocode, standard errors, validation, references |
| [notation.md](notation.md) | Symbols and how they map to the papers |
| [../benchmarks/README.md](../benchmarks/README.md) | Monte Carlo against the truth, OLS, and R (`xtife`, `fect`) |
| [papers/README.md](papers/README.md) | Reference PDFs and citations |

## Status

| Model | Method | Status | Reference |
|-------|--------|--------|-----------|
| Linear IFE | Least squares, `LinearIFE(method="ls")` | **Implemented**: balanced and unbalanced, additive effects, homoskedastic SEs | Bai (2009) |
| Linear IFE | Full Bai variance, robust SEs | Not implemented | Bai (2009) Thm. 2–3 |
| Linear IFE | Bias correction | Not implemented | Bai (2009) §7; Su, Wang & Wang (2025) |
| Linear IFE | Predetermined regressors | Not implemented | Moon & Weidner (2017) |
| Linear IFE | Nuclear norm, two-step, `method="nuclear"` / `"two_step"` | Not implemented | Moon & Weidner (2018) |
| Nonlinear IFE | `NonlinearIFE`, `PoissonIFE` | Not implemented | Chen, Fernández-Val & Weidner (2021); Zeleneev & Zhang (2025) |

A method gets its own page, like [linear_ife.md](linear_ife.md), when it is
implemented. Until then it appears only in this table.
