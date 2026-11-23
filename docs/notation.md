# Notation

The symbols used across pyife's code and docs. Papers use other letters; the
alias table maps them.

## Panel

| Symbol | Meaning | In code |
|--------|---------|---------|
| $i = 1, \ldots, N$ | Unit (firm, country, sender, ...) | `unit`, `n_units` |
| $t = 1, \ldots, T$ | Time period (or receiver in a network) | `time`, `n_times` |
| $Y_{it}$ | Outcome | `y` |
| $X_{it} \in \mathbb{R}^K$ | Regressors | `X`, `n_covariates` |
| $\beta \in \mathbb{R}^K$ | Slopes | `params` |
| $\mathcal{O}$ | Observed $(i, t)$ cells | `observation_mask()` |
| $w_{it}$ | Observation weight | `weights` |
| $o_{it} > 0$ | Exposure for count models; enters as $\log o_{it}$ | `exposure` |

A panel is **balanced** when $\lvert\mathcal{O}\rvert = NT$. pyife stores one
row per observed cell and builds dense $N \times T$ arrays on demand.

## Effects

| Symbol | Meaning | In code |
|--------|---------|---------|
| $\lambda_i \in \mathbb{R}^R$, $\Lambda$ ($N \times R$) | Factor loadings | `loadings` |
| $f_t \in \mathbb{R}^R$, $F$ ($T \times R$) | Factors | `factors` |
| $\lambda_i' f_t$, $\Gamma = \Lambda F'$ | Interactive term | |
| $R$ | Number of factors | `n_factors` |
| $\alpha_i$ | Additive unit effect | `unit_fe` |
| $\gamma_t$ | Additive time effect | `time_fe` |
| $\mu$ | Grand mean, when additive effects are on | `fit_meta["intercept"]` |

Two-way additive effects are a special case of the factor structure
($R = 2$, $\lambda_i = (\alpha_i, 1)'$, $f_t = (1, \gamma_t)'$). pyife keeps
them as separate flags so they do not use up factors.

## Aliases in the literature

| pyife | Bai (2009) | Moon & Weidner | Chen, Fernández-Val & Weidner (2021) |
|-------|------------|----------------|--------------------------------------|
| $\lambda_i$ | $\lambda_i$ | $\lambda_i$ | $\lambda_i$ |
| $f_t$ | $F_t$ | $f_t$ | $\gamma_t$ or $f_t$ |
| $R$ | $r$ | $R$ (used), $R_0$ (true) | $R$ |
| $\gamma_t$ | $\xi_t$ | | |
| $Y$ | $T \times N$ | $N \times T$ | $N \times T$ |
