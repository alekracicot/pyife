# Fit every replication of one design with one R estimator. Write a CSV.
#
# Usage:
#   Rscript fit_linear_ife.R --estimator xtife|xtife_bc|fect|fect_mc --data panels.csv \
#     --out fits.csv --unit i --time t --outcome y --covariates x1,x2 \
#     --r 2 --force none --tol 1e-8 --max-iter 1000 [--lambda 0.01,0.02]
#
# panels.csv stacks all replications, with a `rep` column. fits.csv has one row
# per replication and coefficient:
#   rep, coef, beta_hat, se, converged, n_iter, seconds, message
#
# seconds is the fit only; reading data and loading the package are excluded.
# xtife returns the raw least-squares coefficient (bias_corr = FALSE) and its
# homoskedastic standard error. xtife_bc returns the bias-corrected coefficient
# (bias_corr = TRUE) and the robust (HC1) standard error. Complete panels use
# ife(); panels with missing cells use ife_unbalanced(). fect::interFE picks
# its own unbalanced path and returns the point estimate only. fect_mc is
# fect's matrix completion (method = "mc"): the nuclear norm fit at the given
# lambda, one per replication, point estimate only.

options(warn = 1)

parse_args <- function(args) {
  out <- list()
  for (i in seq(1L, length(args), by = 2L)) {
    key <- args[[i]]
    if (!startsWith(key, "--") || i == length(args)) {
      stop("Expected --key value pairs, got: ", key)
    }
    out[[substring(key, 3L)]] <- args[[i + 1L]]
  }
  out
}

first_present <- function(object, candidates) {
  for (name in candidates) {
    if (!is.null(object[[name]])) {
      return(object[[name]])
    }
  }
  NULL
}

as_named_numeric <- function(value, covariates) {
  if (is.null(value)) {
    return(setNames(rep(NA_real_, length(covariates)), covariates))
  }
  if (is.matrix(value) || is.data.frame(value)) {
    labels <- rownames(value)
    value <- as.numeric(value[, 1L])
  } else {
    labels <- names(value)
    value <- as.numeric(value)
  }
  if (is.null(labels) && length(value) == length(covariates)) {
    labels <- covariates
  }
  setNames(value, labels)[covariates]
}

fit_xtife <- function(sub, formula, index, opt, balanced) {
  bias_corr <- opt$estimator == "xtife_bc"
  common <- list(
    formula = formula, data = sub, index = index, r = opt$r, force = opt$force,
    se = if (bias_corr) "robust" else "standard", bias_corr = bias_corr,
    tol = opt$tol, max_iter = opt$max_iter
  )
  fit <- if (balanced) {
    do.call(xtife::ife, c(common, method = "static"))
  } else {
    do.call(xtife::ife_unbalanced, c(common, init = "ols", exog = "strict"))
  }
  list(beta = fit$coef, se = fit$se, n_iter = fit$n_iter, converged = fit$converged)
}

fit_fect <- function(sub, formula, index, opt, balanced) {
  fit <- fect::interFE(
    formula = formula, data = sub, index = index, r = opt$r, force = opt$force,
    se = FALSE, tol = opt$tol, max_iteration = opt$max_iter
  )
  fect_result(fit, opt)
}

fit_fect_mc <- function(sub, formula, index, opt, balanced) {
  # fect needs a treated cell. The last row is treated, which drops it from
  # the fit: one cell fewer than pyife's nuclear_norm. min.T0 = 1 keeps that
  # unit even when it has fewer than fect's default five untreated periods.
  sub$fect_treated <- 0
  sub$fect_treated[nrow(sub)] <- 1
  fit <- fect::fect(
    formula = stats::update(formula, . ~ fect_treated + .), data = sub, index = index,
    method = "mc", lambda = opt$lambda, CV = FALSE, force = opt$force, se = FALSE,
    min.T0 = 1, tol = opt$tol, max.iteration = opt$max_iter
  )
  fect_result(fit, opt)
}

fect_result <- function(fit, opt) {
  # fect returns its iteration count but no convergence flag: it stopped
  # early exactly when the count is below the cap.
  n_iter <- first_present(fit, c("niter", "n_iter"))
  converged <- fit[["converged"]]
  if (is.null(converged)) {
    converged <- !is.null(n_iter) && n_iter < opt$max_iter
  }
  list(
    beta = first_present(fit, c("beta", "coef")),
    se = NULL,
    n_iter = n_iter,
    converged = converged
  )
}

opt <- parse_args(commandArgs(trailingOnly = TRUE))
required <- c(
  "estimator", "data", "out", "unit", "time", "outcome",
  "covariates", "r", "force", "tol", "max-iter"
)
missing <- setdiff(required, names(opt))
if (length(missing) > 0L) {
  stop("Missing arguments: ", paste(missing, collapse = ", "))
}
packages <- c(xtife = "xtife", xtife_bc = "xtife", fect = "fect", fect_mc = "fect")
if (!opt$estimator %in% names(packages)) {
  stop("estimator must be one of: ", paste(names(packages), collapse = ", "))
}
package <- packages[[opt$estimator]]
if (!requireNamespace(package, quietly = TRUE)) {
  stop("R package '", package, "' is not installed")
}
suppressPackageStartupMessages(loadNamespace(package))

opt$r <- as.integer(opt$r)
opt$tol <- as.numeric(opt$tol)
opt$max_iter <- as.integer(opt[["max-iter"]])
covariates <- strsplit(opt$covariates, ",", fixed = TRUE)[[1]]
formula <- stats::as.formula(paste(opt$outcome, "~", paste(covariates, collapse = " + ")))
index <- c(opt$unit, opt$time)
fit_one <- list(
  xtife = fit_xtife, xtife_bc = fit_xtife, fect = fit_fect, fect_mc = fit_fect_mc
)[[opt$estimator]]
lambdas <- as.numeric(strsplit(if (is.null(opt$lambda)) "" else opt$lambda, ",")[[1]])

panels <- utils::read.csv(opt$data, stringsAsFactors = FALSE)
rows <- list()
for (rep in sort(unique(panels$rep))) {
  sub <- panels[panels$rep == rep, setdiff(names(panels), "rep")]
  opt$lambda <- lambdas[rep + 1L]
  balanced <- nrow(sub) == length(unique(sub[[opt$unit]])) * length(unique(sub[[opt$time]]))
  message <- ""
  fit <- NULL
  elapsed <- system.time(
    fit <- tryCatch(
      fit_one(sub, formula, index, opt, balanced),
      error = function(e) {
        message <<- conditionMessage(e)
        NULL
      }
    )
  )[["elapsed"]]
  if (is.null(fit)) {
    fit <- list(beta = NULL, se = NULL, n_iter = NA, converged = FALSE)
    elapsed <- NA
  }
  rows[[length(rows) + 1L]] <- data.frame(
    rep = rep,
    coef = covariates,
    beta_hat = as_named_numeric(fit$beta, covariates),
    se = as_named_numeric(fit$se, covariates),
    converged = isTRUE(fit$converged),
    n_iter = if (length(fit$n_iter) == 1L) as.numeric(fit$n_iter) else NA,
    seconds = elapsed,
    message = gsub("[\r\n]+", " ", message),
    row.names = NULL
  )
}
utils::write.csv(do.call(rbind, rows), opt$out, row.names = FALSE)
