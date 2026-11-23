# Fit one linear IFE panel and print a single JSON object on stdout.
#
# Usage:
#   Rscript fit_linear_ife.R --package xtife|fect --data panel.csv \
#     --unit i --time t --outcome y --covariates x1,x2 \
#     --r 2 --force none --balanced true --tol 1e-8 --max-iter 1000
#
# seconds is the fit only. Reading the CSV and loading the package are excluded.
# xtife returns the raw least-squares coefficient (bias_corr = FALSE) and its
# homoskedastic analytical standard error. Balanced panels use ife(); panels
# with missing cells use ife_unbalanced(). fect::interFE selects its unbalanced
# path from the row count and returns the point estimate only.

options(warn = 1)

parse_args <- function(args) {
  out <- list()
  i <- 1L
  while (i <= length(args)) {
    key <- args[[i]]
    if (!startsWith(key, "--")) {
      stop("Expected a --key value pair, got: ", key)
    }
    name <- substring(key, 3L)
    if (i == length(args)) {
      stop("Missing value for --", name)
    }
    out[[name]] <- args[[i + 1L]]
    i <- i + 2L
  }
  out
}

json_number <- function(x) {
  if (length(x) != 1L || is.na(x)) "null" else sprintf("%.16g", as.numeric(x))
}

json_bool <- function(x) {
  if (isTRUE(x)) "true" else "false"
}

named_vector <- function(object, candidates) {
  for (name in candidates) {
    value <- object[[name]]
    if (!is.null(value)) {
      return(value)
    }
  }
  NULL
}

as_named_numeric <- function(value) {
  if (is.null(value)) {
    return(setNames(numeric(0), character(0)))
  }
  if (is.matrix(value) || is.data.frame(value)) {
    labels <- rownames(value)
    numbers <- as.numeric(value[, 1L])
  } else {
    labels <- names(value)
    numbers <- as.numeric(value)
  }
  if (is.null(labels)) {
    labels <- rep("", length(numbers))
  }
  setNames(numbers, labels)
}

opt <- parse_args(commandArgs(trailingOnly = TRUE))
required <- c(
  "package", "data", "unit", "time", "outcome",
  "covariates", "r", "force", "balanced", "tol", "max-iter"
)
missing <- required[!required %in% names(opt)]
if (length(missing) > 0L) {
  stop("Missing arguments: ", paste(missing, collapse = ", "))
}

package <- opt[["package"]]
if (!package %in% c("xtife", "fect")) {
  stop("package must be xtife or fect")
}
if (!requireNamespace(package, quietly = TRUE)) {
  stop("R package '", package, "' is not installed")
}

covariates <- strsplit(opt[["covariates"]], ",", fixed = TRUE)[[1]]
df <- utils::read.csv(opt[["data"]], stringsAsFactors = FALSE)
formula <- stats::as.formula(
  paste(opt[["outcome"]], "~", paste(covariates, collapse = " + "))
)
r <- as.integer(opt[["r"]])
tol <- as.numeric(opt[["tol"]])
max_iter <- as.integer(opt[["max-iter"]])
index <- c(opt[["unit"]], opt[["time"]])

balanced <- tolower(opt[["balanced"]]) %in% c("true", "1")
elapsed <- system.time({
  if (package == "xtife") {
    if (balanced) {
      fit <- xtife::ife(
        formula = formula,
        data = df,
        index = index,
        r = r,
        force = opt[["force"]],
        se = "standard",
        bias_corr = FALSE,
        method = "static",
        tol = tol,
        max_iter = max_iter
      )
    } else {
      fit <- xtife::ife_unbalanced(
        formula = formula,
        data = df,
        index = index,
        r = r,
        force = opt[["force"]],
        se = "standard",
        init = "ols",
        bias_corr = FALSE,
        exog = "strict",
        tol = tol,
        max_iter = max_iter
      )
    }
    beta <- fit$coef
    se <- fit$se
    n_iter <- fit$n_iter
    converged <- fit$converged
  } else {
    fit <- fect::interFE(
      formula = formula,
      data = df,
      index = index,
      r = r,
      force = opt[["force"]],
      se = FALSE,
      tol = tol,
      max_iteration = max_iter
    )
    beta <- named_vector(fit, c("beta", "coef"))
    se <- named_vector(fit, c("se", "std.error"))
    n_iter <- named_vector(fit, c("niter", "n_iter"))
    converged <- fit[["converged"]]
    if (is.null(converged)) {
      converged <- TRUE
    }
  }
})

beta <- as_named_numeric(beta)
se <- as_named_numeric(se)
if (length(beta) == 0L) {
  stop("Estimator returned no coefficients")
}
if (all(names(beta) == "") && length(beta) == length(covariates)) {
  names(beta) <- covariates
}
if (any(!covariates %in% names(beta))) {
  stop(
    "Estimator coefficient names do not match covariates: ",
    paste(names(beta), collapse = ", ")
  )
}

beta_json <- paste(vapply(beta[covariates], json_number, character(1)), collapse = ",")
if (length(se) == 0L || any(!covariates %in% names(se))) {
  se_json <- paste(rep("null", length(covariates)), collapse = ",")
} else {
  se_json <- paste(vapply(se[covariates], json_number, character(1)), collapse = ",")
}
n_iter_json <- if (length(n_iter) == 1L) json_number(n_iter) else "null"

cat(
  '{"beta_hat":[', beta_json,
  '],"se":[', se_json,
  '],"converged":', json_bool(isTRUE(converged)),
  ',"n_iter":', n_iter_json,
  ',"seconds":', json_number(elapsed[["elapsed"]]),
  "}\n",
  sep = ""
)
