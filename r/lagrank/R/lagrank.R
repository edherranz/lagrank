# Lag-pair rank tests for unit roots.
#
# A series with a unit root is cointegrated with its own lag: x_t - x_{t-k} is a sum of k
# increments. lagged_series_test() applies Johansen's reduced-rank regression to the pair
# (x_t, x_{t-k}) and tests "exactly one stationary combination" against "two". The statistic is
# -T log(1 - lambda_2), lambda_2 being the smallest squared canonical correlation between the
# differences and the lagged levels of the pair. Under the null it has the law of the squared
# Dickey-Fuller t-ratio, so the test is two-sided.
#
# Numerical conventions. Every statistic is unchanged when the series is multiplied
# by a constant and, when a constant is fitted, when a constant is added. The functions therefore
# remove the mean (if a constant is fitted) and the unit of each series before any regression,
# solve regressions by QR, and stop when a design has lost rank, when there are not more
# observations than coefficients, or when a residual variance is zero.

.rank_tol <- 1e-9     # at this limit the statistics keep about six digits (replication/precision_check.py)
.p_floor <- 0.001
.short_series <- 100
.explosive_tol <- 1e-6 # a fitted null model is called unstable when a root has modulus above 1 + this

# ---- input checks ---------------------------------------------------------------------------
.as_series <- function(x, name = "x") {
  if (is.data.frame(x)) x <- as.matrix(x)
  if (length(dim(x)) == 2) {
    if (min(dim(x)) != 1) stop(name, " must be a single series (one-dimensional)", call. = FALSE)
    x <- as.vector(x)
  }
  if (length(dim(x)) > 2 || !(is.numeric(x) || is.logical(x))) stop(name, " must be a numeric vector", call. = FALSE)
  x <- as.numeric(x)
  if (any(!is.finite(x))) stop(name, " contains missing or non-finite values", call. = FALSE)
  x
}

.as_int <- function(v, name, lo = NULL, hi = NULL) {
  if (length(v) != 1 || is.logical(v) || !is.numeric(v) || !is.finite(v) || v != round(v))
    stop(name, " must be an integer", call. = FALSE)
  if ((!is.null(lo) && v < lo) || (!is.null(hi) && v > hi))
    stop(name, " must be an integer ", if (is.null(hi)) paste(">=", lo) else paste("between", lo, "and", hi), call. = FALSE)
  as.numeric(v)
}

.check_det <- function(det, allowed = c("none", "const", "trend")) {
  if (length(det) != 1 || !is.character(det) || !det %in% allowed)
    stop("det must be one of ", paste0('"', allowed, '"', collapse = ", "), call. = FALSE)
  det
}

.check_level <- function(level, name = "level") {
  if (length(level) != 1 || !is.numeric(level) || !is.finite(level) || level <= 0 || level >= 1)
    stop(name, " must lie strictly between 0 and 1", call. = FALSE)
  level
}

# Tabulated p-values are known only to lie below 0.001 or above 0.999 beyond these bounds: no decision at such levels.
.at_most <- function(p, level) p <= level * (1 + 1e-12)   # equality must survive the rounding of p / share

.check_cutoff <- function(cutoff) {
  if (!is.numeric(cutoff) || length(cutoff) != 1 || !is.finite(cutoff) || cutoff < 0)
    stop("cutoff must be a finite number that is not negative", call. = FALSE)
}

.check_table_level <- function(level, instead) {
  if (level < .p_floor * (1 - 1e-9) || level >= 1 - .p_floor)
    stop("tabulated p-values are censored to [", .p_floor, ", ", 1 - .p_floor, "] and cannot resolve a level of ", format(level), "; ",
         instead, call. = FALSE)
}

.warn_short <- function(len)
  .cal_warning(paste0("asymptotic p-value for a series of length ", len, ": the test over-rejects in short series ",
                      '(about 7.5% at length 25 and 6.5% at length 50 for a nominal 5%); use pvalue = "simulate"'))

.check_kp <- function(k, p) {
  k <- .as_int(k, "k", 1)
  if (is.character(p)) {
    if (!identical(p, "max")) stop('p must be an integer or "max"', call. = FALSE)
    p <- k - 1
  }
  p <- .as_int(p, "p")
  if (p < 0 || p > k - 1) stop("p must satisfy 0 <= p <= k - 1 (the regression is singular otherwise)", call. = FALSE)
  list(k = k, p = p)
}

.cal_warning <- function(msg) {
  warning(structure(list(message = msg, call = NULL),
                    class = c("lagrank_calibration_warning", "warning", "condition")))
}

# A regression has lost rank or fits exactly, on the data or on a reference path: the statistic or its
# comparison is not defined. Class "lagrank_singular_error", so that callers can tell it from bad input.
.stop_singular <- function(...) {
  stop(structure(list(message = paste0(...), call = NULL), class = c("lagrank_singular_error", "error", "condition")))
}

# Root mean square by column, safe for very large and very small units.
.rms <- function(d, what = "the series is constant") {
  d <- as.matrix(d)
  top <- apply(abs(d), 2, max)
  if (any(!is.finite(top))) stop("the differences overflow; divide the data by a constant first", call. = FALSE)
  if (any(top == 0)) stop(what, call. = FALSE)
  unname(top * sqrt(colMeans(sweep(d, 2, top, "/")^2)))
}

# v with values that differ only by rounding (relative gap below 1e-9) made equal, so that ranks count them as
# ties. A symmetric function of the entries: it does not matter which one belongs to the data.
.snap <- function(v) {
  o <- order(v)
  s <- v[o]
  k <- length(s)
  if (k < 2) return(v)
  new <- c(TRUE, (s[-1] - s[-k] > 1e-9 * pmax(1, pmin(pmax(abs(s[-1]), abs(s[-k])), 1e300))) %in% TRUE)
  v[o] <- s[which(new)[cumsum(new)]]
  v
}

# Position of the smallest value; of the first one if several are equal up to rounding.
.first_min <- function(v, floor = 0) {
  lo <- min(v)
  which(v <= lo + 1e-9 * max(floor, abs(lo)))[1]
}

.check_signs <- function(signs, columns) {
  S <- as.matrix(signs)
  if (!is.numeric(S) || nrow(S) < 1 || ncol(S) != columns || anyNA(S) || any(abs(S) != 1))
    stop("signs must be a matrix of +1 and -1 with at least one row and ", columns, " columns", call. = FALSE)
  storage.mode(S) <- "double"
  S
}

# Remove the mean (if a constant is fitted) and the unit. The statistics are invariant to both.
.standardize <- function(x, det) {
  s <- .rms(diff(x))
  if (det == "none") return(x / s)
  x <- (x - x[1]) / s                                       # first value, then mean: exact for a small movement on a high level
  x - mean(x)
}

.with_seed <- function(seed, expr) {
  if (!is.null(seed)) {
    old <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv()) else NULL
    on.exit(if (is.null(old)) rm(".Random.seed", envir = globalenv())
            else assign(".Random.seed", old, envir = globalenv()))
    set.seed(seed)
  }
  force(expr)
}

# ---- linear algebra ---------------------------------------------------------------------------
.det_cols <- function(n, det) {
  switch(det,
    none = matrix(0, n, 0),
    const = matrix(1, n, 1),
    trend = cbind(rep(1, n), seq_len(n)),
    stop('det must be one of "none", "const", "trend"'))
}

# QR of X with columns scaled to unit length; stops if X has lost rank.
.qr_checked <- function(X, what) {
  n <- nrow(X)
  cc <- ncol(X)
  if (n <= cc) stop(what, ": ", n, " observations for ", cc, " coefficients; use fewer lags or a longer series", call. = FALSE)
  scale <- sqrt(colSums(X * X))
  if (any(scale == 0)) .stop_singular(what, ": a regressor is identically zero")
  q <- qr(sweep(X, 2, scale, "/"), tol = .rank_tol)
  d <- abs(diag(qr.R(q)))
  if (q$rank < cc || min(d) <= .rank_tol * max(d))
    .stop_singular(what, ": the regressors are collinear to working precision",
         " (this also happens when a series grows so fast, as with a root well above one over a long sample, that its successive differences are proportional to nine digits)")
  list(qr = q, scale = scale)
}

# Least squares by QR: coefficients, residuals, diagonal of (X'X)^{-1}.
.ls <- function(X, y, what = "regression") {
  f <- .qr_checked(X, what)
  Rinv <- backsolve(qr.R(f$qr), diag(ncol(X)))
  list(coef = unname(qr.coef(f$qr, y)) / f$scale, resid = qr.resid(f$qr, y), v = rowSums(Rinv^2) / f$scale^2)
}

.resid <- function(A, W, what = "regression on the lagged differences") {
  if (ncol(W) == 0) A else qr.resid(.qr_checked(W, what)$qr, A)
}

# -n * sum(log(1 - lambda)) from the complements 1 - lambda; infinite only for an exact fit (sines below 1e-13)
.neg_n_log <- function(n, comp) if (any(comp <= 1e-26)) Inf else -n * sum(log(comp))

johansen_eigen <- function(Y, p = 0, det = "const", nobs = NULL) {
  if (is.data.frame(Y)) Y <- as.matrix(Y)
  if (is.null(dim(Y))) Y <- matrix(Y, ncol = 1)
  if (length(dim(Y)) != 2 || !is.numeric(Y) || ncol(Y) < 1) stop("Y must be a numeric series or matrix (observations x series)", call. = FALSE)
  storage.mode(Y) <- "double"
  if (any(!is.finite(Y))) stop("data contain missing or non-finite values", call. = FALSE)
  .check_det(det)
  p <- .as_int(p, "p", 0)
  L <- nrow(Y)
  m <- ncol(Y)
  if (L < p + 3) stop("too few observations for this lag order", call. = FALSE)
  scale <- .rms(diff(Y), "a series is constant")
  if (det != "none") Y <- sweep(Y, 2, Y[1, ], "-")
  Y <- sweep(Y, 2, scale, "/")
  if (det != "none") Y <- sweep(Y, 2, colMeans(Y), "-")
  dY <- diff(Y)
  idx <- (p + 1):(L - 1)
  Y0 <- dY[idx, , drop = FALSE]
  Y1 <- Y[idx, , drop = FALSE]
  n <- length(idx)
  W <- .det_cols(n, det)
  for (i in seq_len(p)) W <- cbind(W, dY[idx - i, , drop = FALSE])
  if (!is.null(nobs)) {
    nobs <- .as_int(nobs, "nobs", 1)
    if (nobs > n) stop("nobs = ", nobs, " exceeds the ", n, " available observations", call. = FALSE)
    keep <- (n - nobs + 1):n
    Y0 <- Y0[keep, , drop = FALSE]
    Y1 <- Y1[keep, , drop = FALSE]
    W <- W[keep, , drop = FALSE]
    n <- nobs
  }
  if (n <= ncol(W) + 2 * m) stop("too few observations for this lag order", call. = FALSE)
  R0 <- .resid(Y0, W)
  R1 <- .resid(Y1, W)
  # against the norm before the projection: a column that was wholly explained leaves only rounding
  if (any(colSums(R0^2) <= .rank_tol^2 * colSums(Y0^2)) || any(colSums(R1^2) <= .rank_tol^2 * colSums(Y1^2)))
    .stop_singular("the deterministic terms and lagged differences explain the differences or the lagged levels completely")
  for (R in list(R0, R1)) {
    s <- svd(R, nu = 0, nv = 0)$d
    if (s[length(s)] <= .rank_tol * s[1]) .stop_singular("a residual moment matrix is singular to working precision")
  }
  # tol = 0: with its default 1e-7 qr() leaves nearly collinear columns unreduced, and qr.Q() is then wrong for them
  q0 <- qr(R0, tol = 0)
  q1 <- qr(R1, tol = 0)
  Q0 <- qr.Q(q0)
  Q1 <- qr.Q(q1)
  sv <- svd(crossprod(Q0, Q1))
  # 1 - lambda without cancellation: the sines are the singular values of what Q1 leaves of Q0
  sines <- rev(svd(Q0 - Q1 %*% crossprod(Q1, Q0), nu = 0, nv = 0)$d)
  comp <- ifelse(sv$d^2 > 0.5, sines^2, 1 - sv$d^2)
  beta <- matrix(0, m, m)
  beta[q1$pivot, ] <- backsolve(qr.R(q1), sv$v)
  list(eigenvalues = pmin(pmax(sv$d^2, 0), 1), vectors = beta / scale, nobs = n, complement = comp)
}

adf_tau <- function(x, lags = 0, det = "const", nobs = NULL) {
  x <- .as_series(x)
  .check_det(det)
  lags <- .as_int(lags, "lags", 0)
  if (length(x) < lags + 3) stop("series too short for this number of lagged differences", call. = FALSE)
  x <- .standardize(x, det)
  dx <- diff(x)
  idx <- (lags + 1):length(dx)
  y <- dx[idx]
  n <- length(idx)
  X <- cbind(x[idx], .det_cols(n, det))
  for (i in seq_len(lags)) X <- cbind(X, dx[idx - i])
  if (!is.null(nobs)) {
    nobs <- .as_int(nobs, "nobs", 1)
    if (nobs > n) stop("nobs = ", nobs, " exceeds the ", n, " available observations", call. = FALSE)
    keep <- (n - nobs + 1):n
    y <- y[keep]
    X <- X[keep, , drop = FALSE]
    n <- nobs
  }
  fit <- .ls(X, y, "Dickey-Fuller regression")
  nu <- n - ncol(X)
  s2 <- sum(fit$resid^2) / nu
  if (!(s2 > 1e-24 * sum(y^2))) .stop_singular("Dickey-Fuller regression: the residual variance is zero (exact fit)")
  list(t = fit$coef[1] / sqrt(s2 * fit$v[1]), slope = fit$coef[1], df = nu, nobs = n)
}

# ---- tables -----------------------------------------------------------------------------------
.table <- function(m, det) {
  key <- paste0(det, "_", m)
  q <- .lagrank_tables[[key]]
  if (is.null(q)) stop("no table for det = '", det, "' with m = ", m, " common trends", call. = FALSE)
  q
}

critical_values <- function(m = 1, det = "const") {
  q <- .table(m, det)
  out <- approx(.lagrank_tables$probs, q, xout = c(0.90, 0.95, 0.99))$y
  names(out) <- c("10%", "5%", "1%")
  out
}

pvalue_from_table <- function(stat, m = 1, det = "const") {
  q <- .table(m, det)
  stat <- as.numeric(stat)
  if (length(stat) != 1 || is.na(stat) || stat < 0) stop("the statistic must be a number that is not negative", call. = FALSE)
  cdf <- if (is.infinite(stat)) 1 else approx(q, .lagrank_tables$probs, xout = stat, yleft = 0, yright = 1, ties = "ordered")$y
  min(max(round(1 - cdf, 12), .p_floor), 1 - .p_floor)     # rounded: a tabulated critical value gives its level exactly
}

format_pvalue <- function(p, tabulated = TRUE) {
  if (is.null(p) || is.na(p)) return("n/a")
  if (tabulated && p <= .p_floor * (1 + 1e-9)) return(paste("<=", format(.p_floor)))
  if (tabulated && p >= (1 - .p_floor) * (1 - 1e-9)) return(paste(">=", format(1 - .p_floor)))
  format(signif(p, 4))
}

.p_text <- function(p, tabulated) {
  t <- format_pvalue(p, tabulated)
  if (substr(t, 1, 1) %in% c("<", ">", "n")) t else paste("=", t)
}

# Decision convention used throughout: reject when the p-value is at most the level.
.rejects <- function(p, level, tabulated) {
  level <- .check_level(level)
  if (tabulated && level < .p_floor)
    stop("tabulated p-values cannot resolve levels below ", format(.p_floor), "; use simulated p-values", call. = FALSE)
  p <= level
}

# ---- single series ----------------------------------------------------------------------------
.lag_eig <- function(x, k, p, det) {
  L <- length(x)
  johansen_eigen(cbind(x[(k + 1):L], x[1:(L - k)]), p, det)
}

# t-ratio of the Dickey-Fuller regression with k + p lagged differences on the same n rows, or NULL.
.sign_t <- function(x, k, p, det, n) tryCatch(adf_tau(x, k + p, det, nobs = n), error = function(e) NULL)

simulate_null <- function(length, k = 3, p = 1, det = "const", nsim = 2000, seed = NULL) {
  length <- .as_int(length, "length", 8)
  kp <- .check_kp(k, p)
  .check_det(det)
  .null_draws(length, kp$k, kp$p, det, .as_int(nsim, "nsim", 1), seed)
}

.null_draws <- function(length, k, p, det, nsim, seed, prepare = identity) {
  .with_seed(seed, {
    stat <- lam1 <- numeric(nsim)
    for (i in seq_len(nsim)) {
      je <- .lag_eig(prepare(cumsum(rnorm(length))), k, p, det)
      stat[i] <- .neg_n_log(je$nobs, je$complement[2])
      lam1[i] <- je$eigenvalues[1]
    }
    list(statistic = stat, first.eigenvalue = lam1)
  })
}

.direction <- function(sg) {
  if (is.null(sg)) "not available (too few observations for the sign regression)"
  else if (sg$t < 0) "lower tail (negative slope)" else "upper tail (positive slope)"
}

lagged_series_test <- function(x, k = 3, p = 1, det = c("const", "none", "trend"),
                               pvalue = c("asymptotic", "simulate"), nsim = 2000, seed = NULL) {
  dname <- paste(deparse(substitute(x)), collapse = "")
  det <- match.arg(det)
  .lagged_test(.as_series(x), k, p, det, match.arg(pvalue), nsim, seed, dname)
}

# `prepare` is applied to every simulated random walk: the treatment that x has had already.
.lagged_test <- function(x, k, p, det, pvalue, nsim, seed, dname, prepare = identity) {
  kp <- .check_kp(k, p)
  k <- kp$k
  p <- kp$p
  if (length(x) < k + p + 1 + 10 + 4 * (p + 1)) stop("series too short for this k and p", call. = FALSE)
  len <- length(x)
  x <- .standardize(x, det)
  je <- .lag_eig(x, k, p, det)
  n <- je$nobs
  stat <- .neg_n_log(n, je$complement[2])
  if (!is.finite(stat)) .cal_warning("the second canonical correlation is one: the pair regression fits exactly")
  df <- adf_tau(x, 0, det, nobs = n)
  sg <- .sign_t(x, k, p, det, n)
  exact <- NULL
  if (p == k - 1 && !is.null(sg))
    exact <- list(adf.lags = 2 * k - 1, adf.t = sg$t, df = sg$df, statistic.from.adf = n * log1p(sg$t^2 / sg$df))
  if (pvalue == "asymptotic") {
    pv <- pvalue_from_table(stat, 1, det)
    pm <- "asymptotic, squared Dickey-Fuller law"
    if (len < .short_series) .warn_short(len)
  } else {
    nsim <- .as_int(nsim, "nsim", 1)
    sims <- .null_draws(len, k, p, det, nsim, seed, prepare)$statistic
    pv <- (1 + sum(sims >= stat)) / (nsim + 1)
    pm <- paste0("simulated, ", nsim, " Gaussian random walks")
  }
  out <- list(
    statistic = c(LR = stat), parameter = c(k = k, p = p), p.value = pv,
    alternative = "the autoregressive root differs from one (either tail)",
    method = "Lagged-series rank test for a unit root", data.name = dname,
    eigenvalues = je$eigenvalues, first.eig.target = 1 / (k - p), nobs = n, det = det,
    tau = df$t, slope = df$slope, direction = .direction(sg),
    sign.t = if (is.null(sg)) NA_real_ else sg$t, sign.lags = k + p,
    critical.values = critical_values(1, det), pvalue.method = pm, adf.identity = exact)
  class(out) <- c("lagrank_test", "htest")
  out
}

print.lagrank_test <- function(x, ...) {
  NextMethod()
  cv <- x$critical.values
  tab <- startsWith(x$pvalue.method, "asymptotic")
  cat("deterministic terms: ", x$det, "; observations: ", x$nobs, "; p-value ", .p_text(x$p.value, tab),
      " (", x$pvalue.method, ")\n", sep = "")
  cat("asymptotic critical values: ", paste0(names(cv), " ", formatC(cv, digits = 2, format = "f"), collapse = ", "), "\n", sep = "")
  cat("eigenvalues: ", formatC(x$eigenvalues[1], digits = 4, format = "f"), " (value for independent increments ",
      formatC(x$first.eig.target, digits = 4, format = "f"), "), ",
      formatC(x$eigenvalues[2], digits = 6, format = "f"), "\n", sep = "")
  cat("Dickey-Fuller t-ratio on the same sample: ", formatC(x$tau, digits = 4, format = "f"),
      "; its square: ", formatC(x$tau^2, digits = 4, format = "f"), "\n", sep = "")
  cat("t-ratio that gives the statistic its sign: ",
      if (is.na(x$sign.t)) "not available" else paste0(formatC(x$sign.t, digits = 4, format = "f"),
        " (Dickey-Fuller regression with ", x$sign.lags, " lagged differences)"), "\n", sep = "")
  cat("tail of that t-ratio in which the statistic lies: ", x$direction, "\n", sep = "")
  invisible(x)
}

# ---- several series ---------------------------------------------------------------------------
.stack_stats <- function(Y, k, p) {
  L <- nrow(Y)
  n <- ncol(Y)
  je <- johansen_eigen(cbind(Y[(k + 1):L, , drop = FALSE], Y[1:(L - k), , drop = FALSE]), p, "const")
  list(stats = vapply(0:(n - 1), function(r) .neg_n_log(je$nobs, je$complement[(n + r + 1):(2 * n)]), numeric(1)),
       eigenvalues = je$eigenvalues, nobs = je$nobs)
}

stacked_rank_test <- function(Y, k = 3, p = 1, level = 0.05, pvalue = c("asymptotic", "simulate"),
                              nsim = 1000, seed = NULL) {
  pvalue <- match.arg(pvalue)
  if (is.data.frame(Y)) Y <- as.matrix(Y)
  if (length(dim(Y)) != 2 || !is.numeric(Y)) stop("Y must be a numeric matrix (observations x series)", call. = FALSE)
  if (any(!is.finite(Y))) stop("Y contains missing or non-finite values", call. = FALSE)
  kp <- .check_kp(k, p)
  k <- kp$k
  p <- kp$p
  level <- .check_level(level)
  if (pvalue == "asymptotic") .check_table_level(level, 'use another level or pvalue = "simulate"')
  L <- nrow(Y)
  n <- ncol(Y)
  st <- .stack_stats(Y, k, p)
  simulate <- pvalue == "simulate"
  if (simulate) {
    nsim <- .as_int(nsim, "nsim", 1)
    if ((nsim + 1) * level < 1)
      stop("nsim = ", nsim, " cannot resolve level ", format(level), "; use at least ", ceiling(1 / level) - 1, " draws", call. = FALSE)
    pm <- paste0("simulated, ", nsim, " systems of independent Gaussian random walks (exact for r = 0 only)")
  } else {
    pm <- "asymptotic (tabulated limit laws)"
    if (n >= 2 && st$nobs < 100 * n)
      .cal_warning(paste0("asymptotic p-values with ", n, " series and ", st$nobs, " observations over-reject ",
                          '(about 11% for a nominal 5% with 4 series and 200 observations); use pvalue = "simulate"'))
  }
  tab <- data.frame(r = 0:(n - 1), common.trends = n:1, statistic = st$stats, cv05 = NA_real_, p.value = NA_real_)
  est <- NA_integer_
  open <- TRUE
  note <- ""
  .with_seed(if (simulate) seed else NULL, {
    for (r in 0:(n - 1)) {
      m <- n - r
      have <- !is.null(.lagrank_tables[[paste0("const_", m)]])
      if (have) tab$cv05[r + 1] <- critical_values(m, "const")[["5%"]]
      if (simulate) {
        sims <- vapply(seq_len(nsim), function(i)
          .stack_stats(apply(matrix(rnorm(L * m), L, m), 2, cumsum), k, p)$stats[1], numeric(1))
        tab$p.value[r + 1] <- (1 + sum(sims >= st$stats[r + 1])) / (nsim + 1)
      } else if (have) {
        tab$p.value[r + 1] <- pvalue_from_table(st$stats[r + 1], m, "const")
      }
      if (open) {
        if (is.na(tab$p.value[r + 1])) {
          open <- FALSE
          note <- paste0("no tabulated law for ", m, " common trends (tables stop at 6), so the sequence of tests ",
                         'cannot start or continue; use pvalue = "simulate"')
        } else if (tab$p.value[r + 1] > level) {
          est <- r
          open <- FALSE
        }
      }
    }
  })
  if (open) {
    est <- n
    note <- paste0("every rank below ", n, " is rejected; within the I(1) model this leaves no common trend")
  }
  out <- list(k = k, p = p, nobs = st$nobs, n = n, eigenvalues = st$eigenvalues, table = tab, rank.estimate = est,
              level = level, pvalue.method = pm, note = note)
  class(out) <- "lagrank_stacked"
  out
}

print.lagrank_stacked <- function(x, ...) {
  cat("Stacked rank test: (Y_t, Y_{t-k}), rank n + r against higher rank\n")
  cat("series n = ", x$n, ", lag k = ", x$k, ", lagged differences p = ", x$p, ", observations: ", x$nobs, "\n", sep = "")
  cat("p-values: ", x$pvalue.method, "\n", sep = "")
  print(x$table, row.names = FALSE, digits = 5)
  cat("estimated number of cointegrating relations among the series: ",
      if (is.na(x$rank.estimate)) "not available" else x$rank.estimate, "\n", sep = "")
  if (nzchar(x$note)) cat("note: ", x$note, "\n", sep = "")
  invisible(x)
}
