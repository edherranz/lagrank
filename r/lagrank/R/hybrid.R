# The ERS-lagged-series unit-root test (Herranz, 2016, Section 2.3) and its ingredients.
#
# The lagged-series statistic is two-sided but has less power than the tests of Elliott,
# Rothenberg and Stock (1996, "ERS") in the lower tail; the ERS tests are one-sided and have no
# power in the upper tail. ers_lagged_test() joins them: an ERS test looks at the lower tail, the
# lagged-series statistic at the upper tail.
#
# Calibration. The tabulated p-values are for Gaussian random walks without lagged differences at
# lengths 50 to 2000. They are approximations when lags are fitted and for short series. They are
# refused below length 50 and come with a warning below length 100 (200 when a trend is fitted). pvalue = "simulate"
# recomputes both statistics on Gaussian random walks of the same length with the same settings.

.cbar <- c(const = -7, trend = -13.5)
.thesis_cutoff <- 20.09299
.min_table_length <- 50

.check_ers_det <- function(det) {
  if (length(det) != 1 || !is.character(det) || !det %in% names(.cbar))
    stop('det must be "const" or "trend" for the ERS tests', call. = FALSE)
}

# GLS detrending of a standardized series.
.gls <- function(xs, det) {
  L <- length(xs)
  a <- 1 + .cbar[[det]] / L
  z <- .det_cols(L, det)
  quasi <- function(r) {
    xa <- c(xs[1], xs[-1] - r * xs[-L])
    za <- rbind(z[1, , drop = FALSE], z[-1, , drop = FALSE] - r * z[-L, , drop = FALSE])
    fit <- .ls(za, xa, "GLS detrending regression")
    list(coef = fit$coef, ssr = sum(fit$resid^2))
  }
  qa <- quasi(a)
  list(detrended = xs - drop(z %*% qa$coef), a = a, coef = qa$coef, ssr.a = qa$ssr, ssr.1 = quasi(1)$ssr)
}

gls_detrend <- function(x, det = "const") {
  .check_ers_det(det)
  x <- .as_series(x)
  if (length(x) < 5) stop("series too short", call. = FALSE)
  s <- .rms(diff(x))
  g <- .gls(.standardize(x, det), det)
  coef <- g$coef * s
  coef[1] <- coef[1] + mean(x)
  list(detrended = g$detrended * s, a = g$a, coef = coef, ssr.a = g$ssr.a * s^2, ssr.1 = g$ssr.1 * s^2)
}

.adf_design <- function(x, q, det) {
  dx <- diff(x)
  idx <- (q + 1):length(dx)
  X <- cbind(x[idx], .det_cols(length(idx), det))
  for (i in seq_len(q)) X <- cbind(X, dx[idx - i])
  list(y = dx[idx], X = X)
}

# Number of lagged differences (0..max_lags) minimising BIC on a common sample.
.bic_lag <- function(x, max_lags, det) {
  m <- length(x) - 1 - max_lags
  best <- Inf
  best_q <- 0
  for (q in 0:max_lags) {
    d <- .adf_design(x, q, det)
    n <- length(d$y)
    keep <- (n - m + 1):n
    e <- .ls(d$X[keep, , drop = FALSE], d$y[keep], "lag-selection regression")$resid
    if (!(sum(e^2) / (m - ncol(d$X)) > 1e-24 * sum(d$y[keep]^2)))
      .stop_singular("lag-selection regression: the residual variance is zero (exact fit)")
    bic <- m * log(sum(e^2) / m) + ncol(d$X) * log(m)
    if (bic < best - 1e-12) {
      best <- bic
      best_q <- q
    }
  }
  best_q
}

.resolve_lags <- function(lags, max_lags) {
  if (is.character(lags)) {
    if (!identical(lags, "bic")) stop('lags must be a non-negative integer or "bic"', call. = FALSE)
    return(list(fixed = NULL, max = .as_int(max_lags, "max_lags", 0)))
  }
  q <- .as_int(lags, "lags", 0)
  list(fixed = q, max = q)
}

.ers_stat <- function(xs, type, det, lags, max_lags) {
  g <- .gls(xs, det)
  if (!(sum(g$detrended^2) > 1e-22 * sum(xs^2))) .stop_singular("the deterministic terms explain the series completely")
  if (type == "dfgls") {
    q <- if (is.null(lags)) .bic_lag(g$detrended, max_lags, "none") else lags
    return(list(stat = adf_tau(g$detrended, q, "none")$t, lags = q, a = g$a, lrv = NA_real_))
  }
  q <- if (is.null(lags)) .bic_lag(xs, max_lags, det) else lags
  d <- .adf_design(xs, q, det)
  fit <- .ls(d$X, d$y, "long-run variance regression")
  nc <- ncol(d$X)
  s2 <- sum(fit$resid^2) / (length(d$y) - nc)
  denom <- if (q > 0) 1 - sum(fit$coef[(nc - q + 1):nc]) else 1
  if (!(s2 > 1e-24 * sum(d$y^2)) || abs(denom) < 1e-8) .stop_singular("long-run variance estimate is zero or undefined")
  lrv <- s2 / denom^2
  list(stat = (g$ssr.a - g$a * g$ssr.1) / lrv, lags = q, a = g$a, lrv = lrv)
}

# Quantiles at sample size n: linear in 1/n between the tabulated sizes, clamped at the ends.
.ers_row <- function(key, n) {
  tab <- .lagrank_ers_tables[[key]]
  u <- 1 / .lagrank_ers_tables$sizes
  v <- min(max(1 / n, u[length(u)]), u[1])
  j <- which(u <= v)[1]
  if (j == 1) return(tab[1, ])
  w <- (u[j - 1] - v) / (u[j - 1] - u[j])
  (1 - w) * tab[j - 1, ] + w * tab[j, ]
}

.ers_cdf <- function(stat, key, n) {
  if (is.infinite(stat)) return(if (stat > 0) 1 else 0)
  round(approx(.ers_row(key, n), .lagrank_ers_tables$probs, xout = stat, yleft = 0, yright = 1, ties = "ordered")$y, 12)
}

.clip_p <- function(p) min(max(p, .p_floor), 1 - .p_floor)

ers_critical_values <- function(type = c("ptest", "dfgls"), det = "const", nobs = 2000) {
  type <- match.arg(type)
  .check_ers_det(det)
  nobs <- .as_int(nobs, "nobs", 1)
  out <- approx(.lagrank_ers_tables$probs, .ers_row(paste0(type, "_", det), nobs), xout = c(0.10, 0.05, 0.01))$y
  names(out) <- c("10%", "5%", "1%")
  out
}

# Tabulated p-values: refused below length 50; warning below 100, and below 200 with a trend.
.table_checks <- function(len, what, det) {
  if (len < .min_table_length)
    stop("tabulated p-values for ", what, " start at length ", .min_table_length, "; this series has ", len,
         ' observations: use pvalue = "simulate"', call. = FALSE)
  if (len < (if (det == "trend") 2 * .short_series else .short_series))
    .cal_warning(paste0("tabulated p-values for ", what, " at length ", len, " are rough: with them and lag selection the split ",
                        "rule rejected 6% to 11% of random walks at lengths 50 to 100 for a nominal 5% ",
                        '(guide, table of sizes); use pvalue = "simulate"'))
}

.ers_object <- function(s, type, det, len, pv, pm, dname) {
  out <- list(
    statistic = setNames(s$stat, if (type == "ptest") "P" else "DF-GLS"),
    parameter = c(lags = s$lags), p.value = pv, alternative = "the series is stationary (lower tail)",
    method = paste0("Elliott-Rothenberg-Stock unit-root test: ",
                    if (type == "ptest") "point-optimal P-test" else "DF-GLS t-ratio"),
    data.name = dname, type = type, det = det, lags = s$lags, nobs = len, a = s$a,
    long.run.variance = s$lrv, critical.values = ers_critical_values(type, det, len), pvalue.method = pm)
  class(out) <- c("lagrank_ers", "htest")
  out
}

ers_test <- function(x, type = c("ptest", "dfgls"), det = "const", lags = "bic", max_lags = 4,
                     pvalue = c("table", "simulate"), nsim = 2000, seed = NULL) {
  dname <- paste(deparse(substitute(x)), collapse = "")
  type <- match.arg(type)
  pvalue <- match.arg(pvalue)
  .check_ers_det(det)
  x <- .as_series(x)
  lg <- .resolve_lags(lags, max_lags)
  if (length(x) < 2 * lg$max + 12) stop("series too short for this number of lags", call. = FALSE)
  if (pvalue == "table") .table_checks(length(x), "the ERS statistics", det)
  s <- .ers_stat(.standardize(x, det), type, det, lg$fixed, lg$max)
  if (pvalue == "table") {
    pv <- .clip_p(.ers_cdf(s$stat, paste0(type, "_", det), length(x)))
    pm <- "tabulated null law, no lagged differences"
  } else {
    nsim <- .as_int(nsim, "nsim", 1)
    sims <- .with_seed(seed, vapply(seq_len(nsim), function(i)
      .ers_stat(.standardize(cumsum(rnorm(length(x))), det), type, det, lg$fixed, lg$max)$stat, numeric(1)))
    pv <- (1 + sum(sims <= s$stat)) / (nsim + 1)
    pm <- paste0("simulated, ", nsim, " Gaussian random walks")
  }
  .ers_object(s, type, det, length(x), pv, pm, dname)
}

print.lagrank_ers <- function(x, ...) {
  NextMethod()
  cv <- x$critical.values
  cat("deterministic terms: ", x$det, "; observations: ", x$nobs, "; p-value ",
      .p_text(x$p.value, !startsWith(x$pvalue.method, "simulated,")), " (", x$pvalue.method, ")\n", sep = "")
  cat("critical values (reject below): ", paste0(names(cv), " ", formatC(cv, digits = 2, format = "f"), collapse = ", "),
      "\n", sep = "")
  invisible(x)
}

.signed <- function(xs, k, p, det) {
  je <- .lag_eig(xs, k, p, det)
  n <- je$nobs
  stat <- .neg_n_log(n, je$complement[2])
  a <- tryCatch(adf_tau(xs, k + p, det, nobs = n), error = function(e) {
    msg <- paste0("the regression that signs the statistic (Dickey-Fuller with k + p = ", k + p, " lagged differences on ", n,
                  " observations) cannot be estimated: ", conditionMessage(e))
    if (inherits(e, "lagrank_singular_error")) .stop_singular(msg) else stop(msg, call. = FALSE)
  })
  list(statistic = stat, adf.t = a$t, adf.slope = a$slope, adf.lags = k + p,
       root = sign(a$t) * sqrt(stat), nobs = a$nobs, df = a$df)
}

signed_root <- function(x, k = 3, p = 1, det = "const") {
  x <- .as_series(x)
  .check_det(det)
  kp <- .check_kp(k, p)
  if (length(x) < kp$k + kp$p + 1 + 10 + 4 * (kp$p + 1)) stop("series too short for this k and p", call. = FALSE)
  .signed(.standardize(x, det), kp$k, kp$p, det)
}

.upper_pvalue <- function(root, det, n) .clip_p(round(1 - .ers_cdf(root, paste0("tau_", det), n), 12))

ers_lagged_test <- function(x, k = 3, p = 1, det = "const", ers = c("ptest", "dfgls"), lags = "bic",
                            max_lags = 4, level = 0.05, right_share = 0.2,
                            rule = c("calibrated", "thesis"), det_lagged = NULL, cutoff = 20.09299,
                            pvalue = c("table", "simulate"), nsim = 2000, seed = NULL) {
  dname <- paste(deparse(substitute(x)), collapse = "")
  ers <- match.arg(ers)
  rule <- match.arg(rule)
  pvalue <- match.arg(pvalue)
  .check_ers_det(det)
  if (is.null(det_lagged)) det_lagged <- det
  .check_det(det_lagged)
  level <- .check_level(level)
  right_share <- .check_level(right_share, "right_share")
  kp <- .check_kp(k, p)
  k <- kp$k
  p <- kp$p
  x <- .as_series(x)
  lg <- .resolve_lags(lags, max_lags)
  len <- length(x)
  if (len < max(2 * lg$max + 12, k + p + 1 + 10 + 4 * (p + 1))) stop("series too short for these settings", call. = FALSE)
  .check_cutoff(cutoff)
  smallest <- if (rule == "thesis") level else level * min(right_share, 1 - right_share)
  if (pvalue == "table") {
    if (smallest < .p_floor * (1 - 1e-9))
      stop("tabulated p-values cannot resolve a tail level of ", format(smallest),
           '; use a larger level or pvalue = "simulate"', call. = FALSE)
    .table_checks(len, "the ERS-lagged-series test", if ("trend" %in% c(det, det_lagged)) "trend" else det)
    if (rule == "thesis") .check_table_level(level, 'use another level or pvalue = "simulate"')
  } else {
    nsim <- .as_int(nsim, "nsim", 1)
    if ((nsim + 1) * smallest < 1 - 1e-9)
      stop("nsim = ", nsim, " cannot resolve a tail level of ", format(smallest), "; use at least ",
           ceiling(1 / smallest - 1e-6) - 1, " draws", call. = FALSE)
  }
  s <- .ers_stat(.standardize(x, det), ers, det, lg$fixed, lg$max)
  sr <- .signed(.standardize(x, det_lagged), k, p, det_lagged)
  if (pvalue == "table") {
    p_left <- .clip_p(.ers_cdf(s$stat, paste0(ers, "_", det), len))
    p_right <- .upper_pvalue(sr$root, det_lagged, sr$nobs)
    pm <- "tabulated null laws, no lagged differences"
    em <- "tabulated null law, no lagged differences"
  } else {
    sims <- .with_seed(seed, vapply(seq_len(nsim), function(i) {
      w <- cumsum(rnorm(len))
      c(.ers_stat(.standardize(w, det), ers, det, lg$fixed, lg$max)$stat,
        .signed(.standardize(w, det_lagged), k, p, det_lagged)$root)
    }, numeric(2)))
    p_left <- (1 + sum(sims[1, ] <= s$stat)) / (nsim + 1)
    p_right <- (1 + sum(sims[2, ] >= sr$root)) / (nsim + 1)
    pm <- em <- paste0("simulated, ", nsim, " Gaussian random walks")
  }
  e <- .ers_object(s, ers, det, len, p_left, em, dname)
  if (rule == "thesis") {
    left <- p_left <= level
    right <- sr$statistic >= cutoff
    keep <- !(left || right)
    tail <- if (keep) NA_character_ else if (left) "lower" else if (sr$adf.t > 0) "upper" else "lower"
    decision <- if (keep) "unit root not rejected"
      else if (left) "unit root rejected in the lower tail (ERS test)"
      else paste0("unit root rejected: lagged-series statistic above the fixed cutoff (signing t-ratio is ",
                  if (sr$adf.t > 0) "positive" else "negative", ")")
    pv <- NA_real_
  } else {
    a_left <- p_left / (1 - right_share)
    a_right <- p_right / right_share
    pv <- min(1, a_left, a_right)
    keep <- !.at_most(pv, level)
    tail <- if (keep) NA_character_ else if (a_left <= a_right) "lower" else "upper"
    decision <- if (keep) "unit root not rejected"
      else if (tail == "lower") "unit root rejected in the lower tail (ERS test)"
      else "unit root rejected in the upper tail (signed lagged-series root)"
  }
  out <- list(decision = decision, unit.root = keep, tail = tail, p.value = pv, level = level, rule = rule, ers = e,
              lagged.statistic = sr$statistic, signed.root = sr$root, adf.t = sr$adf.t,
              p.left = p_left, p.right = p_right, right.share = right_share, k = k, p = p,
              det = det, det.lagged = det_lagged, cutoff = cutoff, pvalue.method = pm, data.name = dname)
  class(out) <- "lagrank_ers_lagged"
  out
}

print.lagrank_ers_lagged <- function(x, ...) {
  f <- function(v, d = 4) formatC(v, digits = d, format = "f")
  tab <- !startsWith(x$pvalue.method, "simulated,")
  cat("ERS-lagged-series unit-root test (", x$rule, " rule), level ", format(x$level), "\n", sep = "")
  cat("data: ", x$data.name, "\n", sep = "")
  cat("lower tail: ERS ", x$ers$type, ", deterministic terms ", x$det, ", lags ", x$ers$lags,
      ": statistic = ", f(unname(x$ers$statistic)), ", p-value ", .p_text(x$p.left, tab), "\n", sep = "")
  cat("upper tail: lagged-series statistic (k = ", x$k, ", p = ", x$p, ", ", x$det.lagged, ") = ",
      f(x$lagged.statistic), "\n", sep = "")
  if (x$rule == "thesis") {
    cat("  fixed, unsigned cutoff ", format(x$cutoff), " (Herranz 2016, Algorithm 1); no stated size\n", sep = "")
  } else {
    cat("  signed root = ", f(x$signed.root), " (sign from the Dickey-Fuller regression with ", x$k + x$p,
        " lagged differences), upper-tail p-value ", .p_text(x$p.right, tab), "\n", sep = "")
    cat("level split: ", format(1 - x$right.share), " lower tail, ", format(x$right.share),
        " upper tail; combined p-value ", .p_text(x$p.value, FALSE), " (", x$pvalue.method, ")\n", sep = "")
  }
  cat("decision: ", x$decision, "\n", sep = "")
  invisible(x)
}
