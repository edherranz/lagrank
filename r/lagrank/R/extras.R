# Extensions of the lag-pair test: other partners than a lag, the first-eigenvalue test,
# rolling windows, and a unit root at -1. Apart from partner_test() with a single lag, the
# properties of these procedures rest on simulation; see the package guide.

ma_weights <- function(m) {
  m <- .as_int(m, "m", 1)
  rep(1 / m, m)
}

lag_weights <- function(k) {
  k <- .as_int(k, "k", 1)
  c(rep(0, k - 1), 1)
}

.pair_eig <- function(x, w, p, det) {
  m <- length(w)
  L <- length(x)
  M <- numeric(L - m)
  for (j in seq_len(m)) if (w[j] != 0) M <- M + w[j] * x[(m - j + 1):(L - j)]
  johansen_eigen(cbind(x[(m + 1):L], M), p, det)
}

partner_test <- function(x, weights, p = 0, det = c("const", "none", "trend"),
                         pvalue = c("asymptotic", "simulate"), nsim = 2000, seed = NULL) {
  dname <- paste(deparse(substitute(x)), collapse = "")
  det <- match.arg(det)
  pvalue <- match.arg(pvalue)
  x <- .as_series(x)
  w <- as.numeric(weights)
  if (length(w) < 1 || any(!is.finite(w)) || abs(sum(w) - 1) > 1e-10) stop("weights must be finite and sum to one", call. = FALSE)
  kmax <- max(which(w != 0))
  w <- w[seq_len(kmax)]
  p <- .as_int(p, "p")
  if (p < 0 || p > kmax - 1) stop("p must satisfy 0 <= p <= (largest lag with non-zero weight) - 1", call. = FALSE)
  if (length(x) < kmax + p + 1 + 10 + 4 * (p + 1)) stop("series too short for these weights and p", call. = FALSE)
  len <- length(x)
  x <- .standardize(x, det)
  je <- .pair_eig(x, w, p, det)
  n <- je$nobs
  stat <- .neg_n_log(n, je$complement[2])
  df <- adf_tau(x, 0, det, nobs = n)
  sg <- .sign_t(x, kmax, p, det, n)
  if (pvalue == "asymptotic") {
    pv <- pvalue_from_table(stat, 1, det)
    pm <- "asymptotic, squared Dickey-Fuller law"
    if (len < .short_series) .warn_short(len)
  } else {
    nsim <- .as_int(nsim, "nsim", 1)
    sims <- .with_seed(seed, vapply(seq_len(nsim), function(i) {
      s <- .pair_eig(cumsum(rnorm(len)), w, p, det)
      .neg_n_log(s$nobs, s$complement[2])
    }, numeric(1)))
    pv <- (1 + sum(sims >= stat)) / (nsim + 1)
    pm <- paste0("simulated, ", nsim, " Gaussian random walks")
  }
  single <- sum(w != 0) == 1
  out <- list(
    statistic = c(LR = stat), parameter = c(max.lag = kmax, p = p), p.value = pv,
    alternative = "the autoregressive root differs from one (either tail)",
    method = "Partner rank test for a unit root (series paired with a weighted average of its past)",
    data.name = dname, weights = w, eigenvalues = je$eigenvalues,
    first.eig.target = if (single) 1 / (kmax - p) else NA_real_, nobs = n, det = det,
    tau = df$t, slope = df$slope, direction = .direction(sg),
    sign.t = if (is.null(sg)) NA_real_ else sg$t, sign.lags = kmax + p,
    critical.values = critical_values(1, det), pvalue.method = pm, adf.identity = NULL)
  class(out) <- c("lagrank_test", "htest")
  out
}

first_eigenvalue_test <- function(x, k = 3, p = 1, det = c("const", "none", "trend"), nsim = 2000, seed = NULL) {
  dname <- paste(deparse(substitute(x)), collapse = "")
  det <- match.arg(det)
  x <- .as_series(x)
  kp <- .check_kp(k, p)
  nsim <- .as_int(nsim, "nsim", 1)
  if (kp$p >= kp$k - 1) stop("first_eigenvalue_test needs p < k - 1 (the first eigenvalue is identically 1 otherwise)", call. = FALSE)
  if (length(x) < kp$k + kp$p + 1 + 10 + 4 * (kp$p + 1)) stop("series too short for this k and p", call. = FALSE)
  je <- .lag_eig(.standardize(x, det), kp$k, kp$p, det)
  sims <- simulate_null(length(x), kp$k, kp$p, det, nsim, seed)$first.eigenvalue
  target <- 1 / (kp$k - kp$p)
  pv <- (1 + sum(abs(sims - target) >= abs(je$eigenvalues[1] - target))) / (nsim + 1)
  out <- list(statistic = c(lambda1 = je$eigenvalues[1]), parameter = c(k = kp$k, p = kp$p), p.value = pv,
              null.value = c("first eigenvalue" = target), alternative = "two.sided",
              method = "First-eigenvalue test for independent Gaussian increments (simulated null)",
              data.name = dname, nobs = je$nobs, nsim = nsim)
  class(out) <- "htest"
  out
}

.rolling_core <- function(x, window, step, k, p, det) {
  ends <- seq(window, length(x), by = step)
  stat <- tau <- slope <- sgn <- numeric(length(ends))
  for (i in seq_along(ends)) {
    seg <- .standardize(x[(ends[i] - window + 1):ends[i]], det)
    je <- .lag_eig(seg, k, p, det)
    stat[i] <- .neg_n_log(je$nobs, je$complement[2])
    df <- adf_tau(seg, 0, det, nobs = je$nobs)
    tau[i] <- df$t
    slope[i] <- df$slope
    sg <- .sign_t(seg, k, p, det, je$nobs)
    if (is.null(sg)) .stop_singular("the regression that signs the statistic cannot be estimated on the window ending at ", ends[i])
    sgn[i] <- sg$t
  }
  list(end = ends, statistic = stat, tau = tau, slope = slope, sign.t = sgn)
}

.sups <- function(stat, sgn) {
  c(upper = if (any(sgn > 0)) max(stat[sgn > 0]) else 0,
    lower = if (any(sgn <= 0)) max(stat[sgn <= 0]) else 0)
}

rolling_lagged_test <- function(x, window = 100, step = 1, k = 3, p = 1, det = c("const", "none", "trend"),
                                nsim = 0, seed = NULL) {
  det <- match.arg(det)
  x <- .as_series(x)
  kp <- .check_kp(k, p)
  k <- kp$k
  p <- kp$p
  # the second bound leaves five residual degrees of freedom to the signing regression (k + p lagged differences)
  window <- .as_int(window, "window", max(k + p + 1 + 10 + 4 * (p + 1), 2 * (k + p) + 7 + c(none = 0, const = 1, trend = 2)[[det]]))
  step <- .as_int(step, "step", 1)
  nsim <- .as_int(nsim, "nsim", 0)
  if (window > length(x)) stop("window is longer than the series", call. = FALSE)
  rc <- .rolling_core(x, window, step, k, p, det)
  sup <- .sups(rc$statistic, rc$sign.t)
  psup <- c(upper = NA_real_, lower = NA_real_)
  if (nsim > 0) {
    sims <- .with_seed(seed, t(vapply(seq_len(nsim), function(i) {
      s <- .rolling_core(cumsum(rnorm(length(x))), window, step, k, p, det)
      .sups(s$statistic, s$sign.t)
    }, numeric(2))))
    psup <- c(upper = (1 + sum(sims[, 1] >= sup[1])) / (nsim + 1),
              lower = (1 + sum(sims[, 2] >= sup[2])) / (nsim + 1))
  }
  out <- list(windows = data.frame(end = rc$end, statistic = rc$statistic, tau = rc$tau, slope = rc$slope,
                                   sign.t = rc$sign.t, tail = ifelse(rc$sign.t > 0, "upper", "lower")),
              window = window, step = step, k = k, p = p, critical.values = critical_values(1, det),
              sup = sup, p.sup = psup, nsim = nsim)
  class(out) <- "lagrank_rolling"
  out
}

print.lagrank_rolling <- function(x, ...) {
  fw <- function(v) if (is.na(v)) "not computed (set nsim > 0)" else format(v, digits = 4)
  cat("Rolling lagged-series test\n")
  cat("windows: ", nrow(x$windows), " of length ", x$window, ", step ", x$step, "; k = ", x$k, ", p = ", x$p, "\n", sep = "")
  cat("largest statistic among windows in the upper tail (positive slope): ", formatC(x$sup[["upper"]], digits = 3, format = "f"),
      "; family-wise p-value: ", fw(x$p.sup[["upper"]]), "\n", sep = "")
  cat("largest statistic among windows in the lower tail (negative slope): ", formatC(x$sup[["lower"]], digits = 3, format = "f"),
      "; family-wise p-value: ", fw(x$p.sup[["lower"]]), "\n", sep = "")
  cat("each family-wise p-value covers one tail only; to watch both, use half the level for each\n")
  cat("per-window 5% critical value (not adjusted for repeated testing): ",
      formatC(x$critical.values[["5%"]], digits = 2, format = "f"), "\n", sep = "")
  invisible(x)
}

# x -> (-1)^t (x_t - fitted level or trend). The fit includes (-1)^t (and (-1)^t t), so that neither the level nor the
# trend of x, nor the starting value of the series at root -1, changes the result.
.alternator <- function(n, det) {
  s <- (-1)^(seq_len(n) - 1)
  if (det == "none") return(function(x) x * s)
  z <- if (det == "const") matrix(1, n, 1) else cbind(1, (seq_len(n) - (n + 1) / 2) / n)
  Z <- cbind(z, z * s)
  H <- solve(crossprod(Z), t(Z))
  size <- function(v) if ((m <- max(abs(v))) > 0) m * sqrt(mean((v / m)^2)) else 0
  function(x) {
    top <- max(abs(x))
    x <- x - x[1]
    b <- H %*% x
    b <- b + H %*% (x - Z %*% b)
    if (size(x - Z %*% b) <= max(1e-12 * size(x), 64 * .Machine$double.eps * top))
      .stop_singular("the level, the trend and an alternating pattern explain the series completely: nothing is left to test")
    as.vector(x - z %*% b[seq_len(ncol(z)), , drop = FALSE]) * s
  }
}

alternating_root_test <- function(x, k = 3, p = 1, det = c("const", "none", "trend"), pvalue = c("asymptotic", "simulate"),
                                  nsim = 2000, seed = NULL) {
  dname <- paste(deparse(substitute(x)), collapse = "")
  det <- match.arg(det)
  pvalue <- match.arg(pvalue)
  x <- .as_series(x)
  kp <- .check_kp(k, p)
  if (length(x) < kp$k + kp$p + 1 + 10 + 4 * (kp$p + 1)) stop("series too short for this k and p", call. = FALSE)
  .rms(diff(x), "the series is constant")
  f <- .alternator(length(x), det)
  s <- (-1)^(seq_along(x) - 1)
  .lagged_test(f(x), kp$k, kp$p, det, pvalue, nsim, seed, dname, function(w) f(w * s))
}
