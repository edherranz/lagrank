# Break and threshold tests: agreement with the Python package on shared data, invariance, errors.
library(lagrank)
dd <- system.file("extdata", package = "lagrank")
B <- as.matrix(read.csv(file.path(dd, "break_series.csv")))
SG <- unname(as.matrix(read.csv(file.path(dd, "break_signs.csv"), header = FALSE)))
ex <- read.csv(file.path(dd, "expected_breaks.csv"), stringsAsFactors = FALSE)
fails <- function(e) inherits(try(e, silent = TRUE), "try-error")
near <- function(a, b, tol = 1e-8) all(abs(a - b) <= tol * pmax(1, abs(b)))
kw <- list(default = list(), bic = list(lags = "bic"), lags3 = list(lags = 3), lags2 = list(lags = 2), level = list(model = "level"),
           known = list(date = 121, lags = 1), min = list(date = "min", lags = 1))
for (i in seq_len(nrow(ex))) {
  w <- strsplit(ex$case[i], "_")[[1]]
  j <- if (w[length(w)] == "all") 1:3 else as.integer(w[length(w)])
  x <- unname(B[, j])
  if (w[1] == "za") {
    r <- za_test(x, w[2], as.integer(w[3]))
    stopifnot(near(r$statistic, ex$stat[i]), r$breaks == ex$date[i])
  } else if (w[1] == "hbpza") {
    r <- hbpza_test(x)
    stopifnot(near(r$statistic, ex$stat[i]), length(r$breaks) == ex$extra[i], !length(r$breaks) || r$breaks[1] == ex$date[i])
  } else if (w[1] == "seg") {
    r <- segment_adf_test(x)
    k <- nrow(r)
    stopifnot(k == ex$extra[i], near(r$stat[k], ex$stat[i]), near(r$p.value[k], ex$pvalue[i]), r$start[k] == ex$date[i])
  } else if (w[1] == "band") {
    r <- threshold_test(x, signs = SG)
    stopifnot(near(r$statistic, ex$stat[i]), near(r$p.value, ex$pvalue[i]), near(r$band[2], ex$extra[i]))
  } else {
    a <- kw[[w[1]]]
    if (w[1] == "level" && length(j) == 1) a$lags <- 0
    r <- do.call(break_test, c(list(x, signs = SG), a))
    stopifnot(near(r$statistic, ex$stat[i]), near(r$p.value, ex$pvalue[i], 1e-12), r$break.date == ex$date[i], r$lags == ex$lags[i], near(r$lr, ex$extra[i]))
  }
}
# a break at the fitted date does not change the statistic, nor do units and a linear trend
x <- B[, 2]
t <- seq_along(x)
z <- 1e3 * (x + 50 * (t >= 121) - 3 * pmax(t - 120, 0) + 0.4 * t + 7)
stopifnot(near(break_test(x, date = 121, lags = 2, nsim = 19)$statistic, break_test(z, date = 121, lags = 2, nsim = 19)$statistic, 1e-7))
# published decisions
stopifnot(za_test(x)$reject, za_lagged_test(x)$reject, fails(za_test(x, level = 0.07)))
stopifnot(fails(break_test(x, lags = "hq")), fails(break_test(B, date = "min")), fails(break_test(x[1:25])), fails(break_test(rep(1, 100))),
          fails(break_test(x, date = 199)), fails(break_test(x, signs = SG[, -1])), fails(threshold_test(x, quantiles = 0.6)),
          fails(break_test(x, nsim = 9)), fails(break_test(c(x, NA))))
stopifnot(identical(tryCatch(break_test(x[1:80], nsim = 19), lagrank_calibration_warning = function(w) "w"), "w"))
out <- capture.output(print(break_test(B, nsim = 19, seed = 1)), print(za_test(x)), print(hbpza_test(x)), print(threshold_test(x, nsim = 19, seed = 1)))
stopifnot(any(grepl("3 random walks", out)), any(grepl("Zivot-Andrews", out)), any(grepl("Threshold test", out)))
# ties, exact fits, large levels, near-perfect correlation
set.seed(1)
rej <- 0
for (i in 1:300) {
  d <- sample(c(-1, 0, 1), 49, replace = TRUE, prob = c(0.1, 0.8, 0.1))
  if (all(d == 0)) next
  r <- threshold_test(c(0, cumsum(d)), nsim = 99, seed = i)
  stopifnot(r$p.value >= 0.01, r$p.value <= 1)
  rej <- rej + r$reject
}
stopifnot(rej / 300 < 0.05 + 3.3 * sqrt(0.05 * 0.95 / 300))
r <- threshold_test(rep(0:1, 50), nsim = 99, seed = 1)
stopifnot(r$p.value == 1, is.na(r$statistic), grepl("uninformative", r$note), any(grepl("uninformative", capture.output(print(r)))))
ramp <- pmax(0:99 - 49, 0)
stopifnot(fails(break_test(ramp, lags = 0, nsim = 99)), fails(break_test(ramp)), fails(za_test(rep(1, 100))), fails(za_test(ramp)),
          fails(bai_perron(rep(1, 200))), fails(hbpza_test(rep(ramp, each = 2))), fails(break_test(cbind(B[, 1], 2 * B[, 1]), nsim = 99)),
          fails(threshold_test(rep(1, 60))), fails(break_test(B[, 1] + 1e16)))
b10 <- break_test(round(B[, 1], 2) + 1e10, lags = 0, signs = SG)
stopifnot(abs(b10$statistic - break_test(B[, 1], lags = 0, signs = SG)$statistic) < 0.05)
for (noise in c(1e-4, 1e-6, 1e-8)) {
  s <- lagged_series_test(sin(0:199) + noise * rnorm(200), k = 3, p = 2)
  stopifnot(is.finite(s$statistic), abs(s$statistic - s$adf.identity$statistic.from.adf) <= 1e-6 * s$statistic)
}
# an unstable fitted null model gives no decision
r <- withCallingHandlers(break_test(cumsum(1.05^(0:199)) + B[, 1], lags = 1, nsim = 19, seed = 1), warning = function(w) {
  stopifnot(grepl("inconclusive", conditionMessage(w)))
  invokeRestart("muffleWarning")
})
stopifnot(is.na(r$p.value), is.na(r$p.value.upper), is.na(r$reject), is.finite(r$statistic), any(grepl("inconclusive", capture.output(print(r)))))
# the threshold test does not depend on units or shifts, with tied levels either
set.seed(4)
tied <- cumsum(sample(c(-1, 0, 1), 150, replace = TRUE, prob = c(0.1, 0.8, 0.1)))
for (x in list(unname(B[, 1]), tied)) {
  a <- threshold_test(x, nsim = 199, seed = 1)
  for (cm in list(c(0.1, 0), c(1e-6, 0), c(1e8, 0), c(0.1, 1e4), c(1, 1e6), c(-3, 0))) {
    b <- threshold_test(cm[1] * x + cm[2], nsim = 199, seed = 1)
    stopifnot(b$p.value == a$p.value, near(b$statistic, a$statistic, 1e-6))
  }
}
# p-values are ranks j / (paths + 1) with j >= 1
for (d in list(rnorm(149), sample(c(-1, 1), 149, replace = TRUE), rt(149, 1))) {
  x <- c(0, cumsum(d))
  r <- break_test(x, lags = 1, nsim = 39, seed = 2)
  p <- 40 * c(r$p.value, r$p.value.upper, threshold_test(x, nsim = 39, seed = 2)$p.value)
  stopifnot(all(p >= 1 - 1e-9), all(abs(p - round(p)) < 1e-9), r$p.value + r$p.value.upper >= 1)
}
# `lr` is the lag-pair statistic (p = k - 1) of the cumulated residuals on matched rows and terms
row <- 120
for (model in c("level", "both")) for (k in 1:3) {
  q <- 2 * k - 1
  r <- break_test(B[, 1], model = model, lags = q, date = row + 1, signs = SG)
  d <- diff(unname(B[, 1]))
  m <- length(d)
  at <- seq_len(m)
  U <- cbind(1, at == row, if (model == "both") at > row)
  u <- qr.resid(qr(U), d)
  S <- c(0, cumsum(u))
  i <- (q + 1):m
  sh <- U[i, ]
  if (k > 1) for (j in 1:(k - 1)) sh <- cbind(sh, u[i - j], u[i - k - j])
  Q <- qr(sh)
  R0 <- qr.Q(qr(qr.resid(Q, cbind(u[i], u[i - k]))))
  R1 <- qr.Q(qr(qr.resid(Q, cbind(S[i], S[i - k]))))
  lam <- svd(crossprod(R0, R1))$d[2]^2
  stopifnot(near(-(length(i) - 1) * log1p(-lam), r$lr))
}
cat("test-breaks.R: all checks passed\n")
