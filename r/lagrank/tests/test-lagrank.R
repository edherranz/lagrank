# Tests for lagrank. The reference files are shared with the Python package.
if (!exists("lagged_series_test")) library(lagrank)
dd <- if (exists(".lagrank_test_data")) .lagrank_test_data else system.file("extdata", package = "lagrank")
S <- as.matrix(read.csv(file.path(dd, "series.csv")))
close_to <- function(a, b, rel = 1e-8) abs(a - b) <= rel * max(1, abs(b))

# 1. reference values (same numbers as the Python implementation)
ex <- read.csv(file.path(dd, "expected.csv"), stringsAsFactors = FALSE)
for (i in seq_len(nrow(ex))) {
  r <- lagged_series_test(S[, ex$series[i]], k = ex$k[i], p = ex$p[i], det = ex$det[i])
  stopifnot(close_to(r$statistic, ex$statistic[i]), close_to(r$eigenvalues[1], ex$lambda1[i]),
            close_to(r$tau, ex$tau[i]), abs(r$p.value - ex$pvalue[i]) < 1e-5)
}
es <- read.csv(file.path(dd, "expected_stacked.csv"))
for (i in seq_len(nrow(es))) {
  res <- stacked_rank_test(S[, c("rw", "rw2")], k = es$k[i], p = es$p[i])
  stopifnot(close_to(res$table$statistic[es$r[i] + 1], es$statistic[i]))
}

# 2. exact identity with the augmented Dickey-Fuller statistic (p = k - 1), for any data
for (k in c(1, 2, 3, 5)) for (det in c("none", "const", "trend")) for (j in 1:4) {
  r <- lagged_series_test(S[, j], k = k, p = "max", det = det)
  a <- adf_tau(S[, j], 2 * k - 1, det, nobs = r$nobs)
  stopifnot(abs(r$eigenvalues[1] - 1) < 1e-9, close_to(r$statistic, r$nobs * log1p(a$t^2 / a$df), 1e-7),
            close_to(r$adf.identity$statistic.from.adf, r$statistic, 1e-7))
}

# 3. exact vector identity: stacked system with p = k - 1 equals Johansen with 2k - 1 lags
for (k in 2:3) {
  Y <- S[, c("rw", "ar", "rw2")]
  res <- stacked_rank_test(Y, k = k, p = "max")
  direct <- johansen_eigen(Y, 2 * k - 1, "const", nobs = res$nobs)
  stopifnot(max(abs(res$eigenvalues[1:3] - 1)) < 1e-9,
            max(abs(res$eigenvalues[4:6] - direct$eigenvalues)) < 1e-8)
}

# 4. first eigenvalue tends to 1 / (k - p) under a random walk
set.seed(11)
x <- cumsum(rnorm(20000))
stopifnot(abs(lagged_series_test(x, 3, 0)$eigenvalues[1] - 1 / 3) < 0.03,
          abs(lagged_series_test(x, 3, 1)$eigenvalues[1] - 1 / 2) < 0.03)

# 5. two-sided: stationary and explosive series are rejected, and the side is reported
r_ar <- lagged_series_test(S[, "ar"]); r_ex <- lagged_series_test(S[, "ex"])
stopifnot(r_ar$p.value < 0.05, grepl("^lower tail", r_ar$direction),
          r_ex$p.value < 0.05, grepl("^upper tail", r_ex$direction), r_ex$tau > 0, r_ar$tau < 0)

# 6. tables and p-values
cv <- critical_values()
stopifnot(abs(cv[["5%"]] - 8.18) < 0.15, abs(pvalue_from_table(cv[["5%"]]) - 0.05) < 1e-6,
          pvalue_from_table(0) == 0.999, pvalue_from_table(1e6) == 0.001,
          critical_values(2)[["5%"]] > cv[["5%"]])
sim <- simulate_null(200, nsim = 40, seed = 1)
stopifnot(length(sim$statistic) == 40, all(sim$first.eigenvalue <= 1))
rs <- lagged_series_test(S[, "rw"], pvalue = "simulate", nsim = 100, seed = 5)
stopifnot(rs$p.value > 0, rs$p.value <= 1)

# 7. size near 5% under the null
set.seed(12)
rej <- mean(replicate(300, lagged_series_test(cumsum(rnorm(400)))$p.value < 0.05))
stopifnot(rej > 0.015, rej < 0.10)

# 8. rank estimate for two series sharing one trend
set.seed(13)
w <- cumsum(rnorm(1500))
stopifnot(stacked_rank_test(cbind(w + rnorm(1500), 0.5 * w + rnorm(1500)))$rank.estimate == 1)

# 9. input validation and printing
err <- function(expr) inherits(try(expr, silent = TRUE), "try-error")
stopifnot(err(lagged_series_test(S[, 1], k = 3, p = 3)), err(lagged_series_test(S[, 1], k = 0)),
          err(lagged_series_test(S[1:12, 1])), err(lagged_series_test(c(S[1:50, 1], NA, S[51:100, 1]))))
out <- capture.output(print(lagged_series_test(S[, 1])), print(stacked_rank_test(S[, c(1, 4)])))
stopifnot(any(grepl("Lagged-series rank test", out)), any(grepl("Stacked rank test", out)))
cat("all lagrank tests passed\n")
