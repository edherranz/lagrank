# Tests for the extensions. Reference values are shared with the Python package.
if (!exists("partner_test")) library(lagrank)
dd <- if (exists(".lagrank_test_data")) .lagrank_test_data else system.file("extdata", package = "lagrank")
S <- as.matrix(read.csv(file.path(dd, "series.csv")))
close_to <- function(a, b, rel = 1e-8) abs(a - b) <= rel * max(1, abs(b))

ex <- read.csv(file.path(dd, "expected_extras.csv"), stringsAsFactors = FALSE)
rr <- rolling_lagged_test(S[, "ex"], window = 80, step = 20)
for (i in seq_len(nrow(ex))) {
  x <- S[, ex$series[i]]
  v <- switch(ex$what[i],
    ma = partner_test(x, ma_weights(ex$arg[i]), p = ex$p[i])$statistic,
    custom = partner_test(x, c(0.5, 0.2, 0.3), p = 1)$statistic,
    alternating = alternating_root_test(x)$statistic,
    roll_sup_upper = rr$sup[["upper"]],
    roll_sup_lower = rr$sup[["lower"]],
    roll_nwin = nrow(rr$windows))
  stopifnot(close_to(v, ex$value[i]))
}

# a single-lag partner is the lagged-series test
for (kp in list(c(3, 1), c(5, 2), c(1, 0))) for (j in 1:4) {
  a <- partner_test(S[, j], lag_weights(kp[1]), p = kp[2]); b <- lagged_series_test(S[, j], k = kp[1], p = kp[2])
  stopifnot(close_to(a$statistic, b$statistic, 1e-12), close_to(a$first.eig.target, 1 / (kp[1] - kp[2])))
}

# moving-average partner: squared Dickey-Fuller law under the null (simulation finding)
set.seed(21)
sim <- t(replicate(300, { r <- partner_test(cumsum(rnorm(400)), ma_weights(3), p = 1); c(r$statistic, abs(r$statistic - r$tau^2)) }))
stopifnot(mean(sim[, 1] > 8.16) > 0.015, mean(sim[, 1] > 8.16) < 0.10, median(sim[, 2]) < 0.45)

err <- function(expr) inherits(try(expr, silent = TRUE), "try-error")
stopifnot(err(partner_test(S[, 1], c(0.5, 0.4))), err(partner_test(S[, 1], ma_weights(3), p = 3)),
          err(first_eigenvalue_test(S[, 1], k = 2, p = 1)), err(rolling_lagged_test(S[1:50, 1], window = 80)))

# first-eigenvalue test: correlated increments detected, plain random walk kept
fe <- first_eigenvalue_test(S[, "rwar"], nsim = 300, seed = 1)
stopifnot(fe$p.value < 0.05, fe$statistic > fe$null.value,
          first_eigenvalue_test(S[, "rw"], nsim = 300, seed = 1)$p.value > 0.05)

# rolling windows
r2 <- rolling_lagged_test(S[, "ex"], window = 80, step = 20, nsim = 20, seed = 2)
stopifnot(nrow(r2$windows) == 9, r2$windows$end[9] == nrow(S), r2$windows$tail[9] == "upper",
          r2$sup[["upper"]] > 8.16, r2$p.sup[["upper"]] > 0, r2$p.sup[["upper"]] <= 1)
stopifnot(any(grepl("Rolling lagged-series test", capture.output(print(r2)))))

# root at -1: rejected by the plain test, kept after demodulation
stopifnot(lagged_series_test(S[, "alt"])$p.value < 0.01, alternating_root_test(S[, "alt"])$p.value > 0.05)
cat("all lagrank extras tests passed\n")
