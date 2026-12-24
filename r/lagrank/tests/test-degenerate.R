# Singular systems, trends without noise, ties, extreme units; the same cases as python/tests/test_degenerate.py.
library(lagrank)
near <- function(a, b, tol = 1e-9) isTRUE(all.equal(as.numeric(a), as.numeric(b), tolerance = tol))
singular <- function(e) tryCatch({ force(e); FALSE }, lagrank_singular_error = function(err) TRUE)
fails <- function(e) tryCatch({ force(e); FALSE }, error = function(err) TRUE)
data <- function(f) as.matrix(read.csv(system.file("extdata", f, package = "lagrank")))
B <- data("break_series.csv")
walk <- function(j, n = 120) unname(B[seq_len(n), j]) * 1

# 01: the response lies in the span of the lagged levels after the projection
u <- diff(walk(1))
u[60] <- 0
u[-60] <- u[-60] - mean(u[-60])
Y <- rbind(0, apply(cbind(u, c(0, cumsum(u)[-119])), 2, cumsum))
noise <- cbind(walk(3), walk(1))
for (eps in c(0, 1e-12, 1e-9))
  stopifnot(singular(break_test(Y + eps * noise, model = "level", date = 61, lags = 0, nsim = 99, seed = 1)))
for (lags in list(0, 2, "aic")) {
  stopifnot(fails(break_test(cbind(walk(1), walk(1)), lags = lags, nsim = 19, seed = 1)),
            fails(break_test(cbind(walk(1), walk(3), walk(1) - walk(3)), lags = lags, nsim = 19, seed = 1)))
}
# 02: a ramp without noise, and a constant stretch
for (nb in list(c(50, 16), c(120, 40), c(120, 41), c(200, 70))) {
  x <- pmax(0, seq_len(nb[1]) - 1 - nb[2])
  stopifnot(singular(za_test(x)), singular(bai_perron(x)))
}
br <- bai_perron(c(rep(0, 60), walk(1, 60)))
stopifnot(is.integer(br), all(br > 1 & br < 120))
# 03: copies of the data are ties, in both tails
one <- matrix(1, 99, 119)
for (j in c(1, 3)) for (a in list(list(lags = 0), list(lags = 1), list(lags = 3), list(lags = "aic"), list(lags = "bic", model = "level"),
                                  list(lags = 1, date = "min"))) {
  r <- do.call(break_test, c(list(walk(j), signs = one), a))
  stopifnot(r$p.value == 1, r$p.value.upper == 1, !r$reject)
}
stopifnot(break_test(cbind(walk(1), walk(3)), lags = 1, signs = one)$p.value == 1,
          joint_unit_root_test(cbind(walk(1), walk(3)), signs = one)$p.value == 1)
# 04: undefined reference paths stop the test
set.seed(71)
d <- sample(c(-1, 1), 99, replace = TRUE)
stopifnot(singular(joint_unit_root_test(c(0, cumsum(d)), vector = "none", weights = c(0, 1, 0), signs = matrix(d, 99, 99, byrow = TRUE))))
# 06: a projection that leaves nothing
stopifnot(singular(johansen_eigen(0:99, 0, "const")), singular(johansen_eigen(cbind(0:99, walk(1, 100)), 0, "const")))
# 08: the window leaves degrees of freedom to the signing regression
x <- unname(B[1:130, 1])
stopifnot(fails(rolling_lagged_test(x, window = 80, k = 42, p = 1)))
r <- rolling_lagged_test(x, window = 94, k = 42, p = 1, step = 5)
stopifnot(near(r$windows$sign.t[1], signed_root(x[1:94], 42, 1)$adf.t))
# 10: an inconclusive joint test warns
seen <- FALSE
r <- withCallingHandlers(joint_unit_root_test(cbind(cumsum(1.05^(0:149)) + walk(1, 150), walk(3, 150)), null_lags = 1, nsim = 99, seed = 1),
                         lagrank_calibration_warning = function(w) {
                           if (grepl("inconclusive", conditionMessage(w))) seen <<- TRUE
                           invokeRestart("muffleWarning")
                         })
stopifnot(seen, is.na(r$p.value), is.na(r$reject))
# 12: units
x <- walk(1, 110)
f <- function(v) c(lagged_series_test(v)$statistic, break_test(v, lags = 1, nsim = 49, seed = 1)$p.value, za_test(v)$statistic,
                   ers_test(v)$statistic, threshold_test(v, nsim = 99, seed = 1)$statistic, threshold_test(v, nsim = 99, seed = 1)$p.value,
                   joint_unit_root_test(cbind(v, rev(v)), nsim = 99, seed = 1)$p.value)
for (cc in c(1e-200, 1e-6, 1e8, 1e200)) {
  stopifnot(near(f(x * cc), f(x), 1e-7), identical(bai_perron(x * cc), bai_perron(x)))
  stopifnot(grepl("do not vary", threshold_test((0:79) * cc, nsim = 99, seed = 1)$note))
}
# 13: tabulated critical values give their level
for (det in c("none", "const", "trend"))
  stopifnot(identical(vapply(critical_values(1, det), pvalue_from_table, numeric(1), m = 1, det = det), c("10%" = 0.1, "5%" = 0.05, "1%" = 0.01)))
for (bad in list(-1, NaN, -Inf)) stopifnot(fails(pvalue_from_table(bad)))
stopifnot(pvalue_from_table(Inf) == 0.001)
# sign matrices and quantiles
x <- walk(1)
for (g in list(break_test, threshold_test, joint_unit_root_test))
  for (bad in list(matrix(1, 0, 119), matrix(1, 9, 118), matrix(NA_real_, 9, 119))) stopifnot(fails(g(x, signs = bad)))
for (q in list(NaN, numeric(0), c(0.3, Inf))) stopifnot(fails(threshold_test(x, quantiles = q)))
# all 256 sign vectors of a path with eight moves: attained level never above the nominal one
s <- matrix(0, 256, 49)
s[, c(4, 9, 15, 20, 28, 34, 39, 46)] <- as.matrix(expand.grid(rep(list(c(-1, 1)), 8)))
b <- t(apply(s, 1, function(v) lagrank:::.band_score(c(0, cumsum(v)), seq(10, 45, 5) / 100)))
p <- vapply(b[, 1], function(v) mean(b[, 1] >= v - 1e-10), numeric(1))
stopifnot(length(unique(b[, 5])) == 2, vapply(c(0.01, 0.05, 0.1, 0.25), function(a) mean(p <= a) <= a, logical(1)))
cat("test-degenerate.R: all checks passed\n")
