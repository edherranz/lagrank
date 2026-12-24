# Tests for the ERS tests and the ERS-lagged-series combination.
# Reference values are shared with the Python package.
if (!exists("ers_lagged_test")) library(lagrank)
dd <- if (exists(".lagrank_test_data")) .lagrank_test_data else system.file("extdata", package = "lagrank")
S <- as.matrix(read.csv(file.path(dd, "series.csv")))
trend <- seq_len(nrow(S))
series <- function(nm) switch(nm, trended = S[, "ar"] + 0.2 * trend, rwdrift = S[, "rw"] + 0.3 * trend, S[, nm])
close_to <- function(a, b, rel = 1e-8) abs(a - b) <= rel * max(1, abs(b))

# fixed series, fixed answers
ex <- read.csv(file.path(dd, "expected_hybrid.csv"), stringsAsFactors = FALSE, colClasses = "character",
               na.strings = character(0))
num <- function(v) as.numeric(v)
for (i in seq_len(nrow(ex))) {
  r <- ex[i, ]
  x <- series(r$series)
  if (r$what == "ers") {
    lags <- if (r$c == "bic") "bic" else num(r$c)
    e <- ers_test(x, r$a, r$b, lags, num(r$d))
    stopifnot(close_to(e$statistic, num(r$v1)), e$lags == num(r$v2), close_to(e$p.value, num(r$v3), 1e-6))
  } else if (r$what == "root") {
    s <- signed_root(x, num(r$a), num(r$b), r$c)
    stopifnot(close_to(s$statistic, num(r$v1)), close_to(s$adf.t, num(r$v2)), close_to(s$root, num(r$v3)),
              s$nobs == num(r$v4))
  } else {
    cc <- ers_lagged_test(x, det = r$b, det_lagged = r$c, ers = r$d, rule = r$a)
    if (r$v1 == "NA") stopifnot(is.na(cc$p.value)) else stopifnot(close_to(cc$p.value, num(r$v1), 1e-6))
    stopifnot(close_to(cc$p.left, num(r$v2), 1e-6), close_to(cc$p.right, num(r$v3), 1e-6),
              as.integer(cc$unit.root) == num(r$v4))
  }
}
stopifnot(nrow(ex) == 105)

# the statistics are those of the program that made the tables (tools/ers_tables.c)
pp <- read.csv(file.path(dd, "ers_paths.csv"), stringsAsFactors = FALSE)
for (pth in unique(pp$path)) {
  x <- pp$value[pp$path == pth & pp$kind == "x"]
  ref <- function(k) pp$value[pp$path == pth & pp$kind == k]
  for (det in c("none", "const", "trend")) stopifnot(close_to(adf_tau(x, 0, det)$t, ref(paste0("tau_", det)), 1e-10))
  for (det in c("const", "trend")) stopifnot(
    close_to(ers_test(x, "dfgls", det, lags = 0)$statistic, ref(paste0("dfgls_", det)), 1e-10),
    close_to(ers_test(x, "ptest", det, lags = 0)$statistic, ref(paste0("ptest_", det)), 1e-10))
}

# DF-GLS equals urca::ur.ers(type = "DF-GLS") on the same series
ur <- read.csv(file.path(dd, "urca_ers.csv"), stringsAsFactors = FALSE)
ur <- ur[ur$type == "DF-GLS", ]
for (i in seq_len(nrow(ur))) {
  det <- if (ur$model[i] == "constant") "const" else "trend"
  stopifnot(close_to(ers_test(series(ur$series[i]), "dfgls", det, lags = ur$lagmax[i])$statistic, ur$stat[i], 1e-9))
}
stopifnot(nrow(ur) == 48)

# invariance to the deterministic terms
x <- S[, "rwar"]
for (ty in c("ptest", "dfgls")) for (lags in list("bic", 2)) stopifnot(
  close_to(ers_test(5 - 0.7 * trend + x, ty, "trend", lags)$statistic, ers_test(x, ty, "trend", lags)$statistic, 1e-7),
  close_to(ers_test(x + 123, ty, "const", lags)$statistic, ers_test(x, ty, "const", lags)$statistic, 1e-7))

# with p = k - 1 the signed root is a function of the augmented Dickey-Fuller t-ratio
for (k in 2:4) for (nm in c("rw", "ar", "ex", "rwar")) {
  s <- signed_root(S[, nm], k, k - 1)
  stopifnot(s$adf.lags == 2 * k - 1,
            close_to(s$root, sign(s$adf.t) * sqrt(s$nobs * log1p(s$adf.t^2 / s$df)), 1e-8))
}
stopifnot(signed_root(S[, "ex"])$root > 0, signed_root(S[, "ar"])$root < 0)
for (kp in list(list(3, 1), list(3, "max"), list(5, 2), list(1, 0)))
  stopifnot(signed_root(S[, "rw"], kp[[1]], kp[[2]])$nobs == lagged_series_test(S[, "rw"], kp[[1]], kp[[2]])$nobs)
stopifnot(ers_lagged_test(S[, "rw"], k = 4, p = "max")$p == 3)

# critical values against Elliott, Rothenberg and Stock (1996), Table 1
cv <- ers_critical_values("dfgls", "trend", 100)
stopifnot(abs(cv[["5%"]] + 3.03) < 0.03, abs(cv[["1%"]] + 3.58) < 0.06)
cv <- ers_critical_values("ptest", "const", 1e6)
stopifnot(abs(cv[["5%"]] - 3.26) < 0.08)

# decisions
for (rule in c("calibrated", "thesis")) {
  stopifnot(ers_lagged_test(S[, "rw"], rule = rule)$unit.root)
  r <- ers_lagged_test(S[, "ar"], rule = rule)
  stopifnot(!r$unit.root, r$tail == "lower", grepl("lower tail", r$decision))
  r <- ers_lagged_test(S[, "ex"], rule = rule)
  stopifnot(!r$unit.root, r$tail == "upper")
  invisible(capture.output(print(r)))
}
cc <- ers_lagged_test(S[, "ex"])
stopifnot(close_to(cc$p.value, min(1, cc$p.left / 0.8, cc$p.right / 0.2), 1e-12))
tt <- ers_lagged_test(S[, "ex"], rule = "thesis", cutoff = 1e9)
stopifnot(tt$unit.root, is.na(tt$p.value))
invisible(capture.output(print(ers_test(S[, "ar"]))))

# simulated p-values are reproducible and leave the random number stream alone
set.seed(1); u1 <- runif(1); set.seed(1)
a <- ers_lagged_test(S[1:120, "rw"], pvalue = "simulate", nsim = 100, seed = 4)
u2 <- runif(1)
b <- ers_lagged_test(S[1:120, "rw"], pvalue = "simulate", nsim = 100, seed = 4)
stopifnot(identical(a$p.value, b$p.value), a$p.value > 0, a$p.value <= 1, identical(u1, u2))

# bad arguments
bad <- function(expr) inherits(try(expr, silent = TRUE), "try-error")
stopifnot(bad(ers_lagged_test(S[, 1], det = "none")), bad(ers_lagged_test(S[, 1], level = 0)),
          bad(ers_lagged_test(S[, 1], lags = "aic")), bad(ers_test(S[1:15, 1], lags = 4)),
          bad(gls_detrend(S[, 1], "none")), bad(ers_lagged_test(S[, 1], det_lagged = "quadratic")))
cat("test-hybrid.R: all checks passed\n")
