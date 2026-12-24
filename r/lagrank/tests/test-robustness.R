# Nearly exact fits, large drifts, collinear regressors; the same cases as python/tests/test_robustness.py.
library(lagrank)
near <- function(a, b, tol = 1e-9) isTRUE(all.equal(as.numeric(a), as.numeric(b), tolerance = tol))
singular <- function(e) tryCatch({ force(e); FALSE }, lagrank_singular_error = function(err) TRUE)
fails <- function(e) tryCatch({ force(e); FALSE }, error = function(err) TRUE)
B <- as.matrix(read.csv(system.file("extdata", "break_series.csv", package = "lagrank")))
walk <- function(j) unname(B[1:120, j]) * 1
t <- 0:119

# 01: nearly exact broken trend
for (date in c("null", "min")) for (eps in c(0, 1e-10, 1e-7))
  stopifnot(singular(break_test(pmax(0, t - 60) + eps * walk(1), lags = 0, date = date, nsim = 49, seed = 1)))
# 02: a drift does not matter
for (cc in c(1e3, 1e6, 1e8)) for (kw in list(list(lags = 1), list(lags = 0, model = "level"), list(lags = "aic"))) {
  a <- do.call(break_test, c(list(walk(1), nsim = 49, seed = 1), kw))
  b <- do.call(break_test, c(list(walk(1) + cc * t, nsim = 49, seed = 1), kw))
  stopifnot(near(b$statistic, a$statistic, 1e-5), b$p.value == a$p.value, b$break.date == a$break.date)
}
Y <- cbind(walk(1), walk(3))
stopifnot(near(break_test(Y + 1e8 * t, lags = 1, nsim = 49, seed = 1)$statistic, break_test(Y, lags = 1, nsim = 49, seed = 1)$statistic, 1e-5))
# 03: exact fit of the signing regression on one path
x <- cos(0.3 * t) + cos(0.7 * t)
set.seed(5)
S <- matrix(sample(c(-1, 1), 19 * 119, replace = TRUE), 19)
stopifnot(singular(joint_unit_root_test(cbind(c(0, cumsum(S[1, ] * diff(x))), walk(1)), k = 3, p = 0, signs = S, level = 0.1)))
# 04: lagged differences collinear with the trend
q <- (0:99)^2
xa <- q
xa[100] <- xa[100] + 500
for (m in c("level", "trend", "both")) stopifnot(singular(za_test(xa, model = m, lags = 1)))
# 05: no residual, and a straight line
stopifnot(singular(ers_test(q, type = "ptest", det = "trend", lags = 0)), singular(ers_test(q, type = "ptest", det = "trend", lags = "bic")),
          singular(ers_test(q, type = "dfgls", det = "trend", lags = "bic")))
for (lags in list(0, 2, "bic")) stopifnot(singular(ers_test(t, type = "dfgls", det = "trend", lags = lags)))
# 06: reported statistics do not depend on the paths
d <- diff(Y)
d[21, ] <- 1e-8
Z <- rbind(0, apply(d, 2, cumsum))
Fl <- matrix(1, 19, 119)
Fl[, 21] <- -1
a <- joint_unit_root_test(Z, nsim = 19, seed = 1, level = 0.1)
b <- joint_unit_root_test(Z, signs = Fl, level = 0.1)
stopifnot(identical(a$statistics, b$statistics), identical(a$roots, b$roots), b$statistics[["lower"]] == -min(b$roots))
# 08: arguments of bai_perron
for (kw in list(list(max_breaks = 1.5), list(max_breaks = -1), list(h = 0), list(h = 0.6), list(h = 1.5), list(h = NaN)))
  stopifnot(fails(do.call(bai_perron, c(list(walk(1)), kw))))
stopifnot(length(bai_perron(walk(1), max_breaks = 0)) == 0)
# 09: class of the error
stopifnot(singular(signed_root(x, k = 3, p = 0)))
# 10: ties after a change of sign
v <- c(10, 10 - 5e-9, 3, 10 - 1.4e-8)
same <- function(s) outer(s, s, "==")
stopifnot(identical(same(lagrank:::.snap(v)), same(lagrank:::.snap(-v))), lagrank:::.first_min(c(3, 1 + 1e-13, 2, 1)) == 2)
# the statistic when the drift is a million times the shocks: values from 60-digit arithmetic
# (qr() with its default tolerance left nearly collinear columns unreduced here)
exact <- list(c(0, 1000000.0, 0.0156569787981), c(1, 1000000.0, 0.0172289997545), c(0, 3000000.0, 0.0156569612016))
for (e in exact) stopifnot(near(lagged_series_test(sin(t^2) + e[2] * t, k = 3, p = e[1])$statistic, e[3], 1e-4))
# results that must not change with the level or the drift: integer walks, so that the changes are exact
set.seed(3)
W <- apply(matrix(round(64 * rnorm(240)), 120), 2, cumsum)
D <- 64 * (0:119)                                            # a drift of one shock per date
for (m in c("level", "trend", "both")) for (l in c(0, 2)) {
  a <- za_test(W[, 1], m, l)
  for (cc in c(1e4, 25e3, 3e4, 1e6, 1e8)) {
    b <- za_test(W[, 1] + cc * D, m, l)
    stopifnot(near(b$statistic, a$statistic, 1e-4), identical(b$breaks, a$breaks))
  }
}
for (cc in c(25e3, 1e6))
  stopifnot(near(za_lagged_test(W[, 1] + cc * D)$statistic, za_lagged_test(W[, 1])$statistic, 1e-6),
            near(hbpza_test(W[, 1] + cc * D)$statistic, hbpza_test(W[, 1])$statistic, 1e-6))
for (kw in list(list(null_lags = 1), list(rank = 1), list(rank = 1, null_lags = 2))) {
  a <- do.call(joint_unit_root_test, c(list(W, nsim = 39, seed = 1, level = 0.1), kw))
  b <- do.call(joint_unit_root_test, c(list(W + 1e14, nsim = 39, seed = 1, level = 0.1), kw))
  stopifnot(a$p.value == b$p.value, near(b$statistics, a$statistics))
}
x <- W[, 1] * (-1)^(0:119)
stopifnot(near(alternating_root_test(x + 1e8)$statistic, alternating_root_test(x)$statistic, 1e-6),
          near(alternating_root_test(x + 1e8 + 1e3 * D, det = "trend")$statistic, alternating_root_test(x, det = "trend")$statistic, 1e-6))
# a matrix without columns
for (f in list(johansen_eigen, break_test, joint_unit_root_test, stacked_rank_test))
  stopifnot(grepl("Y must be", tryCatch(f(matrix(0, 100, 0)), error = conditionMessage)))
# root at -1: straight lines, starting value, simulated series treated like the data
for (x in list(0.3 * t, 5.7 + 1.3 * t, 0.3 * t + 1e-13 * W[, 1], t * 1, 2 + 0.7 * t + 3 * (-1)^t))
  stopifnot(singular(alternating_root_test(x, det = "trend")))
for (det in c("const", "trend")) for (n in 59:60) {
  s <- (-1)^(seq_len(n) - 1)
  x <- W[seq_len(n), 1] * s
  a <- alternating_root_test(x, det = det, pvalue = "simulate", nsim = 99, seed = 7)
  b <- alternating_root_test(x + 1e6 * s, det = det, pvalue = "simulate", nsim = 99, seed = 7)
  set.seed(7)
  paths <- lapply(1:99, function(i) s * cumsum(rnorm(n)))
  ref <- vapply(paths, function(v) alternating_root_test(v, det = det, pvalue = "simulate", nsim = 1, seed = 1)$statistic, 1)
  stopifnot(a$p.value == (1 + sum(ref >= a$statistic)) / 100, near(b$statistic, a$statistic, 1e-7), b$p.value == a$p.value)
}
stopifnot(fails(alternating_root_test(numeric(0))))
# decisions that the tables cannot make
says <- function(e, what) grepl(what, tryCatch({ force(e); "" }, error = conditionMessage))
set.seed(1)
e <- matrix(rnorm(5200), 200)
for (level in c(0.0005, 0.9995))
  stopifnot(says(stacked_rank_test(e[, 1:2], level = level), "censored"), says(segment_adf_test(e[, 1], level = level), "censored"))
stopifnot(says(joint_unit_root_test(e[, 1:2], level = 0.003, nsim = 1999, series_pvalue = "table"), "censored"),
          says(joint_unit_root_test(apply(e, 2, cumsum), vector = "none", nsim = 99, series_pvalue = "table"), "censored"),
          any(grepl("<= 0.004", capture.output(print(joint_unit_root_test(e[, 1:2], nsim = 99, seed = 1, series_pvalue = "table"))), fixed = TRUE)))
for (cut in list(-1, NaN, Inf, NULL, NA_real_)) stopifnot(says(za_lagged_test(W[, 1], cutoff = cut), "cutoff"))
b <- za_lagged_test(W[, 1] + 1e4 * D)
want <- lagged_series_test(W[, 1] + 1e4 * D)$statistic       # constant only: this part does change with a drift
stopifnot(near(b$statistic, za_lagged_test(W[, 1])$statistic, 1e-8), near(b$details[[1]], want), singular(za_lagged_test(W[, 1] + 1e9 * D)))
for (j in 1:40) {
  set.seed(j)
  x <- cumsum(sample(c(-1, 1), 120, replace = TRUE))
  S <- matrix(sample(c(-1, 1), 19 * 119, replace = TRUE), 19)
  a <- break_test(x, "level", 0, "min", signs = S, level = 0.1)
  b <- break_test(x + 1e8 * t, "level", 0, "min", signs = S, level = 0.1)
  stopifnot(a$break.date == b$break.date, a$p.value == b$p.value)
}
warns <- function(e, what) grepl(what, tryCatch({ force(e); "" }, warning = conditionMessage))
stopifnot(warns(partner_test(W[1:30, 1], ma_weights(3)), "length 30"), warns(segment_adf_test(W[1:35, 1]), "shortest segment"),
          warns(ers_lagged_test(W[, 1], det = "const", det_lagged = "trend"), "length 120"))
for (cut in list(-1, NaN, Inf, NULL, TRUE, "20")) for (rule in c("thesis", "calibrated"))
  stopifnot(says(ers_lagged_test(W[, 1], rule = rule, cutoff = cut), "cutoff"))
# a level exactly at the resolution: 1 - 0.9 is slightly below 0.1 in floating point
set.seed(2)
e <- rnorm(200)
for (s in list(c(0.01, 0.9), c(0.005, 0.8), c(0.002, 0.5))) {
  a <- ers_lagged_test(e, level = s[1], right_share = s[2])
  stopifnot(a$p.left == 0.001, near(a$p.value, s[1]), !a$unit.root)
}
b <- ers_lagged_test(e, level = 0.1, right_share = 0.9, pvalue = "simulate", nsim = 99, seed = 1)
stopifnot(b$p.left == 0.01, near(b$p.value, 0.1), !b$unit.root)
# break_test states the length it needs
stopifnot(says(break_test(W[1:60, 1]), "at least 67"), says(break_test(W[1:40, 1]), "at least 67"), says(break_test(W[1:66, 1]), "too short"))
invisible(suppressWarnings(break_test(W[1:67, 1], nsim = 19, level = 0.1, seed = 1)))
cat("test-robustness.R: all checks passed\n")
