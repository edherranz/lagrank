# Tests for the joint two-sided test: sign-flip calibration, null models with lags or positive rank, weights,
# single-series p-values.
if (!exists("joint_unit_root_test")) library(lagrank)
dd <- if (exists(".lagrank_test_data")) .lagrank_test_data else system.file("extdata", package = "lagrank")
S <- as.matrix(read.csv(file.path(dd, "series.csv")))
YJ <- S[, c("rw", "rw2", "rwar")]
SG <- as.matrix(read.csv(file.path(dd, "joint_signs.csv"), header = FALSE))
close_to <- function(a, b, rel = 1e-8) abs(a - b) <= rel * max(1, abs(b))
fails <- function(expr) inherits(try(expr, silent = TRUE), "try-error")

# fixed series and fixed sign flips; shared with the Python package
ex <- read.csv(file.path(dd, "expected_joint.csv"), stringsAsFactors = FALSE)
for (i in seq_len(nrow(ex))) {
  r <- joint_unit_root_test(YJ, vector = ex$vector[i], signs = SG)
  stopifnot(abs(r$p.value - ex$pvalue[i]) < 1e-12, r$nsim == 39,
            close_to(r$statistics[["upper"]], ex$stat_upper[i]), close_to(r$statistics[["lower"]], ex$stat_lower[i]),
            is.na(ex$stat_vector[i]) || close_to(r$statistics[["vector"]], ex$stat_vector[i]),
            r$series.upper == ex$series_upper[i], r$series.lower == ex$series_lower[i])
}

# reproducible, invariant to units, shifts, a common sign and the order of the series
set.seed(5); Y <- apply(matrix(rnorm(480), 160, 3), 2, cumsum)
a <- joint_unit_root_test(Y, nsim = 59, seed = 7); b <- joint_unit_root_test(Y, nsim = 59, seed = 7)
stopifnot(identical(a$p.value, b$p.value), a$p.value > 0, a$p.value <= 1)
set.seed(1); sg <- matrix(sample(c(-1, 1), 59 * 159, replace = TRUE), 59, 159)
base <- joint_unit_root_test(Y, signs = sg)$p.value
for (Z in list(sweep(sweep(Y, 2, c(1e-3, 3, 1e4), "*"), 2, c(5e3, 0, -2), "+"), -Y, Y[, c(3, 1, 2)]))
  stopifnot(abs(joint_unit_root_test(Z, signs = sg)$p.value - base) < 1e-12)
invisible(capture.output(print(a)))

# a mildly explosive series is detected
set.seed(11); E <- matrix(rnorm(205 * 4), 205, 4); Yx <- E
for (t in 2:205) Yx[t, ] <- c(1.03, 1, 1, 1) * Yx[t - 1, ] + E[t, ]
colnames(Yx) <- c("a", "b", "c", "d")
r <- joint_unit_root_test(Yx, nsim = 99, seed = 1)
stopifnot(r$reject, grepl("largest signed root", r$leading), r$names[r$series.upper] == "a")

# bad arguments
stopifnot(fails(joint_unit_root_test(Y, vector = "both")), fails(joint_unit_root_test(Y, nsim = 10)), fails(joint_unit_root_test(Y, level = 0)),
          fails(joint_unit_root_test(Y, lags = -1)), fails(joint_unit_root_test(Y, k = 2, p = 2)), fails(joint_unit_root_test(Y, names = "a")),
          fails(joint_unit_root_test(Y, signs = matrix(1, 30, 5))), fails(joint_unit_root_test(Y, signs = matrix(0, 30, 159))),
          fails(joint_unit_root_test(rbind(Y, c(NA, 0, 0)))), fails(joint_unit_root_test(Y[1:20, ])))

# weights, null models with lags and with positive rank, single-series p-values; shared with the Python package
YC <- cbind(S[, "rw"], S[, "rw"] + S[, "ar"], S[, "rw2"])   # cointegrated: random walk, the same plus a stationary series, another
opt <- list(weights = list(YJ, list(weights = c(1, 2, 0.5))), upper_only = list(YJ, list(weights = c(vector = 0, lower = 0))),
            null_lags_1 = list(YJ, list(null_lags = 1)), rank_1 = list(YC, list(rank = 1)),
            rank_1_stack = list(YC, list(rank = 1, vector = "stack", null_lags = 2)), rank_0_on_cointegrated = list(YC, list()),
            series_table = list(YJ, list(series_pvalue = "table")),
            series_table_upper_rank_1 = list(YC, list(series_pvalue = "table", rank = 1, weights = c(lower = 0))))
eo <- read.csv(file.path(dd, "expected_joint_options.csv"), stringsAsFactors = FALSE)
stopifnot(setequal(eo$case, names(opt)))
for (i in seq_len(nrow(eo))) {
  o <- opt[[eo$case[i]]]
  r <- do.call(joint_unit_root_test, c(list(o[[1]], signs = SG), o[[2]]))
  want <- unlist(eo[i, c("p_upper_1", "p_upper_2", "p_upper_3", "p_lower_1", "p_lower_2", "p_lower_3")])
  got <- c(r$series$p.upper, r$series$p.lower)
  stopifnot(abs(r$p.value - eo$pvalue[i]) < 1e-12, abs(r$null.root - eo$null_root[i]) < 1e-7,
            close_to(r$statistics[["vector"]], eo$stat_vector[i]),
            identical(is.na(got), unname(is.na(want))), all(abs(got - want)[!is.na(want)] < 1e-12))
}

# weights: only the ratios count; one departure alone gives that component's own p-value
set.seed(2); sg <- matrix(sample(c(-1, 1), 99 * 159, replace = TRUE), 99, 159)
base <- joint_unit_root_test(Y, signs = sg)
for (w in list(c(1, 1, 1), c(4, 4, 4), c(vector = 1)))
  stopifnot(identical(joint_unit_root_test(Y, signs = sg, weights = w)$p.value, base$p.value))
stopifnot(identical(unname(base$weights), c(1, 1, 1)), identical(names(base$weights), c("vector", "upper", "lower")))
for (key in c("vector", "upper", "lower")) {
  r <- joint_unit_root_test(Y, signs = sg, weights = setNames(as.numeric(c("vector", "upper", "lower") == key), c("vector", "upper", "lower")))
  stopifnot(abs(r$p.value - base$component.p.values[[key]]) < 1e-12, sum(is.na(r$component.p.values)) == 2)
}
up <- joint_unit_root_test(Y, signs = sg, weights = c(vector = 0, lower = 0))
stopifnot(all(is.na(up$series$p.lower)), all(up$series$p.upper <= base$series$p.upper + 1e-12),
          any(grepl("the upper tail", capture.output(print(up)))), any(grepl("^weights:", capture.output(print(up)))))
stopifnot(identical(joint_unit_root_test(Y, signs = sg, vector = "none")$p.value, joint_unit_root_test(Y, signs = sg, weights = c(0, 1, 1))$p.value))
stopifnot(fails(joint_unit_root_test(Y, signs = sg, weights = c(1, 1))), fails(joint_unit_root_test(Y, signs = sg, weights = c(1, -1, 1))),
          fails(joint_unit_root_test(Y, signs = sg, weights = c(0, 0, 0))), fails(joint_unit_root_test(Y, signs = sg, weights = c(upper = NA))),
          fails(joint_unit_root_test(Y, signs = sg, weights = c(left = 1))),
          fails(joint_unit_root_test(Y, signs = sg, vector = "none", weights = c(upper = 0, lower = 0))))

# rank and null_lags
stopifnot(base$method == "sign flips", base$rank == 0, base$null.lags == 0, base$null.root == 0)
b1 <- joint_unit_root_test(Y, signs = sg, null_lags = 1)
stopifnot(b1$method == "restricted wild bootstrap", b1$null.lags == 1, b1$null.root > 0, b1$null.root < 1,
          all(abs(b1$statistics - base$statistics) < 1e-9), any(grepl("fitted under the null (1 lagged difference,", capture.output(print(b1)), fixed = TRUE)))
c1 <- joint_unit_root_test(YC, signs = SG, rank = 1)
je <- johansen_eigen(YC, 1, "const")
stopifnot(c1$rank == 1, c1$null.lags == 1, c1$lags == 1, any(grepl("1 stationary combination,", capture.output(print(c1)), fixed = TRUE)),
          close_to(c1$statistics[["vector"]], -je$nobs * sum(log1p(-je$eigenvalues[2:3])), 1e-9))
Z <- sweep(sweep(YC, 2, c(1e-3, 3, 1e4), "*"), 2, c(5e3, 0, -2), "+")[, c(3, 1, 2)]
d1 <- joint_unit_root_test(Z, signs = SG, rank = 1)
stopifnot(abs(d1$p.value - c1$p.value) < 1e-12, abs(d1$null.root - c1$null.root) < 1e-8)
stopifnot(fails(joint_unit_root_test(YC, signs = SG, rank = 3)), fails(joint_unit_root_test(YC, signs = SG, rank = -1)),
          fails(joint_unit_root_test(YC, signs = SG, rank = 1.5)), fails(joint_unit_root_test(YC, signs = SG, null_lags = -1)),
          fails(joint_unit_root_test(Y[, 1], nsim = 59, vector = "none", rank = 1)))

# a null model with a root outside the unit circle: inconclusive
set.seed(3); E <- matrix(rnorm(205 * 3), 205, 3); Ye <- E
for (t in 2:205) Ye[t, ] <- c(1.04, 1, 1) * Ye[t - 1, ] + E[t, ]
re <- joint_unit_root_test(Ye, null_lags = 1, nsim = 99, seed = 1)
stopifnot(is.na(re$p.value), is.na(re$reject), re$null.root > 1, grepl("inconclusive", re$note), nrow(re$flagged) == 0,
          all(is.na(re$series$p.upper)), re$series.upper == 1, any(grepl("none (inconclusive)", capture.output(print(re)), fixed = TRUE)))

# single series: the explosive one is the one flagged; adjusted p-values are not below the one-series, one-tail p-values
r <- joint_unit_root_test(Yx, nsim = 499, seed = 1)
stopifnot(identical(r$series$series, c("a", "b", "c", "d")), all(r$series$p.upper > 0, r$series$p.upper <= 1, r$series$p.lower > 0, r$series$p.lower <= 1),
          which.min(r$series$p.upper) == 1, all(r$flagged$series == "a"), all(r$flagged$tail == "upper"), nrow(r$flagged) >= 1)
set.seed(4); sg2 <- matrix(sample(c(-1, 1), 199 * 204, replace = TRUE), 199, 204)
r2 <- joint_unit_root_test(Yx, signs = sg2)
for (j in 1:4) {
  stopifnot(r2$series$p.upper[j] >= joint_unit_root_test(Yx[, j], signs = sg2, vector = "none", weights = c(lower = 0))$p.value - 1e-12,
            r2$series$p.lower[j] >= joint_unit_root_test(Yx[, j], signs = sg2, vector = "none", weights = c(upper = 0))$p.value - 1e-12)
}

# tabulated single-series p-values: Bonferroni over the series and tails in use
set.seed(11); E5 <- matrix(rnorm(205 * 4), 205, 4); Y5 <- E5
for (t in 2:205) Y5[t, ] <- c(1.05, 1, 1, 1) * Y5[t - 1, ] + E5[t, ]
colnames(Y5) <- c("a", "b", "c", "d")
ta <- joint_unit_root_test(Y5, nsim = 99, seed = 1)
tb <- joint_unit_root_test(Y5, nsim = 99, seed = 1, series_pvalue = "table")
stopifnot(ta$series.method == "paths", tb$series.method == "table", identical(ta$p.value, tb$p.value),
          any(grepl("tabulated law, Bonferroni", capture.output(print(tb)))), any(grepl("reference paths, min-p", capture.output(print(ta)))))
for (j in 1:4) {
  sr <- signed_root(Y5[, j])
  cdf <- lagrank:::.ers_cdf(sr$root, "tau_const", sr$nobs)
  stopifnot(close_to(tb$series$p.upper[j], min(1, 8 * min(max(1 - cdf, 0.001), 0.999))),
            close_to(tb$series$p.lower[j], min(1, 8 * min(max(cdf, 0.001), 0.999))))
}
stopifnot(tb$flagged$series[1] == "a", tb$flagged$tail[1] == "upper", close_to(tb$flagged$p.value[1], 0.008))
tc <- joint_unit_root_test(Y5, nsim = 99, seed = 1, series_pvalue = "table", weights = c(lower = 0))
td <- joint_unit_root_test(Y5, nsim = 99, seed = 1, series_pvalue = "table", weights = c(upper = 3))
stopifnot(all(is.na(tc$series$p.lower)), close_to(tc$series$p.upper[1], 0.004), close_to(td$series$p.upper[1], 0.001 * 16 / 3), td$series$p.lower[1] == 1)
te <- joint_unit_root_test(Y5, nsim = 99, seed = 1, series_pvalue = "table", null_lags = 1)
stopifnot(is.na(te$p.value), is.na(te$reject), nrow(te$flagged) == 0)
stopifnot(fails(joint_unit_root_test(Y5, nsim = 99, series_pvalue = "holm")), fails(joint_unit_root_test(Y5[1:45, 1:2], nsim = 99, series_pvalue = "table")))
got <- tryCatch(joint_unit_root_test(Y5[1:80, 1:2], nsim = 99, seed = 1, series_pvalue = "table"), lagrank_calibration_warning = function(w) "warned")
stopifnot(identical(got, "warned"))
cat("test-joint.R: all checks passed\n")
