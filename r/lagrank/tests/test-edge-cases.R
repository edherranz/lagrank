# Invariance, underdetermined regressions, short series, invalid arguments, labels, censoring.
if (!exists("ers_lagged_test")) library(lagrank)
dd <- if (exists(".lagrank_test_data")) .lagrank_test_data else system.file("extdata", package = "lagrank")
S <- as.matrix(read.csv(file.path(dd, "series.csv")))
close_to <- function(a, b, rel = 1e-6) abs(a - b) <= rel * max(1, abs(b))
fails <- function(expr, pattern = NULL) {
  r <- tryCatch({ expr; NULL }, error = function(e) conditionMessage(e))
  !is.null(r) && (is.null(pattern) || grepl(pattern, r))
}
warns <- function(expr) {
  hit <- FALSE
  withCallingHandlers(expr, lagrank_calibration_warning = function(w) { hit <<- TRUE; invokeRestart("muffleWarning") })
  hit
}
quiet <- function(expr) withCallingHandlers(expr, lagrank_calibration_warning = function(w) invokeRestart("muffleWarning"))

# 02: adding a constant or changing units changes nothing
set.seed(2); x <- cumsum(rnorm(100))
for (det in c("const", "trend")) {
  base <- ers_lagged_test(x, det = det)
  for (y in list(x + 1e8, x - 3e6, x * 1e-9 + 5, x * 1e7)) {
    r <- ers_lagged_test(y, det = det)
    stopifnot(identical(r$decision, base$decision), close_to(r$p.value, base$p.value), close_to(r$signed.root, base$signed.root),
              close_to(r$ers$statistic, base$ers$statistic),
              close_to(lagged_series_test(y, det = det)$statistic, lagged_series_test(x, det = det)$statistic),
              close_to(adf_tau(y, 4, det)$t, adf_tau(x, 4, det)$t),
              close_to(ers_test(y, "dfgls", det)$statistic, ers_test(x, "dfgls", det)$statistic))
  }
}
stopifnot(close_to(lagged_series_test(x * 1e-8, det = "none")$statistic, lagged_series_test(x, det = "none")$statistic, 1e-9))
set.seed(3); Y <- apply(matrix(rnorm(900), 300, 3), 2, cumsum)
Y2 <- sweep(sweep(Y, 2, c(1e-3, 1, 1e4), "*"), 2, c(1e3, -4, 0), "+")
stopifnot(all(abs(quiet(stacked_rank_test(Y2))$table$statistic - quiet(stacked_rank_test(Y))$table$statistic) < 1e-6 * 30))

# 01: the regression that signs the statistic must be estimable
set.seed(1); x80 <- cumsum(rnorm(80))
stopifnot(fails(signed_root(x80, 42, 1), "cannot be estimated"), fails(quiet(ers_lagged_test(x80, k = 42, p = 1)), "cannot be estimated"),
          fails(adf_tau(x80[1:20], 15), "observations for"))
r <- quiet(lagged_series_test(x80, 42, 1))
stopifnot(is.na(r$sign.t), grepl("^not available", r$direction))

# 03: rank selection stops where there is no p-value
for (n in 7:9) {
  set.seed(100 + n); Yn <- apply(matrix(rnorm(400 * n), 400, n), 2, cumsum)
  r <- quiet(stacked_rank_test(Yn))
  stopifnot(is.na(r$rank.estimate), grepl("tables stop at 6", r$note), is.na(r$table$p.value[1]))
}
set.seed(107); Y7 <- apply(matrix(rnorm(300 * 7), 300, 7), 2, cumsum)
r <- stacked_rank_test(Y7, pvalue = "simulate", nsim = 99, seed = 1)
stopifnot(!is.na(r$rank.estimate), all(r$table$p.value > 0 & r$table$p.value <= 1), fails(stacked_rank_test(Y7, pvalue = "simulate", nsim = 10), "cannot resolve"))

# 18: asymptotic system p-values warn when the sample is short for the dimension
set.seed(18); Y4 <- apply(matrix(rnorm(205 * 4), 205, 4), 2, cumsum)
stopifnot(warns(stacked_rank_test(Y4)), !warns(stacked_rank_test(Y4, pvalue = "simulate", nsim = 39, seed = 0)))

# 04: tabulated p-values are refused or flagged for short series
set.seed(4); x <- cumsum(rnorm(300))
stopifnot(fails(ers_lagged_test(x[1:40]), "start at length 50"), fails(ers_test(x[1:40]), "start at length 50"),
          warns(ers_lagged_test(x[1:70])), warns(lagged_series_test(x[1:60])), warns(ers_lagged_test(x[1:150], det = "trend")),
          !warns(ers_lagged_test(x[1:200])), !warns(ers_lagged_test(x[1:200], det = "trend")), !warns(ers_lagged_test(x[1:150])),
          !warns(lagged_series_test(x[1:200])))
r <- ers_lagged_test(x[1:30], pvalue = "simulate", nsim = 99, seed = 1)
stopifnot(r$p.value > 0, r$p.value <= 1, startsWith(r$pvalue.method, "simulated"))

# 11: invalid inputs stop with an error
set.seed(41); x <- cumsum(rnorm(150))
stopifnot(fails(ers_test(x, pvalue = "simulate", nsim = -2)), fails(lagged_series_test(x, pvalue = "simulate", nsim = 0)),
          fails(adf_tau(x, 0, "const", nobs = 1000)), fails(johansen_eigen(x, 1, "const", nobs = 1000)),
          fails(lagged_series_test(cbind(x, rev(x)))), fails(stacked_rank_test(cbind(x, rev(x)), p = 0.5)),
          fails(lagged_series_test(x, k = 2.5)), fails(lagged_series_test(x, k = TRUE)), fails(lagged_series_test(x, p = "most")),
          fails(lagged_series_test(rep(1, 100))), fails(ers_test(rep(0, 100))), fails(lagged_series_test(c(x[-150], NA))),
          fails(rolling_lagged_test(x, window = 60, step = -5)), fails(rolling_lagged_test(c(x, Inf), window = 60)),
          fails(rolling_lagged_test(x, window = 60, nsim = -1)), fails(first_eigenvalue_test(x, nsim = 0)),
          fails(ers_lagged_test(x, level = 1)), fails(ers_lagged_test(x, right_share = 0)), fails(ers_lagged_test(x, det = NULL)),
          fails(partner_test(x, c(0.5, 0.5), p = 1.5)), fails(ma_weights(0)), fails(simulate_null(100, nsim = 0)),
          fails(ers_critical_values("ptest", "const", 0)))
stopifnot(identical(unname(lagged_series_test(matrix(x, ncol = 1))$statistic), unname(lagged_series_test(x)$statistic)))

# 12: simulated results carry one set of p-values
cc <- ers_lagged_test(x, pvalue = "simulate", nsim = 99, seed = 41)
stopifnot(identical(cc$ers$p.value, cc$p.left), identical(cc$ers$pvalue.method, cc$pvalue.method),
          close_to(cc$p.value, min(1, cc$p.left / 0.8, cc$p.right / 0.2), 1e-12),
          fails(ers_lagged_test(x, pvalue = "simulate", nsim = 50), "cannot resolve"))
tt <- ers_lagged_test(x, rule = "thesis", pvalue = "simulate", nsim = 19, seed = 1)
stopifnot(is.na(tt$p.value), identical(tt$ers$p.value, tt$p.left))

# 14: results name a tail, not a mechanism; one sign convention
texts <- c(lagged_series_test(S[, "ex"])$direction, lagged_series_test(S[, "ar"])$direction,
           ers_lagged_test(S[, "ex"])$decision, ers_lagged_test(S[, "ar"])$decision, ers_lagged_test(S[, "ex"], rule = "thesis")$decision,
           capture.output(print(ers_lagged_test(S[, "ex"]))), capture.output(print(lagged_series_test(S[, "ex"]))),
           capture.output(print(rolling_lagged_test(S[, "ex"], window = 80, step = 20))))
stopifnot(!any(grepl("explosive", texts)), !any(grepl("stationary", texts[1:5])))
m <- lagged_series_test(S[, "ex"]); s <- signed_root(S[, "ex"])
stopifnot(close_to(m$sign.t, s$adf.t, 1e-12), m$sign.lags == 4, s$adf.lags == 4)

# 19: censoring, boundaries and exact fits
stopifnot(pvalue_from_table(1e6) == 0.001, format_pvalue(0.001) == "<= 0.001", format_pvalue(0.999) == ">= 0.999",
          format_pvalue(0.001, tabulated = FALSE) == "0.001", fails(ers_lagged_test(S[, "rw"], level = 0.004), "cannot resolve"),
          any(grepl("p-value <= 0.001", capture.output(print(lagged_series_test(S[, "ex"]))))),
          fails(adf_tau(rep(c(0, 1, 0), 40), 1)))
# 02: accuracy on fast-growing paths; reference values from 60-digit arithmetic (replication/precision_check.py)
lcg_path <- function(rho, L, seed = 12345) {      # e_t = +-1 from a linear congruential generator; exact in doubles
  s <- seed; prev <- 0; x <- numeric(L)
  for (i in seq_len(L)) {
    s <- (s * 69069 + 1) %% 4294967296
    prev <- rho * prev + (if (s >= 2147483648) 1 else -1)
    x[i] <- prev
  }
  x
}
ref <- rbind(c(0.97, 600, 6.502184546731138, -2.543983422897702, 1e-10),
             c(1.03, 600, 120.36868280643013, 12.393264716585287, 1e-7),
             c(1.03, 800, 168.64046000179817, 14.717440781637963, 1e-5))
for (i in seq_len(nrow(ref))) {
  r <- quiet(lagged_series_test(lcg_path(ref[i, 1], ref[i, 2])))
  stopifnot(abs(r$statistic - ref[i, 3]) <= ref[i, 5] * ref[i, 3], abs(r$sign.t - ref[i, 4]) <= ref[i, 5] * abs(ref[i, 4]))
}
stopifnot(fails(lagged_series_test(lcg_path(1.05, 700)), "collinear"))     # the last value is about 1.6e15
cat("test-edge-cases.R: all checks passed\n")
