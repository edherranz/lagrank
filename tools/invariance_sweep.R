# Do the results stay the same when they must? The R twin of invariance_sweep.py, with the package installed:
#   Rscript tools/invariance_sweep.R [seed]
suppressPackageStartupMessages(library(lagrank))
args <- commandArgs(TRUE)
set.seed(if (length(args)) as.integer(args[1]) else 1L)
# statistics and tabulated p-values (compared with a tolerance); dates, lags and p-values that count paths (exactly)
val <- function(num, exact = numeric(0)) {
  if (length(num) + length(exact) == 0) stop("nothing to compare")
  list(num = as.numeric(num), exact = as.numeric(exact))
}
tests <- function(Tn, nsim = 99) {
  S <- matrix(sample(c(-1, 1), nsim * (Tn - 1), replace = TRUE), nsim)
  F <- list()
  add <- function(name, f, trend) F[[name]] <<- list(f = f, trend = trend)
  for (det in c("const", "trend")) local({
    det <- det
    tr <- det == "trend"
    for (p in list(0, 1, "max")) local({ p <- p; add(paste("lagged", det, p), function(Y) with(lagged_series_test(Y[, 1], p = p, det = det), val(c(statistic, p.value))), tr) })
    add(paste("signed_root", det), function(Y) val(unlist(signed_root(Y[, 1], det = det)[c("root", "adf.t")])), tr)
    add(paste("first", det), function(Y) { r <- first_eigenvalue_test(Y[, 1], det = det, nsim = 49, seed = 1); val(r$statistic, r$p.value) }, tr)
    for (lg in c(0, 2)) local({ lg <- lg; add(paste("adf", det, lg), function(Y) val(adf_tau(Y[, 1], lg, det)$t), tr) })
    add(paste("partner", det), function(Y) with(partner_test(Y[, 1], ma_weights(3), det = det), val(c(statistic, p.value))), tr)
    add(paste("rolling", det), function(Y) {
      w <- rolling_lagged_test(Y[, 1], window = 60, step = 20, det = det)$windows
      stopifnot(nrow(w) == (Tn - 60) %/% 20 + 1)
      val(c(w$sign.t, w$statistic))
    }, tr)
    add(paste("johansen", det), function(Y) val(johansen_eigen(Y, 1, det)[[1]]), tr)
    add(paste("alternating", det), function(Y) with(alternating_root_test(Y[, 1], det = det), val(c(statistic, p.value))), tr)
    for (ty in c("ptest", "dfgls")) for (lg in list(0, 2, "bic")) local({
      ty <- ty; lg <- lg
      add(paste("ers", ty, det, lg), function(Y) with(ers_test(Y[, 1], ty, det, lg), val(c(statistic, p.value), lags)), tr)
    })
  })
  for (kw in list(list(), list(null_lags = 1), list(rank = 1), list(rank = 1, null_lags = 2), list(vector = "stack"), list(rank = 1, vector = "stack"))) local({
    kw <- kw
    add(paste("joint", deparse(kw)), function(Y) { r <- do.call(joint_unit_root_test, c(list(Y, signs = S), kw)); val(c(r$statistics, r$roots), r$p.value) }, FALSE)
  })
  for (m in c("level", "both")) for (d in list("null", "min", Tn %/% 2)) for (lg in list(0, 1, "aic")) local({
    m <- m; d <- d; lg <- lg
    add(paste("break", m, d, lg), function(Y) with(break_test(Y[, 1], m, lg, d, signs = S), val(statistic, c(p.value, break.date, lags))), TRUE)
  })
  for (m in c("level", "both")) local({ m <- m; add(paste("break system", m), function(Y) with(break_test(Y, m, 1, signs = S), val(statistic, c(p.value, break.date))), TRUE) })
  for (m in c("level", "trend", "both")) for (lg in c(0, 1, 3)) local({
    m <- m; lg <- lg
    add(paste("za", m, lg), function(Y) with(za_test(Y[, 1], m, lg), val(statistic, breaks)), TRUE)
  })
  add("bai_perron", function(Y) { b <- bai_perron(Y[, 1]); val(numeric(0), c(length(b), b)) }, TRUE)
  add("stacked", function(Y) val(unlist(stacked_rank_test(Y)$table[c("statistic", "p.value")])), FALSE)
  add("za_lagged", function(Y) with(za_lagged_test(Y[, 1]), val(c(statistic, details[["lagged-series statistic"]]), c(breaks, reject))), FALSE)
  add("hbpza", function(Y) with(hbpza_test(Y[, 1]), val(statistic, breaks)), TRUE)
  add("segment_adf", function(Y) with(segment_adf_test(Y[, 1]), val(c(stat, p.value), c(start, end))), TRUE)
  add("threshold", function(Y) with(threshold_test(Y[, 1], signs = S), val(statistic, p.value)), FALSE)
  F
}
bad <- done <- refused <- 0
run <- function(f, Y) tryCatch(suppressWarnings(f(Y)), error = function(e)
  paste(if (inherits(e, "lagrank_singular_error")) "singular:" else "error:", substr(conditionMessage(e), 1, 60)))
for (cs in list(c(120, 1), c(120, 64), c(200, 64))) {
  Tn <- cs[1]
  unit <- cs[2]
  Y <- apply(if (unit == 1) matrix(sample(c(-1, 1), 3 * Tn, replace = TRUE), Tn) else matrix(round(unit * rnorm(3 * Tn)), Tn), 2, cumsum)
  ch <- list(list("sign", function(Y) -Y, 1, FALSE))
  for (v in c(1e4, 1e8, 1e12)) ch <- c(ch, list(list(paste("level", v), local({ v <- v; function(Y) Y + v }), 1, FALSE)))
  for (v in c(1e2, 1e4, 25e3, 3e4, 1e5, 1e6, 1e8, 1e10)) ch <- c(ch, list(list(paste("drift", v), local({ v <- v; function(Y) Y + v * (seq_len(nrow(Y)) - 1) }), v * Tn, TRUE)))
  for (v in 2^c(-400, -30, 30, 400)) ch <- c(ch, list(list(paste("scale", v), local({ v <- v; function(Y) Y * v }), 1, FALSE)))
  F <- tests(Tn)
  for (nm in names(F)) {
    a <- run(F[[nm]]$f, Y)
    if (is.character(a)) bad <- bad + 1
    if (is.character(a)) cat("T=", Tn, " step ", unit, " | ", nm, " stops on the data as they are: ", a, "\n", sep = "")
    for (h in ch) {
      if (h[[4]] && !F[[nm]]$trend) next
      done <- done + 1
      b <- run(F[[nm]]$f, h[[2]](Y))
      same <- if (is.character(a) || is.character(b)) FALSE else {
        tol <- 1e-8 + 1e-14 * h[[3]] / unit
        length(a$num) == length(b$num) && identical(a$exact, b$exact) &&
          all(abs(a$num - b$num) <= tol * pmax(1, abs(a$num)) | (is.na(a$num) & is.na(b$num)))
      }
      if (!same && h[[4]] && h[[3]] >= 1e8 * Tn && is.character(b)) {
        refused <- refused + 1                                # allowed: too few digits are left, and the test says so
      } else if (!same) {
        bad <- bad + 1
        cat("T=", Tn, " step ", unit, " | ", nm, " | ", h[[1]], " | ", paste(format(unlist(a)), collapse = " "), " | ", paste(format(unlist(b)), collapse = " "), "\n", sep = "")
      }
    }
  }
}
cat(length(F), "settings,", done, "comparisons,", refused, "refused at drifts of 1e8 and more,", bad, "differences\n")
