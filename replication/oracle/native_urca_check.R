# Checks the installed lagrank package against the released urca package on native R.
# Needs: install.packages("urca"), and lagrank installed.   Usage: Rscript native_urca_check.R
library(lagrank)
cat("lagrank", as.character(packageVersion("lagrank")), "| urca", as.character(packageVersion("urca")), "| R", as.character(getRversion()), "\n")
dd <- system.file("extdata", package = "lagrank")
S <- read.csv(file.path(dd, "series.csv"))
S$trended <- S$ar + 0.2 * seq_len(nrow(S)); S$rwdrift <- S$rw + 0.3 * seq_len(nrow(S))
# 1. the stored urca values (made under webR from urca's sources) against the released urca package
ref <- read.csv(file.path(dd, "urca_ers.csv"), stringsAsFactors = FALSE)
worst_store <- 0; worst_dfgls <- 0
for (i in seq_len(nrow(ref))) {
  r <- ref[i, ]
  u <- urca::ur.ers(S[[r$series]], type = r$type, model = r$model, lag.max = r$lagmax)@teststat
  worst_store <- max(worst_store, abs(u - r$stat) / max(1, abs(r$stat)))
  if (r$type == "DF-GLS") {
    mine <- ers_test(S[[r$series]], "dfgls", if (r$model == "constant") "const" else "trend", lags = r$lagmax)$statistic
    worst_dfgls <- max(worst_dfgls, abs(mine - u) / max(1, abs(u)))
  }
}
cat(sprintf("stored urca values vs urca %s on native R: %d cases, max relative difference %.2e\n", packageVersion("urca"), nrow(ref), worst_store))
cat(sprintf("lagrank DF-GLS vs urca DF-GLS, computed live: %d cases, max relative difference %.2e\n", sum(ref$type == "DF-GLS"), worst_dfgls))
# 2. lagged-series statistic against urca::ca.jo on the lag pair (the thesis construction), K = 2, constant
worst <- 0; ok <- 0; failed <- character(0)
for (nm in c("rw", "ar", "ex", "rw2", "rwar")) for (k in c(2, 3, 5)) {
  x <- S[[nm]]; L <- length(x)
  Z <- cbind(x = x[(k + 1):L], xlag = x[1:(L - k)])
  cj <- try(urca::ca.jo(Z, type = "eigen", ecdet = "none", K = 2, spec = "transitory"), silent = TRUE)
  mine <- unname(lagged_series_test(x, k = k, p = 1, det = "const")$statistic)
  if (inherits(cj, "try-error")) { failed <- c(failed, sprintf("%s k=%d (lagrank gives %.2f)", nm, k, mine)); next }
  stopifnot(grepl("r <= 1", rownames(cj@cval)[1]))
  ok <- ok + 1
  worst <- max(worst, abs(mine - cj@teststat[1]) / max(1, abs(mine)))
}
cat(sprintf("lagged-series statistic vs urca::ca.jo (r <= 1, K = 2): %d cases, max relative difference %.2e\n", ok, worst))
if (length(failed)) cat("ca.jo stopped with a singular matrix on:", paste(failed, collapse = "; "), "\n")
# 3. the invariance point: urca's P-test with a trend moves when a trend is added to the data
u1 <- urca::ur.ers(S$ar, type = "P-test", model = "trend", lag.max = 4)@teststat
u2 <- urca::ur.ers(S$trended, type = "P-test", model = "trend", lag.max = 4)@teststat
m1 <- ers_test(S$ar, "ptest", "trend")$statistic; m2 <- ers_test(S$trended, "ptest", "trend")$statistic
cat(sprintf("P-test with trend, series vs series + 0.2 t:  urca %.4f -> %.4f   lagrank %.4f -> %.4f\n", u1, u2, m1, m2))

# Zivot-Andrews: statistic and break date against ur.za
B <- read.csv(system.file("extdata", "break_series.csv", package = "lagrank"))
worst <- 0
for (j in 1:3) for (l in c(0, 2)) for (m in c("level", "trend", "both")) {
  u <- urca::ur.za(B[[j]], model = c(level = "intercept", trend = "trend", both = "both")[[m]], lag = if (l == 0) NULL else l)
  a <- za_test(B[[j]], m, l)
  stopifnot(a$breaks == u@bpoint + 1)
  worst <- max(worst, abs(a$statistic - u@teststat))
}
cat("Zivot-Andrews against ur.za, 18 cases: largest difference ", format(worst), ", dates equal\n", sep = "")
