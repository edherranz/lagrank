# Thesis Tables 2.1, 2.2, 2.5 to 2.10 and 2.12 from the seeds printed in the thesis, digit by digit.
#   Rscript thesis_exact.R > output/thesis_exact.txt        (needs urca; about eight minutes)
# The settings below were found by matching the printed digits; the original program is lost.
#   series      x[1] = e[1] ("first draw") or x[1] = 0 ("zero"), x[t] = phi x[t-1] + e[t], e = rnorm()
#   seed        set.seed() before every value of phi: 1234 for Tables 2.1 and 2.2, 12345 for the others
#   lagged      urca::ca.jo(cbind(x[t], x[t-k]), type = "eigen", ecdet = "none", K = 2), r <= 1; k = 3, or 30 in Tables 2.2 and 2.6
#   ERS         urca::ur.ers(x, type, model = "trend"), 4 lagged differences
#   ADF         Table 2.12: the regression of tseries::adf.test (constant, trend, trunc((l - 1)^(1/3)) = 9 lagged differences) and its
#               10% point, interpolated in the table of that function; Tables 2.8 to 2.10: no constant, the lags are tried
suppressPackageStartupMessages(library(urca))
series <- function(phi, l, start) {
  if (start == "zero") c(0, as.numeric(stats::filter(rnorm(l - 1), phi, "recursive"))) else as.numeric(stats::filter(rnorm(l), phi, "recursive"))
}
joh <- function(x, k) { n <- length(x); suppressWarnings(ca.jo(cbind(a = x[(k + 1):n], b = x[1:(n - k)]), type = "eigen", ecdet = "none", K = 2)) }
adf <- function(x, p, type) {
  d <- diff(x); t <- (p + 1):length(d); X <- cbind(x[t])
  if (type == "ct") X <- cbind(X, 1, t)
  if (p > 0) X <- cbind(X, sapply(seq_len(p), function(i) d[t - i]))
  f <- summary(lm(d[t] ~ X - 1))$coefficients
  f[1, 3]
}
total <- c(0, 0)
report <- function(name, phi, printed, here, digits) {
  ok <- abs(printed - round(here, digits)) < 10^-(digits + 3)
  total <<- total + c(sum(ok), length(ok))
  cat(sprintf("%s  phi %6.3f  %2d of %2d equal", name, phi, sum(ok), length(ok)),
      if (!all(ok)) paste0("   printed / here: ", paste(sprintf("%s / %s", format(printed[!ok]), format(round(here[!ok], digits))), collapse = ",  ")), "\n", sep = "")
}
q <- c(0.9, 0.95, 0.99)

cat("Tables 2.1 and 2.2: means and standard deviations of the eigenvalues; seed 1234, l = 1000, m = 100, start: first draw\n")
phi <- c(0, .25, .5, .75, 1, 1.01)
T21 <- rbind(c(.343,.326,.018,.016), c(.343,.233,.014,.017), c(.377,.153,.016,.013), c(.436,.090,.018,.010), c(.501,.003,.016,.002), c(.696,.183,.008,.012))
T22 <- rbind(c(.344,.325,.017,.018), c(.283,.266,.015,.016), c(.210,.195,.013,.013), c(.121,.108,.010,.010), c(.036,.003,.006,.002), c(.510,.019,.021,.004))
for (k in c(3, 30)) for (j in 1:6) {
  set.seed(1234)
  M <- t(replicate(100, joh(series(phi[j], 1000, "first draw"), k)@lambda[1:2]))
  report(if (k == 3) "2.1" else "2.2", phi[j], (if (k == 3) T21 else T22)[j, ], c(colMeans(M), apply(M, 2, sd)), 3)
}

cat("\nTables 2.5, 2.6, 2.7: quantiles 0.90, 0.95, 0.99 for r = 0 and r <= 1; seed 12345, m = 1000, start: zero\n")
phi <- c(1.009, 1.008, 1.005, 1.004, 1.003, 1.002, 1.001, 1, .99, .97, .95, .9, .5, 0)
T25 <- matrix(scan(quiet = TRUE, text = "1199.76 1203.59 1213.79 222.54 227.87 240.45 1198.59 1202.45 1211.22 222.20 227.59 239.97 1160.58 1170.60 1181.11 206.13 215.38 229.24
 1033.03 1063.55 1103.57 170.28 181.39 202.71 780.70 812.66 874.07 66.58 86.60 112.84 734.70 744.67 767.12 7.28 10.02 16.68 732.50 743.67 766.19 5.72 7.14 10.24
 732.68 743.40 766.53 6.55 8.24 12.08 729.39 739.11 762.40 11.58 13.06 16.29 719.11 729.60 753.43 22.34 24.23 28.65 708.21 718.77 744.23 32.53 34.41 39.67
 682.48 693.15 719.65 54.85 58.46 63.91 502.79 511.58 529.99 186.71 193.20 208.26 460.19 475.81 496.30 422.25 432.01 446.87"), 14, byrow = TRUE)
T26 <- matrix(scan(quiet = TRUE, text = "737.49 750.01 785.66 24.38 26.23 29.57 736.11 749.59 785.89 24.30 26.19 29.44 670.24 696.67 732.75 23.72 25.17 29.05
 497.37 548.23 607.40 22.80 24.37 28.36 156.88 194.11 287.18 19.09 21.44 25.64 46.33 50.82 64.18 6.93 9.00 14.39 42.91 46.53 53.26 5.85 7.43 9.96
 43.13 46.18 53.35 6.61 8.18 13.07 38.30 40.68 44.92 11.19 13.01 17.68 36.64 38.95 42.65 21.14 23.34 28.59 42.74 44.97 49.86 31.60 34.07 39.16
 67.30 70.27 77.06 57.34 60.57 65.43 252.49 261.09 275.52 232.89 239.45 252.53 443.51 453.11 467.62 414.72 424.12 442.51"), 14, byrow = TRUE)
T27 <- matrix(scan(quiet = TRUE, text = "79.71 84.78 95.35 6.08 7.71 11.50 79.82 84.77 95.24 6.35 7.64 11.56 79.88 84.74 95.52 6.45 8.59 11.66
 79.89 84.73 95.54 6.46 8.59 11.83 79.89 84.73 95.56 6.65 8.70 12.31 79.90 84.72 95.57 6.90 8.91 12.14 79.91 84.82 95.58 7.03 8.71 12.34
 79.90 84.80 95.58 7.00 8.64 12.04 79.76 84.72 95.31 7.09 8.65 12.39 79.18 84.13 94.51 7.51 8.97 12.79 78.53 83.28 93.43 8.29 9.92 13.22
 76.18 80.63 91.30 10.41 12.14 15.64 57.57 61.98 72.54 25.27 27.73 34.52 58.85 64.15 78.75 45.52 48.19 55.34"), 14, byrow = TRUE)
for (s in list(list("2.5", T25, 1000, 3), list("2.6", T26, 1000, 30), list("2.7", T27, 100, 3))) for (j in 1:14) {
  set.seed(12345)
  S <- t(replicate(1000, rev(joh(series(phi[j], s[[3]], "zero"), s[[4]])@teststat)))
  report(s[[1]], phi[j], s[[2]][j, ], c(quantile(S[, 1], q), quantile(S[, 2], q)), 2)
}

cat("\nTables 2.8, 2.9, 2.10: proportions of failures to reject at 1%, 5%, 10%; seed 12345, l = 1000, m = 1000, start: first draw\n")
phi <- c(1.01, 1.005, 1, .99, .98, .97, .96, .95, .9, 0)
LAG <- cbind(c(0,.054,.983,.904,.553,.142,.016,0,0,0), c(0,.042,.948,.670,.195,.014,0,0,0,0), c(0,.040,.899,.491,.061,.003,0,0,0,0))
ADF <- cbind(c(1,.999,.988,.685,.100,.003,0,0,0,0), c(1,.999,.946,.262,.004,0,0,0,0,0), c(1,.995,.899,.075,.001,0,0,0,0,0))
hit <- c(0, 0, 0, 0)
for (j in 1:10) {
  set.seed(12345)
  S <- t(replicate(1000, { x <- series(phi[j], 1000, "first draw"); c(joh(x, 3)@teststat[1], sapply(c(0, 1, 9), function(p) adf(x, p, "n"))) }))
  report("2.8-2.10 lagged", phi[j], LAG[j, ], sapply(c(11.65, 8.18, 6.50), function(v) mean(S[, 1] <= v)), 3)
  for (i in 1:3) hit[i] <- hit[i] + sum(abs(ADF[j, ] - round(sapply(c(-2.58, -1.95, -1.62), function(v) mean(S[, 1 + i] > v)), 3)) < 1e-6)
}
cat("2.8-2.10 ADF without constant, equal cells of 30 with 0, 1, 9 lagged differences:", hit[1:3], "\n")

cat("\nTable 2.12: proportions of failures to reject at 10%; seed 12345, l = 1000, m = 5000, start: first draw\n")
T212 <- rbind(c(1,.0040,1,.0652,.0008), c(.9974,.0466,.9968,.9968,.0728), c(.9022,.8894,.8970,.8968,.8968), c(.6998,.5064,.5082,.5108,.5082),
              c(.2862,.0612,.0570,.0662,.0570), c(.0636,.0030,.0020,.0036,.0020), c(.0078,0,0,0,0), c(.0080,0,0,0,0), rep(0, 5), rep(0, 5))
c10 <- -approx(c(25, 50, 100, 250, 500, 1e5), c(3.24, 3.18, 3.15, 3.13, 3.13, 3.12), 999)$y
cat("columns: ADF (10% point ", round(c10, 5), "), lagged-series (6.50), ERS P-test (6.89), ERS DF-GLS (-2.57), Algorithm 1 (cutoff 20.09299)\n", sep = "")
for (j in 1:10) {
  set.seed(12345)
  S <- t(replicate(5000, { x <- series(phi[j], 1000, "first draw")
    c(adf(x, 9, "ct"), joh(x, 3)@teststat[1], ur.ers(x, type = "P-test", model = "trend")@teststat, ur.ers(x, type = "DF-GLS", model = "trend")@teststat) }))
  here <- c(mean(S[, 1] > c10), mean(S[, 2] <= 6.50), mean(S[, 3] > 6.89), mean(S[, 4] > -2.57), mean(S[, 3] > 6.89 & S[, 2] < 20.09299))
  report("2.12", phi[j], T212[j, ], here, 4)
  cat(sprintf("  ROW212 %.3f %s\n", phi[j], paste(sprintf("%.4f", here), collapse = " ")))
}
cat(sprintf("\nall printed numbers compared (without the ADF columns of Tables 2.8 to 2.10): %d of %d equal\n%s, urca %s\n", total[1], total[2], R.version.string, packageVersion("urca")))
