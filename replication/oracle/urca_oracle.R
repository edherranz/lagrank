# Runs urca's own ur.ers() (sourced from the CRAN sources, GPL >= 2) as a numerical oracle.
suppressMessages(library(methods))
source("urca_src/R/All-classes.R")
source("urca_src/R/ur-ers.R")
S <- read.csv("series.csv")
S$trended <- S$ar + 0.2 * seq_len(nrow(S))          # stationary around a pronounced linear trend
S$rwdrift <- S$rw + 0.3 * seq_len(nrow(S))          # random walk with drift
out <- NULL
for (nm in names(S)) for (ty in c("DF-GLS", "P-test")) for (mo in c("constant", "trend")) for (lm in c(0, 1, 4)) {
  r <- ur.ers(S[[nm]], type = ty, model = mo, lag.max = lm)
  out <- rbind(out, data.frame(series = nm, type = ty, model = mo, lagmax = lm, lag = r@lag,
                               stat = sprintf("%.15g", r@teststat)))
}
write.csv(out, "urca_ers.csv", row.names = FALSE, quote = FALSE)
cat("rows:", nrow(out), "\n")
