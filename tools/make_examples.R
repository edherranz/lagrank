# Writes the two session transcripts shown in the package guide.
# Usage, from the repository root with lagrank installed:  Rscript tools/make_examples.R
library(lagrank)
transcript <- function(code, file) {
  src <- tempfile(fileext = ".R")
  writeLines(code, src)
  out <- capture.output(source(src, echo = TRUE, max.deparse.length = Inf, spaced = FALSE,
                               prompt.echo = "> ", continue.echo = "+ ", width.cutoff = 100))
  writeLines(out[nzchar(out) | c(TRUE, head(nzchar(out), -1))], file)     # drop doubled blank lines
}
options(width = 100)
transcript(c(
  'S <- read.csv(system.file("extdata", "series.csv", package = "lagrank"))',
  'lagged_series_test(S$rw)',
  'lagged_series_test(S$ex)$direction',
  'unlist(lagged_series_test(S$rw, k = 3, p = "max")$adf.identity)',
  'lagged_series_test(S$rw[1:60], pvalue = "simulate", nsim = 999, seed = 1)$p.value',
  'partner_test(S$rw, ma_weights(5), p = 1)$p.value',
  'first_eigenvalue_test(S$rwar, nsim = 500, seed = 1)',
  'rolling_lagged_test(S$ex, window = 80, step = 20)',
  'stacked_rank_test(cbind(S$rw, S$rw2))',
  'joint_unit_root_test(as.matrix(S[, c("rw", "rw2", "ex")]), nsim = 499, seed = 1)',
  'W <- cbind(a = S$rw, b = S$rw + S$ar, c = S$rw2)        # b - a is stationary',
  'joint_unit_root_test(W, nsim = 499, seed = 1)$p.value',
  'joint_unit_root_test(W, nsim = 499, seed = 1, rank = 1)',
  'joint_unit_root_test(as.matrix(S[, c("rw", "rw2", "ex")]), nsim = 499, seed = 1, weights = c(vector = 0, lower = 0))$series'),
  "docs/example_output.txt")
transcript(c(
  'S <- read.csv(system.file("extdata", "series.csv", package = "lagrank"))',
  'ers_lagged_test(S$rw)',
  'ers_lagged_test(S$ex)',
  'ers_lagged_test(S$ex, rule = "thesis", det = "trend", det_lagged = "const")',
  'ers_lagged_test(S$rw[1:60], pvalue = "simulate", nsim = 999, seed = 1)',
  'ers_test(S$ar, type = "dfgls", det = "trend")',
  'round(unlist(signed_root(S$ex, k = 3, p = 2)[c("statistic", "adf.t", "root")]), 4)'),
  "docs/example_output_ers.txt")
