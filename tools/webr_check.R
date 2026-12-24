for (f in c("R/tables.R", "R/tables_ers.R", "R/lagrank.R", "R/extras.R", "R/hybrid.R")) source(f)
.lagrank_test_data <- "inst/extdata"
source("tests/test-lagrank.R"); source("tests/test-extras.R"); source("tests/test-hybrid.R")
for (f in list.files("man", full.names = TRUE)) {
  res <- tools::checkRd(f); cat(f, if (length(res)) paste(res, collapse = "; ") else "Rd ok", "\n")
  ex <- tempfile(fileext = ".R"); tools::Rd2ex(f, ex); if (file.exists(ex)) invisible(capture.output(source(ex, echo = FALSE)))
}
cat("examples ran\n")
