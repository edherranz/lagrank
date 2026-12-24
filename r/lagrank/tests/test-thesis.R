# Replication of Herranz (2016), Tables 2.1 and 2.9, at reduced size (seeded).
# Full-size replication: replication/thesis_tables.py in the source repository.
if (!exists("lagged_series_test")) library(lagrank)
ar1 <- function(phi, L = 1000) { e <- rnorm(L); x <- numeric(L); x[1] <- e[1]; for (t in 2:L) x[t] <- phi * x[t - 1] + e[t]; x }
set.seed(2016)
t21 <- rbind(c(0, 0.343, 0.326), c(0.5, 0.377, 0.153), c(0.75, 0.436, 0.090), c(1, 0.501, 0.003), c(1.01, 0.696, 0.183))
for (i in seq_len(nrow(t21))) {
  eig <- t(replicate(40, lagged_series_test(ar1(t21[i, 1]))$eigenvalues))
  stopifnot(abs(mean(eig[, 1]) - t21[i, 2]) < 0.015, abs(mean(eig[, 2]) - t21[i, 3]) < 0.015)
}
t29 <- rbind(c(1.01, 0.000), c(1, 0.948), c(0.99, 0.670))
for (i in seq_len(nrow(t29))) {
  fail <- mean(replicate(150, lagged_series_test(ar1(t29[i, 1]))$statistic <= 8.18))
  stopifnot(abs(fail - t29[i, 2]) < 0.10)
}
cat("thesis tables reproduced\n")
