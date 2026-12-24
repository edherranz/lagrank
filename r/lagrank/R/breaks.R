# Unit-root tests when the trend may break, and a test against threshold (SETAR) reversion.
#
# break_test() is the recommended test: Lee and Strazicich's (2003, 2013) LM statistic at a break
# date estimated from the differences (under the unit-root null), with p-values from a sign-flip
# (wild) bootstrap of the fitted null model. Choosing the date by the significance of the break terms
# is in Narayan and Popp (2010); wild bootstrap break tests are in Cavaliere, Harvey, Leybourne and
# Taylor (2011). The combination is checked by simulation; no theorem for it is claimed.
# The other functions are Zivot and Andrews (1992) and the procedures of Herranz (2016) and
# Herranz, Gentle and Wang (2017), with their critical values.
# A break date is the position (from 1) of the first observation after the break.

.za_critical <- list(level = c("1%" = -5.34, "5%" = -4.80, "10%" = -4.58), trend = c("1%" = -4.93, "5%" = -4.42, "10%" = -4.11),
                     both = c("1%" = -5.57, "5%" = -5.08, "10%" = -4.82))
.hbpza_critical <- list(c("1%" = -4.95, "5%" = -4.45, "10%" = -4.21), c("1%" = -5.80, "5%" = -4.49, "10%" = -4.21),
                        c("1%" = -5.87, "5%" = -4.55, "10%" = -4.24))

.pivot_tol <- 1e-12       # a column whose squared norm falls below this share after the projections counts as explained

# Cholesky factor of a cross-product matrix in units of the squared norms `raw` before any projection. Its squared
# diagonal is the share of each column that the columns before it leave. NULL if a share is below the tolerance.
.pivots <- function(G, raw) {
  if (any(!is.finite(raw)) || any(raw <= 0)) return(NULL)
  s <- sqrt(raw)
  U <- tryCatch(chol(G / tcrossprod(s)), error = function(e) NULL)
  if (is.null(U) || any(diag(U)^2 <= .pivot_tol)) NULL else U
}

# d: differences (rows x series); rows: candidate rows. Row that holds the break best under the null;
# NA if the residual covariance is singular at some candidate row.
.bk_null_date <- function(d, model, rows) {
  m <- nrow(d)
  d <- sweep(d, 2, colMeans(d))                              # every fit has the means, so this changes only the rounding error
  n <- ncol(d)
  if (n == 1) {
    v <- d[, 1]
    s <- cumsum(v)
    tot <- sum(v^2)
    crit <- if (model == "both") tot - v[rows]^2 - s[rows - 1]^2 / (rows - 1) - (s[m] - s[rows])^2 / (m - rows) else
      tot - v[rows]^2 - (s[m] - v[rows])^2 / (m - 1)
    if (min(crit) <= .pivot_tol * tot) return(NA)
  } else {
    S <- apply(d, 2, cumsum)
    tot <- crossprod(d)
    crit <- vapply(rows, function(b) {
      V <- tot - tcrossprod(d[b, ])
      V <- if (model == "both") V - tcrossprod(S[b - 1, ]) / (b - 1) - tcrossprod(S[m, ] - S[b, ]) / (m - b) else
        V - tcrossprod(S[m, ] - d[b, ]) / (m - 1)
      U <- .pivots(V, diag(tot))
      if (is.null(U)) NA_real_ else 2 * sum(log(diag(U)))
    }, numeric(1))
    if (anyNA(crit)) return(NA)
  }
  rows[.first_min(crit, if (n == 1) 0 else 1)]
}

.bk_groups <- function(rows, b, model) {
  g <- if (model == "both") list(which(rows < b), which(rows > b)) else list(which(rows != b))
  g[lengths(g) > 0]
}

.bk_null_mean <- function(d, b, model) {
  mu <- d
  for (g in .bk_groups(seq_len(nrow(d)), b, model)) mu[g, ] <- rep(colMeans(d[g, , drop = FALSE]), each = length(g))
  mu
}

.bk_lm <- function(u, b, model, lags) {
  m <- nrow(u)
  n <- ncol(u)
  S <- apply(u, 2, cumsum) - u
  r <- (lags + 1):m
  X <- matrix(0, length(r), 0)                              # columns: lagged differences, lagged level, response
  for (i in seq_len(lags)) X <- cbind(X, u[r - i, , drop = FALSE])
  X <- cbind(X, S[r, , drop = FALSE], u[r, , drop = FALSE])
  raw <- colSums(X[r != b, , drop = FALSE]^2)
  for (g in .bk_groups(r, b, model)) X[g, ] <- X[g, ] - rep(colMeans(X[g, , drop = FALSE]), each = length(g))
  X <- X[r != b, , drop = FALSE]
  N <- m - lags - 1
  G <- crossprod(X)
  q <- lags * n
  U <- .pivots(G, raw)
  if (is.null(U)) return(NaN)                               # undefined, and reported as such by the caller
  if (n == 1) return(U[q + 1, q + 2] / U[q + 2, q + 2] * sqrt(N - (if (model == "both") 2 else 1) - 1 - lags))
  k <- c(seq_len(q), q + n + seq_len(n), q + seq_len(n))     # the response before the levels
  V <- .pivots(G[k, k], raw[k])
  if (is.null(V)) return(NaN)
  2 * N * (sum(log(diag(V)[q + seq_len(n)])) - sum(log(diag(U)[q + n + seq_len(n)])))
}

# Least squares of u on its own lags; ok = FALSE when the lags or the residuals have lost rank.
.bk_ar <- function(u, lags, first = lags) {
  m <- nrow(u)
  y <- u[(first + 1):m, , drop = FALSE]
  if (lags == 0) return(list(A = matrix(0, 0, ncol(u)), e = y, ok = !is.null(.pivots(crossprod(y), colSums(y^2)))))
  Z <- do.call(cbind, lapply(seq_len(lags), function(i) u[(first + 1 - i):(m - i), , drop = FALSE]))
  X <- cbind(Z, y)
  if (is.null(.pivots(crossprod(X), colSums(X^2)))) return(list(A = NULL, e = NULL, ok = FALSE))
  A <- solve(crossprod(Z), crossprod(Z, y))
  list(A = A, e = y - Z %*% A, ok = TRUE)
}

# Order by BIC or AIC on common rows; NA when some order cannot be fitted.
.bk_select <- function(u, pmax, rule) {
  n <- ncol(u)
  crit <- vapply(0:pmax, function(p) {
    a <- .bk_ar(u, p, pmax)
    if (!a$ok) return(NA_real_)
    N <- nrow(a$e)
    as.numeric(determinant(crossprod(a$e) / N, logarithm = TRUE)$modulus) + (if (rule == "bic") log(N) else 2) / N * n * n * p
  }, numeric(1))
  if (anyNA(crit)) NA else which.min(crit) - 1
}

.bk_stat <- function(d, model, lags, date, rows) {
  # lags: a number, or list(rule, largest order) when the order is chosen anew on every path
  at <- function(b) {
    u <- d - .bk_null_mean(d, b, model)
    q <- if (is.list(lags)) .bk_select(u, lags[[2]], lags[[1]]) else lags
    if (is.na(q)) NaN else .bk_lm(u, b, model, q)
  }
  if (identical(date, "min")) {
    s <- vapply(rows, at, numeric(1))
    return(if (anyNA(s)) c(NaN, NA) else c(min(s), rows[.first_min(s, 1)]))
  }
  b <- if (is.null(date)) .bk_null_date(d, model, rows) else date
  if (is.na(b)) c(NaN, NA) else c(at(b), b)
}

# Standard deviations of the differences; an error if they are constant or lost to rounding.
.bk_scale <- function(d, Y) {
  d <- as.matrix(d)
  top <- .rms(d, "a series is constant")
  z <- sweep(d, 2, top, "/")
  s <- top * sqrt(colMeans(sweep(z, 2, colMeans(z))^2))
  if (any(s <= 1e-10 * apply(abs(d), 2, max))) stop("a series has constant differences", call. = FALSE)
  if (any(s <= 64 * .Machine$double.eps * apply(abs(as.matrix(Y)), 2, max)))
    stop("the level of a series is so large that its differences are lost to rounding; subtract a constant first", call. = FALSE)
  s
}

break_test <- function(Y, model = c("both", "level"), lags = "aic", date = "null", trim = 0.15, nsim = 499, level = 0.05,
                       seed = NULL, signs = NULL) {
  dname <- paste(deparse(substitute(Y)), collapse = "")
  model <- match.arg(model)
  if (is.data.frame(Y)) Y <- as.matrix(Y)
  if (is.null(dim(Y))) Y <- matrix(Y, ncol = 1)
  if (length(dim(Y)) != 2 || !is.numeric(Y) || ncol(Y) < 1 || any(!is.finite(Y)))
    stop("Y must be a series or a numeric matrix (observations x series) without missing values", call. = FALSE)
  level <- .check_level(level)
  if (!is.numeric(trim) || length(trim) != 1 || is.na(trim) || trim < 0.02 || trim >= 0.5) stop("trim must be at least 0.02 and below 0.5", call. = FALSE)
  Tn <- nrow(Y)
  n <- ncol(Y)
  most <- function(L) floor(8 * (L / 100)^0.25) %/% (if (n == 1) 1 else 2)
  pmax <- most(Tn)
  if (is.character(lags)) {
    if (length(lags) != 1 || !lags %in% c("aic", "bic")) stop('lags must be a number, "aic" or "bic"', call. = FALSE)
  } else {
    lags <- pmax <- .as_int(lags, "lags", 0)
  }
  dates <- function(L) seq(ceiling(trim * L - 1e-9), length.out = max(0, ceiling((1 - trim) * L - 1e-9) - ceiling(trim * L - 1e-9)))
  short <- function(L) {
    r <- dates(L)
    q <- if (is.character(lags)) most(L) else lags
    L < 30 || length(r) < 3 || r[1] <= q + 3 || L < (n + 1) * (q + 3) * 3
  }
  rows <- dates(Tn)
  if (short(Tn)) {
    need <- Tn + 1
    while (need < 20000 && short(need)) need <- need + 1
    stop("series too short for these settings: ", Tn, " observations", if (need < 20000) paste0(", need at least ", need),
         if (is.character(lags)) " with the lag selection; fixed lags, such as lags = 1, need fewer", call. = FALSE)
  }
  if (Tn < 100) .cal_warning(paste0("length ", Tn, ": the test was checked by simulation from length 100 on"))
  d <- diff(Y)
  dimnames(d) <- NULL
  sds <- .bk_scale(d, Y)
  d <- sweep(sweep(d, 2, d[1, ], "-"), 2, sds, "/")          # every fit has the means: a drift changes only the rounding error
  if (is.character(date)) {
    if (length(date) != 1 || !date %in% c("null", "min") || (date == "min" && n > 1))
      stop('date must be "null", "min" (one series only) or the position of the first observation after the break', call. = FALSE)
    rule <- date
    row <- if (date == "min") "min" else NULL
  } else {
    row <- .as_int(date, "date", pmax + 5)
    if (row > Tn - 3) stop("date is too close to the end of the sample", call. = FALSE)
    row <- row - 1
    rule <- "known"
  }
  b0 <- if (rule == "known") row else .bk_null_date(d, model, rows)
  if (is.na(b0)) .stop_singular("the differences of the series are linearly dependent, or fit a broken trend exactly at one of the dates")
  mu <- .bk_null_mean(d, b0, model)
  u <- d - mu
  su <- sqrt(colMeans(sweep(u, 2, colMeans(u))^2))
  if (any(su <= 1e-9)) .stop_singular("a series is a broken trend without noise: nothing is left to test")
  if (n > 1 && min(svd(sweep(u, 2, su, "/"), nu = 0, nv = 0)$d) <= 1e-7 * sqrt(nrow(u)))
    .stop_singular("the differences of the series are linearly dependent")
  p <- if (is.character(lags)) .bk_select(u, pmax, lags) else lags
  if (is.na(p)) .stop_singular("the lagged differences are collinear, or explain the differences completely")
  m <- Tn - 1
  if (is.null(signs)) {
    nsim <- .as_int(nsim, "nsim", 1)
    signs <- .with_seed(seed, matrix(sample(c(-1, 1), nsim * m, replace = TRUE), nsim, m))
  } else {
    signs <- .check_signs(signs, m)
    nsim <- nrow(signs)
  }
  if ((nsim + 1) * level < 1) stop(nsim, " paths cannot resolve level ", format(level), call. = FALSE)
  s <- .bk_stat(d, model, p, row, rows)
  ar <- .bk_ar(u, p)
  if (!is.finite(s[1]) || !ar$ok) .stop_singular("a regression is singular, or fits exactly, on the data; the statistic is not defined")
  note <- ""
  if (p > 0) {
    C <- matrix(0, n * p, n * p)
    C[seq_len(n), ] <- t(ar$A)
    if (p > 1) C[cbind(n + seq_len(n * (p - 1)), seq_len(n * (p - 1)))] <- 1
    if (max(Mod(eigen(C, only.values = TRUE)$values)) > 1 + .explosive_tol) {
      note <- "the autoregression fitted to the differences is not stationary, so there are no valid bootstrap paths (is the series integrated of order two?)"
      .cal_warning(paste0("inconclusive: ", note))
    }
  }
  e <- rbind(u[seq_len(p), , drop = FALSE], ar$e)
  e[b0, ] <- 0                                              # the impulse absorbs the whole deviation at the break, as in the fit
  again <- if (is.character(lags) && rule != "min") list(lags, pmax) else p
  ref <- if (nzchar(note)) NA_real_ else vapply(seq_len(nsim), function(j) {
    v <- signs[j, ] * e
    if (p > 0) {
      if (n == 1) {
        run <- function(v, from, to) {
          if (from <= to) v[from:to] <- stats::filter(v[from:to], ar$A[, 1], "recursive", init = v[from - seq_len(p)])
          v
        }
        v <- v[, 1]
        if (b0 > p) {                                       # the state is zero at the break and the recursion goes on from there
          v <- run(v, p + 1, b0 - 1)
          v <- run(v, b0 + 1, m)
        } else {
          v <- run(v, p + 1, m)
        }
        v <- matrix(v, ncol = 1)
      } else {
        for (tt in (p + 1):m) if (tt != b0) v[tt, ] <- v[tt, ] + as.numeric(t(v[tt - seq_len(p), , drop = FALSE])) %*% ar$A
      }
    }
    .bk_stat(mu + v, model, again, row, rows)[1]
  }, numeric(1))
  if (!nzchar(note) && !all(is.finite(ref)))
    .stop_singular("a regression is singular on ", sum(!is.finite(ref)), " of the ", nsim, " bootstrap paths; no p-value can be given")
  tied <- if (nzchar(note)) NA_real_ else .snap(c(s[1], ref))      # values that differ by rounding count as ties
  lo <- mean(tied <= tied[1])
  up <- mean(tied >= tied[1])
  b <- s[2]
  mb <- .bk_null_mean(d, b, model)
  nu <- m - p - 1 - (if (model == "both") 3 else 2) - p
  names <- if (is.null(colnames(Y))) as.character(seq_len(n)) else colnames(Y)
  out <- list(statistic = s[1], p.value = if (n == 1) lo else up, p.value.upper = if (n == 1) up else NA_real_, level = level,
              break.date = b + 1, model = model, date.rule = rule, lags = p, n = n, length = Tn, nsim = nsim,
              lr = if (n == 1) (m - p - 1) * log1p(s[1]^2 / nu) else s[1],
              level.shift = setNames((d[b, ] - mb[m, ]) * sds, names), slope.change = setNames((mb[m, ] - mb[1, ]) * sds, names),
              series.stats = setNames(vapply(seq_len(n), function(j) {
                dj <- d[, j, drop = FALSE]
                .bk_lm(dj - .bk_null_mean(dj, b, model), b, model, p)
              }, numeric(1)), names), data.name = dname, note = note)
  out$reject <- out$p.value <= level                        # NA when the test is inconclusive
  class(out) <- "lagrank_break"
  out
}

print.lagrank_break <- function(x, ...) {
  f <- function(v) formatC(v, digits = 4, format = "f")
  cat("Break-robust unit-root test. Null: ", if (x$n == 1) "unit root" else paste(x$n, "random walks without cointegration"),
      ", with a break in ", if (x$model == "both") "level and slope" else "level", " allowed\n", sep = "")
  cat("data: ", x$data.name, "; series: ", x$n, ", observations: ", x$length, ", lagged differences: ", x$lags, "\n", sep = "")
  cat("first observation after the break: ", x$break.date, ", ",
      c(null = "estimated under the null", min = "least favourable to the null (Lee-Strazicich)", known = "given")[[x$date.rule]], "\n", sep = "")
  cat(if (x$n == 1) "LM t-ratio" else "trace statistic", " = ", f(x$statistic), sep = "")
  if (is.na(x$p.value)) {
    cat("\ninconclusive: ", x$note, "\n", sep = "")
    return(invisible(x))
  }
  cat(", p-value = ", format(signif(x$p.value, 4)), " (", x$nsim, " sign-flip bootstrap paths)\n", sep = "")
  if (x$n == 1) cat("p-value in the upper tail (explosive side) = ", format(signif(x$p.value.upper, 4)), "\n", sep = "")
  cat("decision at level ", format(x$level), ": ", if (x$reject) "rejected" else "not rejected", "\n", sep = "")
  invisible(x)
}

.level_key <- function(level) {
  i <- match(TRUE, abs(.check_level(level) - c(0.01, 0.05, 0.10)) < 1e-12)
  if (is.na(i)) stop("published critical values exist for levels 0.01, 0.05 and 0.10", call. = FALSE)
  i
}

.za <- function(x, model, lags) {
  Tn <- length(x)
  .bk_scale(diff(x), x)
  # every model has a constant and a trend: a level and a drift are removed first, so that the limits below do not depend on them
  x <- qr.resid(qr(cbind(1, seq_len(Tn) / Tn)), x - x[1])
  x <- x / .rms(diff(x))
  dx <- diff(x)
  t <- (lags + 1):(Tn - 1)                                   # counted from 0, as the formulas below
  base <- cbind(rep(1, length(t)), t / Tn)
  for (i in seq_len(lags)) base <- cbind(base, dx[t - i])
  q <- .qr_checked(base, "Zivot-Andrews regression")$qr
  y <- qr.resid(q, dx[t])
  lev <- qr.resid(q, x[t])
  # a ramp from lags + 2 on is a straight line on the retained rows, so models with a slope start one later
  tb <- (lags + (if (model == "level") 2 else 3)):(Tn - 3)
  raw <- list()
  if (model != "trend") raw$DU <- outer(t, tb, function(a, b) as.numeric(a >= b))
  if (model != "level") raw$DT <- outer(t, tb, function(a, b) pmax(a - b + 1, 0) / Tn)
  A <- lapply(raw, function(a) qr.resid(q, a))
  full <- rep(TRUE, length(tb))
  syy <- sum(y^2)
  sxy <- sum(y * lev)
  sxx <- sum(lev^2)
  for (j in seq_along(A)) {
    a <- A[[j]]
    if (j == 2) a <- a - sweep(A[[1]], 2, colSums(a * A[[1]]) / colSums(A[[1]]^2), "*")
    g <- colSums(a^2)
    ok <- g > .pivot_tol * colSums(raw[[j]]^2)                   # break term independent of trend, lags and the other term
    full <- full & ok
    g[!ok] <- 1
    ay <- colSums(a * y)
    al <- colSums(a * lev)
    syy <- syy - ay^2 / g
    sxy <- sxy - ay * al / g
    sxx <- sxx - al^2 / g
  }
  y0 <- sum(dx[t]^2)                                        # sizes before any projection
  x0 <- sum(x[t]^2)
  if (sum(y^2) <= .pivot_tol * y0 || sum(lev^2) <= .pivot_tol * x0)
    .stop_singular("nothing is left of the series after the trend and the lagged differences: no test is possible")
  rss <- syy - sxy^2 / sxx
  full <- full & sxx > .pivot_tol * x0                      # and the lagged level independent of them all
  if (!any(full)) .stop_singular("no candidate break date gives a full-rank regression")
  keep <- which(full)
  tb <- tb[full]
  sxy <- sxy[full]
  sxx <- sxx[full]
  rss <- rss[full]
  for (h in which(rss < 1e-8 * y0 | sxx < 1e-8 * x0)) {     # differences of nearly equal sums: fit these dates again
    D <- qr(cbind(base, do.call(cbind, lapply(raw, function(a) a[, keep[h]]))), tol = 1e-12)
    lv <- qr.resid(D, x[t])
    ry <- qr.resid(D, dx[t])
    sxy[h] <- sum(lv * ry)
    sxx[h] <- sum(lv^2)
    # not above the limit: the fast sum had only rounding error left, and the date is dropped below
    if (sxx[h] > .pivot_tol * x0) rss[h] <- sum((ry - lv * (sxy[h] / sxx[h]))^2)
  }
  kept <- sxx > .pivot_tol * x0
  if (!any(kept)) .stop_singular("no candidate break date gives a full-rank regression")
  tb <- tb[kept]
  sxy <- sxy[kept]
  sxx <- sxx[kept]
  rss <- rss[kept]
  if (!all(is.finite(rss)) || min(rss) <= .pivot_tol * y0) .stop_singular("a broken trend fits the series exactly at one of the dates: no test is possible")
  st <- sxy / sqrt(rss / (length(t) - ncol(base) - length(A) - 1) * sxx)
  k <- .first_min(st, 1)
  c(st[k], tb[k] + 1)
}

.published <- function(name, stat, critical, level, breaks, details, note, dname, reject = NULL) {
  i <- .level_key(level)
  structure(list(name = name, statistic = stat, critical = critical, level = level,
                 reject = if (is.null(reject)) stat < critical[[i]] else reject, breaks = breaks, details = details, note = note,
                 data.name = dname), class = "lagrank_published")
}

print.lagrank_published <- function(x, ...) {
  cat(x$name, "\ndata: ", x$data.name, "\n", sep = "")
  cat("statistic = ", formatC(x$statistic, digits = 4, format = "f"), "; critical values ",
      paste0(names(x$critical), ": ", format(x$critical), collapse = ", "), "\n", sep = "")
  cat("break dates: ", if (length(x$breaks)) paste(x$breaks, collapse = ", ") else "none", "\n", sep = "")
  for (k in names(x$details)) cat(k, ": ", paste(format(x$details[[k]], digits = 7), collapse = ", "), "\n", sep = "")
  cat("decision at level ", format(x$level), ": ", if (x$reject) "rejected" else "not rejected", "\n", sep = "")
  if (nzchar(x$note)) cat("note: ", x$note, "\n", sep = "")
  invisible(x)
}

za_test <- function(x, model = c("both", "level", "trend"), lags = 0, level = 0.05) {
  dname <- paste(deparse(substitute(x)), collapse = "")
  model <- match.arg(model)
  x <- .as_series(x)
  lags <- .as_int(lags, "lags", 0)
  if (length(x) < 20 + 4 * lags) stop("series too short", call. = FALSE)
  .level_key(level)
  s <- .za(x, model, lags)
  .published(paste0("Zivot-Andrews test, break in ", if (model == "both") "level and slope" else model), s[1], .za_critical[[model]], level,
             s[2], list("lagged differences" = lags), "a break under the unit root also leads to rejection; use break_test if that is possible", dname)
}

za_lagged_test <- function(x, model = c("trend", "level", "both"), lags = 0, k = 3, p = 1, level = 0.05, cutoff = 20.09299) {
  dname <- paste(deparse(substitute(x)), collapse = "")
  .check_cutoff(cutoff)
  r <- za_test(x, match.arg(model), lags, level)
  lr <- as.numeric(lagged_series_test(x, k = k, p = p)$statistic)
  r$name <- "ZA-lagged-series test (Herranz 2016, Algorithm 2)"
  r$details <- list("lagged-series statistic" = lr, cutoff = cutoff)
  r$reject <- r$reject || lr >= cutoff
  r$data.name <- dname
  r
}

bai_perron <- function(x, h = 0.15, max_breaks = 5) {
  x <- .as_series(x)
  Tn <- length(x)
  m <- Tn - 1
  max_breaks <- .as_int(max_breaks, "max_breaks", 0)
  if (!is.numeric(h) || length(h) != 1 || is.na(h) || h <= 0 || h > 0.5)
    stop("h, the smallest share of the sample in a segment, must be above 0 and at most 0.5", call. = FALSE)
  w <- .as_int(floor(h * m), "minimum segment length", 5)
  .bk_scale(diff(x), x)
  x <- x / .rms(diff(x))
  x <- qr.resid(qr(cbind(1, seq_len(Tn) / Tn)), x)
  dx <- diff(x)
  x <- x / sqrt(mean((dx - mean(dx))^2))
  R <- matrix(Inf, m, m)
  for (i in seq_len(m - w + 1)) {
    k <- seq_len(m - i + 1)
    t <- (k - 1) / Tn
    a <- x[i:m] - x[i]
    z <- x[(i + 1):Tn] - x[i]
    cc <- function(u, v) cumsum(u * v) - cumsum(u) * cumsum(v) / k
    tt <- cc(t, t); ta <- cc(t, a); tz <- cc(t, z)
    v <- cc(a, a) - ta^2 / tt
    v[!(v > .pivot_tol * cumsum(a^2))] <- Inf               # lagged level constant or a straight line: only the trend is left
    zz <- cc(z, z)
    if (i == 1) tss <- zz[m]
    r <- zz - tz^2 / tt - (cc(a, z) - ta * tz / tt)^2 / v
    R[i, (i + w - 1):m] <- pmax(r[w:length(k)], 0)
  }
  Fs <- list(R[1, ])
  P <- list()
  for (k in seq_len(max_breaks)) {
    if ((k + 1) * w > m) break
    f <- rep(Inf, m)
    q <- integer(m)
    for (j in ((k + 1) * w):m) {
      cs <- (k * w):(j - w)
      v <- Fs[[k]][cs] + R[cs + 1, j]
      q[j] <- cs[.first_min(v)]
      f[j] <- min(v)
    }
    Fs[[k + 1]] <- f
    P[[k]] <- q
  }
  if (min(vapply(Fs, function(f) f[m], numeric(1))) <= .pivot_tol * tss)
    .stop_singular("a segmented trend fits the series exactly: no dates can be chosen")
  k <- which.min(vapply(seq_along(Fs), function(i) m * log(Fs[[i]][m] / m) + log(m) * 4 * i, numeric(1))) - 1
  out <- integer(0)
  j <- m
  while (k > 0) {
    j <- P[[k]][j]
    out <- c(j + 2L, out)
    k <- k - 1
  }
  as.integer(out)
}

hbpza_test <- function(x, h = 0.15, level = 0.05) {
  dname <- paste(deparse(substitute(x)), collapse = "")
  x <- .as_series(x)
  .level_key(level)
  if (length(x) < 100) stop("at least 100 observations are needed", call. = FALSE)
  br <- bai_perron(x, h)
  e <- c(1, br[seq_len(min(3, length(br)))], length(x) + 1)
  seg <- vapply(seq_len(length(e) - 1), function(i) .za(x[e[i]:(e[i + 1] - 1)], "trend", 0)[1], numeric(1))
  .published("Hybrid Bai-Perron Zivot-Andrews test (Herranz 2016)", sum(diff(e) / length(x) * seg), .hbpza_critical[[min(length(br), 2) + 1]],
             level, br, list("dates used" = br[seq_len(min(3, length(br)))], "segment statistics" = seg), "critical values depend on the size of the break; no single set is exact", dname)
}

segment_adf_test <- function(x, lags = 0, h = 0.15, level = 0.05) {
  x <- .as_series(x)
  level <- .check_level(level)
  .check_table_level(level, "use another level")
  e <- c(1, bai_perron(x, h), length(x) + 1)
  if (min(diff(e)) < .min_table_length)
    .cal_warning(paste0("the shortest segment has ", min(diff(e)), " observations: p-values below length ", .min_table_length,
                        " are those of the table for ", .min_table_length, " and only rough"))
  do.call(rbind, lapply(seq_len(length(e) - 1), function(i) {
    a <- adf_tau(x[e[i]:(e[i + 1] - 1)], lags, "trend")
    p <- .clip_p(.ers_cdf(a$t, "tau_trend", a$nobs))
    data.frame(start = e[i], end = e[i + 1] - 1, stat = a$t, p.value = p, order = if (p <= level) "I(0)" else "I(1)")
  }))
}

# Largest partial R^2 over the bands, band index, the two slopes, and whether any band could be fitted. For a
# fixed length R^2 orders fits as F does and stays bounded. A band whose regressors are not linearly
# independent on a path scores zero there; the rule is the same for the data and the copies.
.band_score <- function(x, qs) {
  d <- diff(x)
  z <- x[-length(x)]
  y <- d - mean(d)
  syy <- sum(y^2)
  span <- sum((z - mean(z))^2)
  lo <- quantile(z, qs, names = FALSE)
  hi <- quantile(z, 1 - qs, names = FALSE)
  best <- c(0, 1, 0, 0, 0)
  if (syy <= 1e-10 * sum(d^2)) return(best)
  for (i in seq_along(qs)) {
    a <- pmin(z - lo[i], 0)
    b <- pmax(z - hi[i], 0)
    a <- a - mean(a)
    b <- b - mean(b)
    aa <- sum(a^2)
    bb <- sum(b^2)
    if (aa <= 1e-10 * span || bb <= 1e-10 * span) next
    r <- sum(a * b) / aa                                    # QR step: the part of b orthogonal to a shows the rank
    b <- b - r * a
    ee <- sum(b^2)
    if (ee <= 1e-10 * bb) next
    ay <- sum(a * y)
    by <- sum(b * y)
    b2 <- by / ee
    b1 <- ay / aa - r * b2
    r2 <- min((ay^2 / aa + by^2 / ee) / syy, 1)
    if (r2 > best[1] || best[5] == 0) best <- c(r2, i, b1, b2, 1)
  }
  best
}

threshold_test <- function(x, quantiles = seq(10, 45, 5) / 100, nsim = 999, level = 0.05, seed = NULL, signs = NULL) {
  dname <- paste(deparse(substitute(x)), collapse = "")
  x <- .as_series(x)
  level <- .check_level(level)
  if (length(x) < 50) stop("at least 50 observations are needed", call. = FALSE)
  if (!is.numeric(quantiles) || !length(quantiles) || anyNA(quantiles) || any(quantiles <= 0.02) || any(quantiles >= 0.5)) stop("quantiles must lie between 0.02 and 0.5", call. = FALSE)
  d <- diff(x)
  if (is.null(signs)) {
    nsim <- .as_int(nsim, "nsim", 1)
    signs <- .with_seed(seed, matrix(sample(c(-1, 1), nsim * length(d), replace = TRUE), nsim, length(d)))
  } else {
    signs <- .check_signs(signs, length(d))
    nsim <- nrow(signs)
  }
  s <- d / .rms(d)
  obs <- .band_score(c(0, cumsum(s)), quantiles)
  ref <- vapply(seq_len(nsim), function(j) .band_score(c(0, cumsum(signs[j, ] * s)), quantiles)[1], numeric(1))
  p <- (1 + sum(ref >= obs[1] - 1e-10)) / (nsim + 1)
  q <- quantiles[obs[2]]
  f <- if (obs[5] == 0) NA_real_ else if (obs[1] >= 1 - 1e-12) Inf else obs[1] / 2 / ((1 - obs[1]) / (length(d) - 3))
  structure(list(statistic = f, p.value = p, reject = p <= level, level = level, band = quantile(x[-length(x)], c(q, 1 - q), names = FALSE),
                 slopes = c(below = obs[3], above = obs[4]), nsim = nsim, data.name = dname,
                 note = if (obs[5] == 0 && sqrt(mean((s - mean(s))^2)) <= 1e-5) "the differences do not vary: the sample is uninformative" else
                   if (obs[5] == 0) "too many tied levels: no band can be fitted, the sample is uninformative" else ""),
            class = "lagrank_threshold")
}

print.lagrank_threshold <- function(x, ...) {
  g <- function(v) format(signif(v, 4))
  cat("Threshold test. Null: random walk without drift; alternative: reversion outside a band\ndata: ", x$data.name, "\n", sep = "")
  cat("largest F = ", formatC(x$statistic, digits = 4, format = "f"), ", p-value = ", g(x$p.value), " (", x$nsim, " sign flips)\n", sep = "")
  cat("band at the maximum: [", g(x$band[1]), ", ", g(x$band[2]), "]; slopes below and above: ", g(x$slopes[[1]]), ", ", g(x$slopes[[2]]), "\n", sep = "")
  cat("decision at level ", format(x$level), ": ", if (x$reject) "rejected" else "not rejected", "\n", sep = "")
  if (nzchar(x$note)) cat("note: ", x$note, "\n", sep = "")
  invisible(x)
}
