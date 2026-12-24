# Joint two-sided tests for several series.
#
# One decision at one level from three statistics on the same data: a rank statistic for the
# system, the largest signed lagged-series root among the series, and the smallest. The idea of
# joining the scalar and the vector statistics is Edward Herranz's (December 2026).
#
# Three questions can be put to joint_unit_root_test():
# 1. Are all series random walks, with no cointegration? (rank = 0.) Reference paths are common
#    sign flips of the differences: under independent, symmetric innovation vectors with no drift,
#    multiplying all series' differences at a date by the same random sign leaves the law of the
#    path unchanged, so the p-value is valid in finite samples.
# 2. Are there exactly r stationary combinations, the other trends being random walks? (rank = r;
#    also rank = 0 with null_lags >= 1.) Reference paths come from the model fitted under that
#    hypothesis, with sign-flipped residuals: the restricted wild bootstrap of Cavaliere, Rahbek
#    and Taylor (2012, 2014), with signs as multipliers and residuals not recentred, applied to
#    the three statistics together. Their theory covers the trace statistic with their own
#    multipliers; the evidence for the procedure as implemented is simulation. If the fitted model
#    has a root outside the unit circle the test is inconclusive.
# 3. Which series are responsible? Adjusted p-values for every series and each tail: single-step
#    min-p over the same reference paths (exact under sign symmetry, but a series that grows fast
#    is seldom flagged), or the tabulated Dickey-Fuller law with a Bonferroni adjustment (not
#    robust to changing variances).
# `weights` shares the level between the three departures.

.joint_parts <- c("vector", "upper", "lower")
.joint_full <- c(vector = "system statistic", upper = "largest signed root", lower = "smallest signed root")

# Statistics of one path. Any regression without full rank, or an exact fit, gives NULL: the path has no place in the
# ranking. The rule is the same for the data and the reference paths.
.joint_components <- function(Y, k, p, vector, lags, rank = 0) {
  n <- ncol(Y)
  out <- tryCatch({
    roots <- vapply(seq_len(n), function(j) .signed(.standardize(Y[, j], "const"), k, p, "const")$root, numeric(1))
    vec <- 0
    if (vector == "direct") {
      je <- johansen_eigen(Y, lags, "const")
      vec <- .neg_n_log(je$nobs, je$complement[(rank + 1):n])
    } else if (vector == "stack") {
      vec <- .stack_stats(Y, k, p)$stats[rank + 1]
    }
    c(vec, max(roots), max(-roots), roots)
  }, error = function(e) NaN)
  if (all(is.finite(out))) out else NULL
}

# Estimates under the null of rank `rank` with q lagged differences and a constant restricted to the
# stationary combinations. Ys: standardized levels.
.null_model <- function(Ys, rank, q) {
  L <- nrow(Ys)
  n <- ncol(Ys)
  dY <- diff(Ys)
  Tn <- L - 1 - q
  Z0 <- dY[(q + 1):(L - 1), , drop = FALSE]
  Z2 <- matrix(0, Tn, 0)
  for (i in seq_len(q)) Z2 <- cbind(Z2, dY[(q + 1 - i):(L - 1 - i), , drop = FALSE])
  E <- matrix(0, Tn, 0)
  beta <- matrix(0, n, 0)
  if (rank > 0) {
    Z1 <- cbind(Ys[(q + 1):(L - 1), , drop = FALSE], 1)
    if (q > 0) {
      f2 <- .qr_checked(Z2, "null model, lagged differences")
      R0 <- qr.resid(f2$qr, Z0)
      R1 <- qr.resid(f2$qr, Z1)
    } else {
      R0 <- Z0
      R1 <- Z1
    }
    f0 <- .qr_checked(R0, "null model, differences")
    f1 <- .qr_checked(R1, "null model, levels")
    V <- svd(crossprod(qr.Q(f0$qr), qr.Q(f1$qr)))$v[, seq_len(rank), drop = FALSE]
    bstar <- matrix(0, n + 1, rank)
    bstar[f1$qr$pivot, ] <- backsolve(qr.R(f1$qr), V)
    bstar <- bstar / f1$scale
    E <- Z1 %*% bstar
    beta <- bstar[seq_len(n), , drop = FALSE]
  }
  X <- cbind(E, Z2)
  root <- 0
  if (ncol(X) > 0) {
    fx <- .qr_checked(X, "null model")
    coef <- qr.coef(fx$qr, Z0) / fx$scale
    resid <- qr.resid(fx$qr, Z0)
  } else {
    coef <- matrix(0, 0, n)
    resid <- Z0
  }
  alpha <- t(coef[seq_len(rank), , drop = FALSE])
  gammas <- lapply(seq_len(q), function(i) t(coef[rank + (i - 1) * n + seq_len(n), , drop = FALSE]))
  if (ncol(X) > 0) {
    A <- list(diag(n) + alpha %*% t(beta) + (if (q > 0) gammas[[1]] else 0))
    if (q > 1) for (i in 2:q) A[[i]] <- gammas[[i]] - gammas[[i - 1]]
    if (q > 0) A[[q + 1]] <- -gammas[[q]]
    m <- n * (q + 1)
    comp <- matrix(0, m, m)
    comp[seq_len(n), ] <- do.call(cbind, A)
    if (q > 0) comp[cbind(n + seq_len(n * q), seq_len(n * q))] <- 1
    ev <- eigen(comp, only.values = TRUE)$values
    rest <- ev[order(Mod(ev - 1))][-seq_len(n - rank)]          # the n - r roots nearest one are the unit roots
    root <- if (length(rest)) max(Mod(rest)) else 0
  }
  list(alpha = alpha, beta = beta, gammas = gammas, resid = resid, root = root)
}

# Paths from the null model, started at zero, with residuals multiplied by the signs S (B x T).
.bootstrap_paths <- function(nm, S, L) {
  B <- nrow(S)
  n <- ncol(nm$resid)
  q <- length(nm$gammas)
  out <- array(0, c(B, L, n))
  Pi <- nm$beta %*% t(nm$alpha)
  G <- lapply(nm$gammas, t)
  prev <- matrix(0, B, n)
  D <- replicate(q, matrix(0, B, n), simplify = FALSE)
  for (tt in (q + 2):L) {
    j <- tt - q - 1
    d <- outer(S[, j], nm$resid[j, ])
    if (length(Pi)) d <- d + prev %*% Pi
    for (i in seq_len(q)) d <- d + D[[i]] %*% G[[i]]
    if (q > 0) D <- c(list(d), D[-q])
    prev <- prev + d
    out[, tt, ] <- prev
  }
  out
}

.joint_weights <- function(weights, vector) {
  if (is.null(weights)) {
    w <- c(1, 1, 1)
  } else if (!is.null(names(weights))) {
    if (!all(names(weights) %in% .joint_parts)) stop("weights: the names must be among ", paste(.joint_parts, collapse = ", "), call. = FALSE)
    w <- c(1, 1, 1)
    w[match(names(weights), .joint_parts)] <- as.numeric(weights)
  } else {
    w <- as.numeric(weights)
    if (length(w) != 3) stop("weights must have three entries: system statistic, upper tail, lower tail", call. = FALSE)
  }
  if (any(!is.finite(w)) || any(w < 0)) stop("weights must be finite and not negative", call. = FALSE)
  if (vector == "none") w[1] <- 0
  if (!any(w > 0)) stop("at least one departure must have a positive weight", call. = FALSE)
  setNames(w / max(w), .joint_parts)
}

joint_unit_root_test <- function(Y, k = 3, p = 1, vector = c("direct", "stack", "none"), lags = NULL,
                                 nsim = 499, level = 0.05, seed = NULL, signs = NULL, names = NULL,
                                 rank = 0, null_lags = NULL, weights = NULL, series_pvalue = c("paths", "table")) {
  dname <- paste(deparse(substitute(Y)), collapse = "")
  vector <- match.arg(vector)
  series_pvalue <- match.arg(series_pvalue)
  if (is.data.frame(Y)) Y <- as.matrix(Y)
  if (is.null(dim(Y))) Y <- matrix(Y, ncol = 1)
  if (length(dim(Y)) != 2 || !is.numeric(Y)) stop("Y must be a numeric matrix (observations x series)", call. = FALSE)
  if (any(!is.finite(Y))) stop("Y contains missing or non-finite values", call. = FALSE)
  kp <- .check_kp(k, p)
  k <- kp$k
  p <- kp$p
  lags <- if (is.null(lags)) p else .as_int(lags, "lags", 0)
  level <- .check_level(level)
  L <- nrow(Y)
  n <- ncol(Y)
  rank <- .as_int(rank, "rank", 0)
  if (rank > max(n - 1, 0)) stop("rank must be smaller than the number of series (", n, ")", call. = FALSE)
  null_lags <- if (is.null(null_lags)) (if (rank == 0) 0 else lags) else .as_int(null_lags, "null_lags", 0)
  w <- .joint_weights(weights, vector)
  need <- max(k + p + 1 + 10 + 4 * (p + 1), 2 * (k + p) + 6, (2 * n + 2) * (max(lags, p, null_lags) + 2) + k)
  if (L < need) stop("series too short for these settings: ", L, " observations, need at least ", need, call. = FALSE)
  if (is.null(names)) names <- if (!is.null(colnames(Y))) colnames(Y) else as.character(seq_len(n))
  names <- as.character(names)
  if (length(names) != n) stop("names must have one entry per series", call. = FALSE)
  if (series_pvalue == "table") {
    if (L < .min_table_length)
      stop("tabulated single-series p-values start at length ", .min_table_length, "; this sample has ", L,
           ' observations: use series_pvalue = "paths"', call. = FALSE)
    if (L < .short_series)
      .cal_warning(paste0("tabulated single-series p-values at length ", L, " are rough: the single-series test rejects about ",
                          "6.5% of random walks at length 50 for a nominal 5%"))
  }
  # the observed path goes through the checked routines first, so that bad input stops here
  checked <- lapply(seq_len(n), function(j) .signed(.standardize(Y[, j], "const"), k, p, "const"))
  tw <- rep(unname(w[2:3]), each = n)                       # weights of the 2n single-series statistics: upper tails, lower tails
  table_p <- NULL
  # a tail is flagged when its raw p-value is at most this; the table must be able to show it
  if (series_pvalue == "table" && any(tw > 0))
    .check_table_level(level * min(tw[tw > 0]) / sum(tw), 'use series_pvalue = "paths" or a larger level')
  if (series_pvalue == "table") {
    raw <- c(vapply(checked, function(ch) .upper_pvalue(ch$root, "const", ch$nobs), numeric(1)),
             vapply(checked, function(ch) .clip_p(.ers_cdf(ch$root, "tau_const", ch$nobs)), numeric(1)))
    table_p <- ifelse(tw > 0, pmin(1, raw * sum(tw) / ifelse(tw > 0, tw, 1)), NA_real_)
  }
  series_part <- function(adj, roots) {
    series <- data.frame(series = names, root = unname(roots), p.lower = adj[n + seq_len(n)], p.upper = adj[seq_len(n)])
    fl <- rbind(data.frame(series = names, tail = "upper", p.value = series$p.upper),
                data.frame(series = names, tail = "lower", p.value = series$p.lower))
    fl <- fl[!is.na(fl$p.value) & .at_most(fl$p.value, level), , drop = FALSE]
    fl <- fl[order(fl$p.value), , drop = FALSE]
    rownames(fl) <- NULL
    list(series = series, flagged = fl)
  }
  if (vector == "direct") johansen_eigen(Y, lags, "const") else if (vector == "stack") .stack_stats(Y, k, p)
  if (is.null(signs)) {
    nsim <- .as_int(nsim, "nsim", 1)
    S <- .with_seed(seed, matrix(sample(c(-1, 1), nsim * (L - 1), replace = TRUE), nsim, L - 1))
  } else {
    S <- .check_signs(signs, L - 1)
    nsim <- nrow(S)
  }
  if ((nsim + 1) * level < 1)
    stop(nsim, " reference paths cannot resolve level ", format(level), "; use at least ", ceiling(1 / level) - 1, call. = FALSE)
  if (sum(w > 0) / (nsim + 1) > level)
    .cal_warning(paste0("with ", nsim, " reference paths and ", sum(w > 0), " statistics combined the joint p-value may be unable to reach ",
                        format(level), "; use more paths (499 or more)"))
  flips <- rank == 0 && null_lags == 0
  base <- list(level = level, vector = vector, k = k, p = p, lags = lags, n = n, length = L, nsim = nsim, names = names,
               rank = rank, null.lags = null_lags, weights = w,
               method = if (flips) "sign flips" else "restricted wild bootstrap", series.method = series_pvalue,
               data.name = dname)
  root <- 0
  if (flips) {
    dY <- diff(Y)
    dY <- sweep(dY, 2, .rms(dY), "/")
    path <- function(b) rbind(0, apply((if (b == 0) 1 else S[b, ]) * dY, 2, cumsum))
  } else {
    Ys <- sweep(sweep(Y, 2, Y[1, ], "-"), 2, .rms(diff(Y)), "/")
    Ys <- sweep(Ys, 2, colMeans(Ys), "-")
    nm <- .null_model(Ys, rank, null_lags)
    root <- nm$root
    if (root > 1 + .explosive_tol) {
      note <- paste0("the model fitted under the null has a root of modulus ", formatC(root, digits = 4, format = "f"),
                     ", outside the unit circle; there are no valid reference paths and the test is inconclusive")
      .cal_warning(note)
      C0 <- .joint_components(Ys, k, p, vector, lags, rank)
      if (is.null(C0)) C0 <- rep(NaN, 3 + n)
      roots <- setNames(C0[4:(3 + n)], names)
      out <- c(list(p.value = NA_real_, reject = NA,
                    statistics = c(vector = if (vector != "none") C0[1] else NA_real_, upper = C0[2], lower = C0[3]),
                    component.p.values = c(vector = NA_real_, upper = NA_real_, lower = NA_real_), leading = "",
                    roots = roots, series.upper = which.max(roots), series.lower = which.min(roots), null.root = root,
                    note = note),
               series_part(rep(NA_real_, 2 * n), roots), base)
      class(out) <- "lagrank_joint"
      return(out)
    }
    boot <- .bootstrap_paths(nm, S[, (ncol(S) - nrow(nm$resid) + 1):ncol(S), drop = FALSE], L)
    path <- function(b) if (b == 0) Ys else matrix(boot[b, , ], L, n)
  }
  C <- lapply(0:nsim, function(b) .joint_components(path(b), k, p, vector, lags, rank))
  bad <- vapply(C, is.null, logical(1))
  if (any(bad))
    .stop_singular("a regression is singular or fits exactly on ", if (bad[1]) "the data" else paste(sum(bad), "of the", nsim, "reference paths"),
                   "; the comparison is not defined")
  seen <- C[[1]]                                            # reported as computed; the snapped values are only for ranking
  C <- apply(do.call(rbind, C), 2, .snap)                   # values that differ by rounding count as ties, in every tail
  N <- nsim + 1
  # share of paths at least as large, the path itself included
  tail <- (N - apply(C[, 1:3, drop = FALSE], 2, rank, ties.method = "min") + 1) / N
  use <- w > 0
  score <- sweep(tail, 2, ifelse(use, w, 1), "/")
  score[, !use] <- Inf
  m <- apply(score, 1, min)
  pv <- mean(m <= m[1] + 1e-12)
  cp <- setNames(vapply(1:3, function(i) if (use[i]) mean(C[, i] >= C[1, i]) else NA_real_, numeric(1)), .joint_parts)
  roots <- setNames(seen[4:(3 + n)], names)
  if (is.null(table_p)) {
    # single series: min-p over the n series and the tails in use, the tails weighted like the departures
    St <- cbind(C[, 4:(3 + n), drop = FALSE], -C[, 4:(3 + n), drop = FALSE])
    pm <- (N - apply(St, 2, rank, ties.method = "min") + 1) / N
    ps <- sweep(pm, 2, ifelse(tw > 0, tw, 1), "/")
    ps[, tw == 0] <- Inf
    minp <- apply(ps, 1, min)
    adj <- vapply(seq_len(2 * n), function(j) mean(minp <= ps[1, j] + 1e-12), numeric(1))
    adj[tw == 0] <- NA_real_
  } else {
    adj <- table_p
  }
  out <- c(list(p.value = pv, reject = pv <= level,
                statistics = c(vector = if (vector != "none") seen[1] else NA_real_, upper = seen[2], lower = seen[3]),
                component.p.values = cp,
                leading = paste(.joint_full[use & score[1, ] <= m[1] + 1e-12], collapse = " and "),
                roots = roots, series.upper = which.max(roots), series.lower = which.min(roots),
                null.root = root, note = ""), series_part(adj, roots), base)
  class(out) <- "lagrank_joint"
  out
}

print.lagrank_joint <- function(x, ...) {
  f <- function(v) formatC(v, digits = 4, format = "f")
  g <- function(v) if (is.na(v)) "not used" else format(signif(v, 4))
  vec <- switch(x$vector,
    direct = paste0("Johansen trace statistic, rank ", x$rank, ", ", x$lags, " lagged difference", if (x$lags != 1) "s"),
    stack = paste0("trace statistic of the lag stack (k = ", x$k, ", p = ", x$p, "), rank at most n + ", x$rank),
    none = "none")
  null <- if (x$rank == 0) "n random walks without cointegration" else
    paste0(x$rank, " stationary combination", if (x$rank > 1) "s", ", ", x$n - x$rank, " random-walk trend", if (x$n - x$rank > 1) "s")
  ref <- if (x$method == "sign flips") paste0(x$nsim, " common sign flips of the differences") else
    paste0(x$nsim, " paths from the model fitted under the null (", x$null.lags, " lagged difference", if (x$null.lags != 1) "s",
           ", residuals sign-flipped)")
  cat("Joint two-sided test. Null: ", null, "\n", sep = "")
  cat("data: ", x$data.name, "; series: ", x$n, ", observations: ", x$length, "\n", sep = "")
  cat("reference: ", ref, "\n", sep = "")
  tails <- if (x$weights[["upper"]] > 0 && x$weights[["lower"]] > 0) "both tails" else if (x$weights[["upper"]] > 0) "the upper tail" else
    if (x$weights[["lower"]] > 0) "the lower tail" else "no tail (not used)"
  # an adjusted p-value from the smallest entry of the table says only "at most"
  bound <- function() {
    least <- .p_floor * x$n * (x$weights[["upper"]] + x$weights[["lower"]]) / x$weights[x$flagged$tail]
    ifelse(x$series.method == "table" & x$flagged$p.value <= least * (1 + 1e-9), "<= ", "")
  }
  single <- function()
    cat("single series (", if (x$series.method == "table") "tabulated law, Bonferroni" else "reference paths, min-p",
        "), p-values adjusted for all series and ", tails, ": ",
        if (nrow(x$flagged)) paste0(x$flagged$series, " (", x$flagged$tail, " tail, ", bound(), format(signif(x$flagged$p.value, 3)), ")", collapse = ", ")
        else "none flagged", "\n", sep = "")
  if (is.na(x$p.value)) {
    cat(x$note, "\ndecision at level ", format(x$level), ": none (inconclusive)\n", sep = "")
    return(invisible(x))
  }
  cat("system statistic (", vec, "): ",
      if (x$vector == "none") "not used" else paste0(f(x$statistics[["vector"]]), ", p-value ", g(x$component.p.values[["vector"]])),
      "\n", sep = "")
  cat("largest signed root:  ", f(x$statistics[["upper"]]), " (series ", x$names[x$series.upper], "), p-value ",
      g(x$component.p.values[["upper"]]), "\n", sep = "")
  cat("smallest signed root: ", f(-x$statistics[["lower"]]), " (series ", x$names[x$series.lower], "), p-value ",
      g(x$component.p.values[["lower"]]), "\n", sep = "")
  cat("(component p-values are not adjusted for looking at three statistics)\n")
  if (length(unique(x$weights)) > 1)
    cat("weights: ", paste0(.joint_full, " ", format(unname(x$weights)), collapse = ", "), "\n", sep = "")
  cat("joint p-value = ", format(signif(x$p.value, 4)), "; component furthest in its own tail: ", x$leading, "\n", sep = "")
  cat("decision at level ", format(x$level), ": ", if (x$reject) "rejected" else "not rejected", "\n", sep = "")
  single()
  if (nzchar(x$note)) cat("note: ", x$note, "\n", sep = "")
  invisible(x)
}
