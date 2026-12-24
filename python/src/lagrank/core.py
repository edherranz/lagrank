"""Lag-pair rank tests for unit roots.

A series with a unit root is cointegrated with its own lag: X_t - X_{t-k} is a sum of k
increments. `lagged_series_test` applies Johansen's reduced-rank regression to the pair
(X_t, X_{t-k}) and tests "exactly one stationary combination" against "two". The statistic is
-T log(1 - lambda_2), with lambda_2 the smallest squared canonical correlation between the
differences and the lagged levels of the pair. Under the null it has the law of the squared
Dickey-Fuller t-ratio, so the test is two-sided: it rejects in both tails of that ratio.

`stacked_rank_test` does the same for an n-dimensional series stacked with its own lag.

Numerical conventions. Every statistic here is unchanged when the series is
multiplied by a constant, and, when a constant is fitted, when a constant is added. The functions
therefore remove the mean (if a constant is fitted) and the unit of each series before any
regression, solve regressions by QR, and stop with an error when a design has lost rank, when
there are not more observations than coefficients, or when a residual variance is zero.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from ._tables import PROBS, TABLES

__all__ = ["johansen_eigen", "adf_tau", "lagged_series_test", "stacked_rank_test",
           "critical_values", "pvalue_from_table", "simulate_null", "format_pvalue",
           "LaggedSeriesResult", "StackedRankResult", "CalibrationWarning", "SingularRegressionError"]

_DETS = ("none", "const", "trend")
_RANK_TOL = 1e-9          # a regression is refused when its regressors are collinear beyond this ratio;
                          # at the limit the statistics keep about six digits (replication/precision_check.py)
_P_FLOOR = 0.001          # tabulated p-values are censored to [0.001, 0.999]
_EXPLOSIVE_TOL = 1e-6     # a fitted null model is called unstable when a root has modulus above 1 + this
SHORT_SERIES = 100        # below this length asymptotic p-values come with a warning


class SingularRegressionError(np.linalg.LinAlgError, ValueError):
    """A regression has lost rank or fits exactly, on the data or on a reference path, so the statistic or its
    comparison is not defined. Also a ValueError on every NumPy version."""


class CalibrationWarning(UserWarning):
    """The p-value rests on a calibration that is known to be rough for this input."""


# ----------------------------------------------------------------------------- input checks
def _as_series(x, name: str = "x") -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 2 and 1 in a.shape:
        a = a.reshape(-1)
    if a.ndim != 1:
        raise ValueError(f"{name} must be a single series (one-dimensional); got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains missing or non-finite values")
    return a


def _as_int(v, name: str, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(v, (bool, np.bool_)) or not np.isscalar(v) or isinstance(v, str) or v != int(v):
        raise ValueError(f"{name} must be an integer")
    v = int(v)
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        rng = f">= {lo}" if hi is None else f"between {lo} and {hi}"
        raise ValueError(f"{name} must be an integer {rng}")
    return v


def _check_det(det: str, allowed=_DETS) -> None:
    if not isinstance(det, str) or det not in allowed:
        raise ValueError(f"det must be one of {allowed}")


def _check_level(level: float, name: str = "level") -> float:
    if not np.isscalar(level) or not 0 < level < 1:
        raise ValueError(f"{name} must lie strictly between 0 and 1")
    return float(level)


def _at_most(p: float, level: float) -> bool:
    """p <= level for a p-value that was divided by a share of the level: equality must survive the rounding of the division."""
    return bool(p <= level * (1 + 1e-12))


def _check_cutoff(cutoff) -> float:
    if isinstance(cutoff, (bool, str)) or not np.isscalar(cutoff) or not np.isreal(cutoff) or not 0 <= cutoff < np.inf:
        raise ValueError("cutoff must be a finite number that is not negative")
    return float(cutoff)


def _check_table_level(level: float, instead: str) -> None:
    """Tabulated p-values are known only to lie below 0.001 or above 0.999 beyond these bounds: no decision at such levels."""
    if level < _P_FLOOR * (1 - 1e-9) or level >= 1 - _P_FLOOR:
        raise ValueError(f"tabulated p-values are censored to [{_P_FLOOR:g}, {1 - _P_FLOOR:g}] and cannot resolve a level of {level:g}; {instead}")


def _standardize(x: np.ndarray, det: str) -> np.ndarray:
    """Remove the mean (if a constant is fitted) and the unit. The statistics are invariant to both."""
    s = float(_rms(np.diff(x)))
    if det == "none":
        return x / s
    x = (x - x[0]) / s                                      # first value, then mean: exact for a small movement on a high level
    return x - np.mean(x)


def _rms(d, what="the series is constant"):
    """Root mean square by column, safe for very large and very small units."""
    with np.errstate(over="ignore"):
        top = np.max(np.abs(d), axis=0)
    if not np.all(np.isfinite(top)):
        raise ValueError("the differences overflow; divide the data by a constant first")
    if np.any(top == 0):
        raise ValueError(what)
    return top * np.sqrt(np.mean((d / top) ** 2, axis=0))


def _snap(v: np.ndarray) -> np.ndarray:
    """v with values that differ only by rounding (relative gap below 1e-9) made equal, so that ranks count them as ties.
    A symmetric function of the entries: it does not matter which one belongs to the data. The groups are the same for -v."""
    o = np.argsort(v, kind="stable")
    s = v[o]
    with np.errstate(invalid="ignore"):
        new = np.concatenate([[True], s[1:] - s[:-1] > 1e-9 * np.maximum(1.0, np.minimum(np.maximum(np.abs(s[1:]), np.abs(s[:-1])), 1e300))])
    out = np.empty_like(s)
    out[o] = s[np.flatnonzero(new)[np.cumsum(new) - 1]]
    return out


def _first_min(V: np.ndarray, floor: float = 0.0):
    """Position along the first axis of the smallest value; of the first one if several are equal up to rounding."""
    lo = V.min(axis=0)
    with np.errstate(invalid="ignore"):
        return np.argmax(V <= lo + 1e-9 * np.maximum(floor, np.abs(lo)), axis=0)


def _check_signs(signs, columns: int) -> np.ndarray:
    S = np.asarray(signs, dtype=float)
    if S.ndim != 2 or S.shape[0] < 1 or S.shape[1] != columns or not np.all(np.abs(S) == 1):
        raise ValueError(f"signs must be a matrix of +1 and -1 with at least one row and {columns} columns")
    return S


# ----------------------------------------------------------------------------- linear algebra
def _det_cols(n: int, det: str) -> np.ndarray:
    if det == "none":
        return np.empty((n, 0))
    if det == "const":
        return np.ones((n, 1))
    if det == "trend":
        return np.column_stack([np.ones(n), np.arange(1.0, n + 1.0)])
    raise ValueError(f"det must be one of {_DETS}")


def _qr_checked(X: np.ndarray, what: str):
    """QR of X with columns scaled to unit length; stops if X has lost rank."""
    n, c = X.shape
    if n <= c:
        raise ValueError(f"{what}: {n} observations for {c} coefficients; use fewer lags or a longer series")
    scale = np.sqrt(np.sum(X * X, axis=0))
    if np.any(scale == 0):
        raise SingularRegressionError(f"{what}: a regressor is identically zero")
    Q, R = np.linalg.qr(X / scale)
    d = np.abs(np.diag(R))
    if d.min() <= _RANK_TOL * d.max():
        raise SingularRegressionError(f"{what}: the regressors are collinear to working precision"
                                    " (this also happens when a series grows so fast, as with a root well above one over a long sample, "
                                    "that its successive differences are proportional to nine digits)")
    return Q, R, scale


def _ls(X: np.ndarray, y: np.ndarray, what: str = "regression"):
    """Least squares by QR. Returns (coefficients, residuals, diagonal of (X'X)^{-1})."""
    Q, R, scale = _qr_checked(X, what)
    coef = np.linalg.solve(R, Q.T @ y) / scale
    Rinv = np.linalg.inv(R)
    return coef, y - Q @ (Q.T @ y), np.sum(Rinv * Rinv, axis=1) / scale ** 2


def _resid(A: np.ndarray, W: np.ndarray, what: str = "regression on the lagged differences") -> np.ndarray:
    if W.shape[1] == 0:
        return A
    Q, _, _ = _qr_checked(W, what)
    return A - Q @ (Q.T @ A)


_EXACT_FIT = 1e-26     # 1 - lambda below this: sines of 1e-13, not distinguishable from an exact fit


def _neg_n_log(n: int, comp) -> float:
    """-n * sum(log(1 - lambda)) from the complements 1 - lambda; infinite only for an exact fit."""
    comp = np.atleast_1d(np.asarray(comp, dtype=float))
    if np.any(comp <= _EXACT_FIT):
        return float("inf")
    return float(-n * np.sum(np.log(comp)))


def _complement(Q0, Q1, s):
    """1 - s^2 for the canonical correlations s (decreasing), without cancellation when s is near one:
    the sines are the singular values of what Q1 leaves of Q0. Works on stacks of matrices."""
    cross = np.swapaxes(Q1, -1, -2) @ Q0
    sines = np.linalg.svd(Q0 - Q1 @ cross, compute_uv=False)[..., ::-1]
    return np.where(s ** 2 > 0.5, sines ** 2, 1.0 - s ** 2)


def johansen_eigen(Y, p: int = 0, det: str = "const", nobs: int | None = None):
    """Johansen's eigenvalues for the levels Y (L x m) with p lagged differences.

    Deterministic terms are unrestricted: "none", "const" or "trend" (constant and linear trend).
    Returns (eigenvalues in decreasing order, eigenvectors as columns, number of observations).
    The eigenvalues are the squared canonical correlations between the residuals of dY_t and of
    Y_{t-1} after regression on the deterministic terms and dY_{t-1}, ..., dY_{t-p}. With `nobs`,
    only the last `nobs` observations are used. Stops with an error if a block is singular.
    """
    return _johansen(Y, p, det, nobs)[:3]


def _johansen(Y, p, det, nobs=None):
    """johansen_eigen and, as fourth element, the complements 1 - lambda computed without cancellation."""
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2 or Y.shape[1] < 1:
        raise ValueError("Y must be a series or a matrix (observations x series)")
    if not np.all(np.isfinite(Y)):
        raise ValueError("data contain missing or non-finite values")
    _check_det(det)
    p = _as_int(p, "p", 0)
    L, m = Y.shape
    if L < p + 3:
        raise ValueError("too few observations for this lag order")
    scale = _rms(np.diff(Y, axis=0), "a series is constant")
    Y = (Y - (Y[0] if det != "none" else 0.0)) / scale
    Y = Y - (Y.mean(axis=0) if det != "none" else 0.0)
    dY = np.diff(Y, axis=0)
    Y0, Y1 = dY[p:], Y[p:-1]
    n = Y0.shape[0]
    W = np.column_stack([_det_cols(n, det)] + [dY[p - i:dY.shape[0] - i] for i in range(1, p + 1)])
    if nobs is not None:
        nobs = _as_int(nobs, "nobs", 1)
        if nobs > n:
            raise ValueError(f"nobs = {nobs} exceeds the {n} available observations")
        Y0, Y1, W = Y0[-nobs:], Y1[-nobs:], W[-nobs:]
        n = nobs
    if n <= W.shape[1] + 2 * m:
        raise ValueError("too few observations for this lag order")
    R0, R1 = _resid(Y0, W), _resid(Y1, W)
    for R, raw, name in ((R0, Y0, "differences"), (R1, Y1, "lagged levels")):
        # against the norm before the projection: a column that was wholly explained leaves only rounding
        if np.any(np.sum(R * R, axis=0) <= _RANK_TOL ** 2 * np.sum(raw * raw, axis=0)):
            raise SingularRegressionError(f"the deterministic terms and lagged differences explain the {name} completely")
        s = np.linalg.svd(R, compute_uv=False)
        if s[-1] <= _RANK_TOL * s[0]:
            raise SingularRegressionError(f"residual moment matrix of the {name} is singular to working precision")
    Q0, _ = np.linalg.qr(R0)
    Q1, T1 = np.linalg.qr(R1)
    _, s, Vt = np.linalg.svd(Q0.T @ Q1)
    comp = _complement(Q0, Q1, s)
    eig = np.clip(s ** 2, 0.0, 1.0)
    beta = np.linalg.solve(T1, Vt.T) / scale[:, None]
    return eig, beta, n, comp


def adf_tau(x, lags: int = 0, det: str = "const", nobs: int | None = None):
    """Dickey-Fuller t-ratio: dx_t on [det], x_{t-1}, dx_{t-1}, ..., dx_{t-lags}.

    Returns (t-ratio, slope on x_{t-1}, residual degrees of freedom, observations). Stops with an
    error if there are not more observations than coefficients, if the regressors are collinear,
    or if the regression fits exactly."""
    x = _as_series(x)
    _check_det(det)
    lags = _as_int(lags, "lags", 0)
    if x.size < lags + 3:
        raise ValueError("series too short for this number of lagged differences")
    x = _standardize(x, det)
    dx = np.diff(x)
    y, lev = dx[lags:], x[lags:-1]
    n = y.shape[0]
    X = np.column_stack([lev, _det_cols(n, det)] + [dx[lags - i:dx.shape[0] - i] for i in range(1, lags + 1)])
    if nobs is not None:
        nobs = _as_int(nobs, "nobs", 1)
        if nobs > n:
            raise ValueError(f"nobs = {nobs} exceeds the {n} available observations")
        y, X = y[-nobs:], X[-nobs:]
        n = nobs
    coef, e, v = _ls(X, y, "Dickey-Fuller regression")
    nu = n - X.shape[1]
    s2 = e @ e / nu
    if not s2 > 1e-24 * (y @ y):
        raise SingularRegressionError("Dickey-Fuller regression: the residual variance is zero (exact fit)")
    return float(coef[0] / np.sqrt(s2 * v[0])), float(coef[0]), int(nu), int(n)


# ----------------------------------------------------------------------------- tables
def critical_values(m: int = 1, det: str = "const") -> dict:
    """Asymptotic 10%, 5% and 1% critical values for m common trends (quantiles of the simulated limit law)."""
    q = _table(m, det)
    return {lev: float(np.interp(1 - lev, PROBS, q)) for lev in (0.10, 0.05, 0.01)}


def _table(m: int, det: str) -> np.ndarray:
    key = f"{det}_{m}"
    if key not in TABLES:
        raise ValueError(f"no table for det={det!r} with m={m} common trends "
                         f"(available: {', '.join(sorted(TABLES))})")
    return np.asarray(TABLES[key])


def pvalue_from_table(stat: float, m: int = 1, det: str = "const") -> float:
    """Asymptotic p-value by interpolation in the simulated limit law.

    Censored to [0.001, 0.999]: a returned 0.001 means "at most 0.001". Rounded to 12 decimals, so that a
    statistic equal to a tabulated critical value gives its level exactly."""
    q = _table(m, det)
    if not np.isscalar(stat) or not stat >= 0:
        raise ValueError("the statistic must be a number that is not negative")
    return float(np.clip(np.round(1.0 - np.interp(stat, q, PROBS, left=0.0, right=1.0), 12), _P_FLOOR, 1 - _P_FLOOR))


def format_pvalue(p: float, tabulated: bool = True) -> str:
    """p-value as text; tabulated values at the censoring bounds are shown as inequalities."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    if tabulated and p <= _P_FLOOR * (1 + 1e-9):
        return f"<= {_P_FLOOR:g}"
    if tabulated and p >= (1 - _P_FLOOR) * (1 - 1e-9):
        return f">= {1 - _P_FLOOR:g}"
    return f"{p:.4g}"


def _p_text(p: float, tabulated: bool) -> str:
    t = format_pvalue(p, tabulated)
    return t if t[0] in "<>n" else "= " + t


def _rejects(p: float, level: float, tabulated: bool) -> bool:
    """Decision convention used throughout: reject when the p-value is at most the level."""
    level = _check_level(level)
    if tabulated and level < _P_FLOOR:
        raise ValueError(f"tabulated p-values cannot resolve levels below {_P_FLOOR:g}; use simulated p-values")
    return bool(p <= level)


# ----------------------------------------------------------------------------- single series
@dataclass
class LaggedSeriesResult:
    statistic: float
    pvalue: float
    k: int
    p: int
    det: str
    nobs: int
    eigenvalues: tuple
    first_eig_target: float
    tau: float
    slope: float
    direction: str
    critical: dict
    pvalue_method: str
    adf_identity: dict | None = None
    sign_t: float | None = None
    sign_lags: int | None = None

    @property
    def tabulated(self) -> bool:
        return self.pvalue_method.startswith("asymptotic")

    def reject(self, level: float = 0.05) -> bool:
        return _rejects(self.pvalue, level, self.tabulated)

    def __str__(self) -> str:
        cv = ", ".join(f"{int(100 * a)}%: {v:.2f}" for a, v in self.critical.items())
        sign = ("not available" if self.sign_t is None else
                f"{self.sign_t:.4f} (Dickey-Fuller regression with {self.sign_lags} lagged differences)")
        lines = [
            "Lagged-series rank test for a unit root",
            f"  lag k = {self.k}, lagged differences p = {self.p}, deterministic terms: {self.det}, observations: {self.nobs}",
            f"  statistic = {self.statistic:.4f}, p-value {_p_text(self.pvalue, self.tabulated)} ({self.pvalue_method})",
            f"  asymptotic critical values: {cv}",
            f"  eigenvalues: {self.eigenvalues[0]:.4f} (value for independent increments {self.first_eig_target:.4f}), {self.eigenvalues[1]:.6f}",
            f"  Dickey-Fuller t-ratio on the same sample = {self.tau:.4f}; its square = {self.tau ** 2:.4f}",
            f"  t-ratio that gives the statistic its sign: {sign}",
            f"  tail of that t-ratio in which the statistic lies: {self.direction}",
        ]
        return "\n".join(lines)


def _lag_stat(x: np.ndarray, k: int, p: int, det: str):
    Z = np.column_stack([x[k:], x[:-k]])
    eig, _, n, comp = _johansen(Z, p, det)
    return eig, n, comp


def _check_kp(k, p):
    k = _as_int(k, "k", 1)
    if isinstance(p, str):
        if p != "max":
            raise ValueError('p must be an integer or "max"')
        p = k - 1
    p = _as_int(p, "p")
    if not 0 <= p <= k - 1:
        raise ValueError("p must satisfy 0 <= p <= k - 1 (the regression is singular otherwise)")
    return k, p


def _sign_t(x: np.ndarray, k: int, p: int, det: str, n: int):
    """t-ratio of the Dickey-Fuller regression with k + p lagged differences on the same n rows.

    Returns (t, slope, df), or None when that regression is not estimable."""
    try:
        t, slope, nu, _ = adf_tau(x, k + p, det, nobs=n)
    except (ValueError, np.linalg.LinAlgError):
        return None
    return t, slope, nu


def lagged_series_test(x, k: int = 3, p: int | str = 1, det: str = "const",
                       pvalue: str = "asymptotic", nsim: int = 2000, seed=None) -> LaggedSeriesResult:
    """Two-sided unit-root test from Johansen's rank test on the pair (x_t, x_{t-k}).

    Null: x has a unit root with independent, identically distributed increments (or increments
    following an autoregression whose order the lagged differences cover).
    Alternative: the autoregressive root differs from one in either direction.

    k : lag used to form the pair (k >= 1).
    p : lagged differences in the regression, 0 <= p <= k - 1, or "max" for k - 1. With p = k - 1
        the statistic equals T log(1 + t^2 / nu) exactly, where t is the augmented Dickey-Fuller
        t-ratio with 2k - 1 lagged differences (reported in `adf_identity`).
    det : "const" (default), "none" or "trend"; unrestricted deterministic terms.
    pvalue : "asymptotic" (quantiles of the squared Dickey-Fuller limit law) or "simulate"
        (Gaussian random walks of the same length; `nsim` draws). Asymptotic p-values for series
        shorter than 100 observations come with a `CalibrationWarning`.

    `direction` names the tail of the Dickey-Fuller t-ratio (k + p lagged differences, same rows)
    in which the statistic lies: "lower tail (negative slope)" or "upper tail (positive slope)".
    A stationary root produces the first and an explosive root the second, but the label describes
    the sample, not the mechanism that generated it. Moving-average and seasonal dependence in the
    increments is outside the model and can make the test reject at any rate.
    """
    return _lagged_test(_as_series(x), k, p, det, pvalue, nsim, seed)


def _warn_short(length: int, depth: int = 4) -> None:
    warnings.warn(f"asymptotic p-value for a series of length {length}: the test over-rejects in short series "
                  '(about 7.5% at length 25 and 6.5% at length 50 for a nominal 5%); use pvalue="simulate"', CalibrationWarning, stacklevel=depth)


def _lagged_test(x, k, p, det, pvalue, nsim, seed, prepare=None) -> LaggedSeriesResult:
    """`prepare` is applied to every simulated random walk: the treatment that x has had already."""
    _check_det(det)
    k, p = _check_kp(k, p)
    if pvalue not in ("asymptotic", "simulate"):
        raise ValueError('pvalue must be "asymptotic" or "simulate"')
    if x.size < k + p + 1 + 10 + 4 * (p + 1):
        raise ValueError("series too short for this k and p")
    length = x.size
    x = _standardize(x, det)
    eig, n, comp = _lag_stat(x, k, p, det)
    stat = _neg_n_log(n, comp[1])
    if not np.isfinite(stat):
        warnings.warn("the second canonical correlation is one: the pair regression fits exactly", CalibrationWarning, stacklevel=3)
    tau, slope, _, _ = adf_tau(x, 0, det, nobs=n)
    sg = _sign_t(x, k, p, det, n)
    identity = None
    if p == k - 1 and sg is not None:
        identity = {"adf_lags": 2 * k - 1, "adf_t": float(sg[0]), "df": int(sg[2]),
                    "statistic_from_adf": float(n * np.log1p(sg[0] ** 2 / sg[2]))}
    if pvalue == "asymptotic":
        pv, method = pvalue_from_table(stat, 1, det), "asymptotic, squared Dickey-Fuller law"
        if length < SHORT_SERIES:
            _warn_short(length)
    else:
        nsim = _as_int(nsim, "nsim", 1)
        sims = _null_draws(length, k, p, det, nsim, seed, prepare)["statistic"]
        pv, method = float((1 + np.sum(sims >= stat)) / (nsim + 1)), f"simulated, {nsim} Gaussian random walks"
    direction = ("not available (too few observations for the sign regression)" if sg is None else
                 "lower tail (negative slope)" if sg[0] < 0 else "upper tail (positive slope)")
    return LaggedSeriesResult(
        statistic=stat, pvalue=pv, k=k, p=p, det=det, nobs=n,
        eigenvalues=(float(eig[0]), float(eig[1])), first_eig_target=1.0 / (k - p),
        tau=float(tau), slope=float(slope), direction=direction,
        critical=critical_values(1, det), pvalue_method=method, adf_identity=identity,
        sign_t=None if sg is None else float(sg[0]), sign_lags=k + p)


def simulate_null(length: int, k: int = 3, p: int = 1, det: str = "const", nsim: int = 2000, seed=None) -> dict:
    """Null distribution at a given series length: statistic and first eigenvalue for Gaussian random walks."""
    length = _as_int(length, "length", 8)
    k, p = _check_kp(k, p)
    _check_det(det)
    return _null_draws(length, k, p, det, _as_int(nsim, "nsim", 1), seed)


def _null_draws(length, k, p, det, nsim, seed, prepare=None) -> dict:
    rng = np.random.default_rng(seed)
    stats, lam1 = np.empty(nsim), np.empty(nsim)
    for i in range(nsim):
        w = np.cumsum(rng.standard_normal(length))
        eig, n, comp = _lag_stat(w if prepare is None else prepare(w), k, p, det)
        stats[i], lam1[i] = _neg_n_log(n, comp[1]), eig[0]
    return {"statistic": stats, "first_eigenvalue": lam1}


# ----------------------------------------------------------------------------- several series
@dataclass
class StackedRankResult:
    k: int
    p: int
    nobs: int
    n: int
    eigenvalues: np.ndarray
    table: list = field(default_factory=list)
    rank_estimate: int | None = None
    level: float = 0.05
    pvalue_method: str = "asymptotic"
    note: str = ""

    def __str__(self) -> str:
        tab = self.pvalue_method.startswith("asymptotic")
        lines = ["Stacked rank test: (Y_t, Y_{t-k}), rank n + r against higher rank",
                 f"  series n = {self.n}, lag k = {self.k}, lagged differences p = {self.p}, observations: {self.nobs}",
                 f"  p-values: {self.pvalue_method}",
                 "  r   common trends   trace statistic    5% cv    p-value"]
        for row in self.table:
            cv = "   n/a" if row["cv05"] is None else f"{row['cv05']:6.2f}"
            lines.append(f"  {row['r']}        {row['m']}           {row['statistic']:10.4f}     {cv}    {format_pvalue(row['pvalue'], tab)}")
        est = "not available" if self.rank_estimate is None else str(self.rank_estimate)
        lines.append(f"  estimated number of cointegrating relations among the series: {est}")
        if self.note:
            lines.append(f"  note: {self.note}")
        return "\n".join(lines)


def _stack_stats(Y: np.ndarray, k: int, p: int):
    eig, _, nobs, comp = _johansen(np.column_stack([Y[k:], Y[:-k]]), p, "const")
    n = Y.shape[1]
    return [_neg_n_log(nobs, comp[n + r:]) for r in range(n)], eig, nobs


def stacked_rank_test(Y, k: int = 3, p: int | str = 1, level: float = 0.05, pvalue: str = "asymptotic",
                      nsim: int = 1000, seed=None) -> StackedRankResult:
    """Rank test on an n-dimensional series stacked with its own lag (unrestricted constant).

    For r = 0, ..., n-1 the trace statistic for rank at most n + r in (Y_t, Y_{t-k}) tests "at most
    r cointegrating relations among the n series", i.e. at least n - r common stochastic trends,
    within the I(1) model. With p = k - 1 it equals Johansen's trace statistic for Y_t with 2k - 1
    lagged differences exactly.

    pvalue : "asymptotic" uses tabulated limit laws, available for up to 6 common trends. They
        over-reject when the sample is short relative to the number of series (about 11% for a
        nominal 5% with 4 series and 200 observations), and a `CalibrationWarning` says so.
        "simulate" uses `nsim` systems of m independent Gaussian random walks of the same length for
        the row with m common trends. That is exact for Gaussian random walks in the first row
        (r = 0) and an approximation in the others.
    level : from 0.001 to below 0.999 with asymptotic p-values, which are censored at these values.
    `rank_estimate` is the first r not rejected at `level`, testing r = 0, 1, ... in turn. It is
    None if a row that has to be tested has no p-value. If every row is rejected it is n, which
    says only that no rank below n fits the I(1) model.
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim != 2 or Y.shape[1] < 1:
        raise ValueError("Y must be a two-dimensional array (observations x series)")
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y contains missing or non-finite values")
    k, p = _check_kp(k, p)
    level = _check_level(level)
    if pvalue not in ("asymptotic", "simulate"):
        raise ValueError('pvalue must be "asymptotic" or "simulate"')
    if pvalue == "asymptotic":
        _check_table_level(level, 'use another level or pvalue="simulate"')
    L, n = Y.shape
    stats, eig, nobs = _stack_stats(Y, k, p)
    simulate = pvalue == "simulate"
    if simulate:
        nsim = _as_int(nsim, "nsim", 1)
        if (nsim + 1) * level < 1:
            raise ValueError(f"nsim = {nsim} cannot resolve level {level:g}; use at least {int(np.ceil(1 / level)) - 1} draws")
        rng = np.random.default_rng(seed)
        method = f"simulated, {nsim} systems of independent Gaussian random walks (exact for r = 0 only)"
    else:
        method = "asymptotic (tabulated limit laws)"
        if n >= 2 and nobs < 100 * n:
            warnings.warn(f"asymptotic p-values with {n} series and {nobs} observations over-reject "
                          '(about 11% for a nominal 5% with 4 series and 200 observations); use pvalue="simulate"',
                          CalibrationWarning, stacklevel=2)
    out = StackedRankResult(k=k, p=p, nobs=nobs, n=n, eigenvalues=eig, level=level, pvalue_method=method)
    est, open_ = None, True
    for r in range(n):
        m = n - r
        have = f"const_{m}" in TABLES
        if simulate:
            sims = np.array([_stack_stats(np.cumsum(rng.standard_normal((L, m)), axis=0), k, p)[0][0] for _ in range(nsim)])
            pv = float((1 + np.sum(sims >= stats[r])) / (nsim + 1))
        else:
            pv = pvalue_from_table(stats[r], m, "const") if have else None
        out.table.append({"r": r, "m": m, "statistic": stats[r],
                          "cv05": critical_values(m, "const")[0.05] if have else None, "pvalue": pv})
        if open_:
            if pv is None:
                open_ = False
                out.note = (f"no tabulated law for {m} common trends (tables stop at 6), so the sequence of tests "
                            'cannot start or continue; use pvalue="simulate"')
            elif pv > level:
                est, open_ = r, False
    if open_:
        est = n
        out.note = f"every rank below {n} is rejected; within the I(1) model this leaves no common trend"
    out.rank_estimate = est
    return out
