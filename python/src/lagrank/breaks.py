"""Unit-root tests when the trend may break, and a test against threshold (SETAR) reversion.

* `break_test`: the recommended test. Lee and Strazicich's (2003, 2013) LM statistic, computed at
  a break date estimated from the differences, that is under the unit-root null. P-values come
  from a sign-flip (wild) bootstrap of the fitted null model, which contains the estimated break.
  With several series it takes one common date and tests that all are random walks without
  cointegration.
* `za_test`, `za_lagged_test`, `hbpza_test`, `segment_adf_test`: Zivot and Andrews (1992) and the
  procedures of Herranz (2016) and Herranz, Gentle and Wang (2017), with their critical values.
* `threshold_test`: random walk without drift against reversion outside a band; sign-flip p-value.

Choosing the date by the significance of the break terms is in Narayan and Popp (2010); wild
bootstrap break tests are in Cavaliere, Harvey, Leybourne and Taylor (2011). What is used here is
a combination of known parts, checked by simulation; no theorem for the combination is claimed.

A break date is the position of the first observation after the break (0-based in Python).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .core import (_EXPLOSIVE_TOL, CalibrationWarning, _check_cutoff, _check_table_level, SingularRegressionError, _as_int, _as_series, _check_level, _check_signs, _first_min, _ls, _qr_checked, _rms,
                   _snap, adf_tau, lagged_series_test)

_MODELS = ("both", "level")
ZA_CRITICAL = {"level": {0.01: -5.34, 0.05: -4.80, 0.10: -4.58}, "trend": {0.01: -4.93, 0.05: -4.42, 0.10: -4.11},
               "both": {0.01: -5.57, 0.05: -5.08, 0.10: -4.82}}
# Herranz, Gentle and Wang (2017), Table 4: trend model, length 1000, by number of breaks found (0, 1, 2 or more)
HBPZA_CRITICAL = ({0.01: -4.95, 0.05: -4.45, 0.10: -4.21}, {0.01: -5.80, 0.05: -4.49, 0.10: -4.21},
                  {0.01: -5.87, 0.05: -4.55, 0.10: -4.24})


# ------------------------------------------------------------------ batched engine (paths x rows x series)
_PIVOT_TOL = 1e-12        # a column whose squared norm falls below this share after the projections counts as explained


def _pivots(G, raw, stop=None):
    """Elimination of a batch of cross-product matrices G (B, q, q), columns in the given order, in units of the squared
    norms `raw` (B, q) before any projection. Returns the pivots (the share of each column that the columns before
    it leave), False for a path with a pivot below the tolerance, and the scaled matrix after `stop` steps."""
    q, ok = G.shape[1], np.all(raw > 0, axis=1)
    c = np.sqrt(np.where(raw > 0, raw, 1.0))
    G = G / (c[:, :, None] * c[:, None, :])
    piv, held = np.empty(raw.shape), None
    for j in range(q):
        if j == stop:
            held = G
        ok = ok & (G[:, j, j] > _PIVOT_TOL)
        piv[:, j] = np.where(G[:, j, j] > _PIVOT_TOL, G[:, j, j], 1.0)
        G = G - G[:, :, [j]] * (G[:, [j], :] / piv[:, j, None, None])
    return piv, ok, held


def _null_date(d, model, rows):
    """Row of the differences that best holds the break under the null (least log det of the residual covariance).
    Second value: False for a path on which the covariance is singular at some candidate row."""
    B, m, n = d.shape
    d = d - d.mean(axis=1, keepdims=True)              # every fit has the means, so this changes only the rounding error
    S1 = np.concatenate([np.zeros((B, 1, n)), np.cumsum(d, axis=1)], axis=1)
    dd = d[:, :, :, None] * d[:, :, None, :]
    S2 = np.concatenate([np.zeros((B, 1, n, n)), np.cumsum(dd, axis=1)], axis=1)
    outer = lambda s: s[..., :, None] * s[..., None, :]
    tot, sm = S2[:, m][:, None], S1[:, m][:, None]
    if model == "both":
        a, na, nb = S1[:, rows], rows[None, :, None, None], (m - 1 - rows)[None, :, None, None]
        c = sm - S1[:, rows + 1]
        V = tot - dd[:, rows] - outer(a) / na - outer(c) / nb
    else:
        V = tot - dd[:, rows] - outer(sm - d[:, rows]) / (m - 1)
    raw = np.repeat(np.diagonal(S2[:, m], axis1=1, axis2=2)[:, None], rows.size, axis=1).reshape(-1, n)
    piv, ok, _ = _pivots(V.reshape(-1, n, n), raw)
    crit = V[..., 0, 0] if n == 1 else np.sum(np.log(piv), axis=1).reshape(B, -1)
    return rows[_first_min(crit.T) if n == 1 else _first_min(crit.T, 1.0)], ok.reshape(B, -1).all(axis=1)


def _null_mean(d, b, model):
    """Fitted mean of the differences under the null; equal to the difference itself at the break row."""
    B, m, n = d.shape
    i = np.arange(m)[None, :]
    at, after = i == b[:, None], i > b[:, None]
    groups = [(~at) & (~after), after] if model == "both" else [~at]
    mu = np.where(at[..., None], d, 0.0)
    for g in groups:
        w = g[..., None].astype(float)
        mu = mu + w * ((d * w).sum(axis=1) / w.sum(axis=1))[:, None, :]
    return mu


def _lm(u, b, model, lags):
    """LM regression of u on its cumulated past and `lags` lags of u, given the break terms at row b.

    u are the residuals of the differences under the null, so that their partial sums are Lee and
    Strazicich's detrended series. The impulse at row b removes that row. One series: t-ratio.
    Several: trace statistic for rank zero. NaN where a column is explained by the columns before it, judged against
    its size before the break terms and the lags were removed."""
    B, m, n = u.shape
    S = np.cumsum(u, axis=1) - u
    # columns: lagged differences, lagged level, response
    X = np.concatenate([u[:, lags - i:m - i] for i in range(1, lags + 1)] + [S[:, lags:], u[:, lags:]], axis=2)
    i = np.arange(lags, m)[None, :]
    at, after = i == b[:, None], i > b[:, None]
    X = np.where(at[..., None], 0.0, X)
    raw = np.sum(X * X, axis=1)
    for g in ([(~at) & (~after), after] if model == "both" else [~at]):
        w = g[..., None].astype(float)
        X = X - w * ((X * w).sum(axis=1) / w.sum(axis=1))[:, None, :]
    N, q = m - lags - 1, lags * n
    G = X.transpose(0, 2, 1) @ X
    if n == 1:
        nu = N - (2 if model == "both" else 1) - 1 - lags
        piv, ok, H = _pivots(G, raw, stop=lags)
        return np.where(ok, H[:, q, q + 1] / np.sqrt(piv[:, q] * piv[:, q + 1] / nu), np.nan)
    full, ok, _ = _pivots(G, raw)
    k = np.r_[np.arange(q), np.arange(q + n, q + 2 * n), np.arange(q, q + n)]            # the response before the levels
    part, ok2, _ = _pivots(G[:, k][:, :, k], raw[:, k])
    return np.where(ok & ok2, N * (np.log(part[:, q:q + n]).sum(axis=1) - np.log(full[:, q + n:]).sum(axis=1)), np.nan)


def _ar(u, lags, first=None):
    """Least squares of u on its own lags, no constant (u has mean zero by construction). Third value: False for a
    path whose lags or residuals have lost rank."""
    m, n = u.shape[1:]
    first = lags if first is None else first
    y = u[:, first:]
    if lags == 0:
        return np.zeros((u.shape[0], 0, n)), y, _pivots(y.transpose(0, 2, 1) @ y, np.sum(y * y, axis=1))[1]
    Z = np.concatenate([u[:, first - i:m - i] for i in range(1, lags + 1)], axis=2)
    X = np.concatenate([Z, y], axis=2)
    G = X.transpose(0, 2, 1) @ X
    ok = _pivots(G, np.sum(X * X, axis=1))[1]
    q = lags * n
    A = np.linalg.solve(np.where(ok[:, None, None], G[:, :q, :q], np.eye(q)), G[:, :q, q:])
    return A, y - Z @ A, ok


def _select(u, pmax, rule):
    """Number of lags by BIC or AIC on common rows, for every path; False where some order cannot be fitted."""
    n, out, good = u.shape[2], [], True
    for p in range(pmax + 1):
        _, e, ok = _ar(u, p, pmax)
        N, good = e.shape[1], good & ok
        with np.errstate(all="ignore"):
            out.append(np.linalg.slogdet(e.transpose(0, 2, 1) @ e / N)[1] + (np.log(N) if rule == "bic" else 2.0) / N * n * n * p)
    return np.argmin(np.array(out), axis=0), good


def _null_paths(mu, u, b, lags, signs):
    """Differences of bootstrap paths: fitted mean plus an autoregression driven by sign-flipped residuals.

    The deviation from the mean is zero at the break row, where the impulse dummy fits the difference
    exactly. With all signs +1 the path is the observed one."""
    A, e, _ = _ar(u, lags)
    e = np.concatenate([u[:, :lags], e], axis=1)
    at = (np.arange(u.shape[1])[None, :] == b[:, None])[..., None]
    e = np.where(at, 0.0, signs[:, :, None] * e)
    if lags == 0:
        return mu + e
    n, v = u.shape[2], np.zeros(e.shape)
    for t in range(e.shape[1]):
        v[:, t] = e[:, t]
        if t >= lags:
            for i in range(lags):
                v[:, t] += np.einsum("bj,bjk->bk", v[:, t - 1 - i], np.broadcast_to(A[:, i * n:(i + 1) * n], (e.shape[0], n, n)))
        v[:, t] = np.where(at[:, t], 0.0, v[:, t])         # the impulse absorbs the whole deviation at the break, as in the fit
    return mu + v


def _max_root(A, n):
    p = A.shape[0] // n
    if p == 0:
        return 0.0
    C = np.zeros((n * p, n * p))
    C[:n] = A.T
    C[n:, :-n] = np.eye(n * (p - 1))
    return float(np.abs(np.linalg.eigvals(C)).max())


def _rows(T, trim):
    return np.arange(int(np.ceil(trim * T - 1e-9)), int(np.ceil((1 - trim) * T - 1e-9))) - 1


def _stat(d, model, lags, date, rows):
    """(statistic, break row) of every path; NaN where a regression has lost rank at any candidate date or lag order.
    date: None (estimated under the null), an int row, or "min"."""
    if isinstance(date, str):
        S = np.array([_lm(d - _null_mean(d, np.full(d.shape[0], r), model), np.full(d.shape[0], r), model, lags) for r in rows])
        return S.min(axis=0), rows[_first_min(S, 1.0)]
    b, ok = _null_date(d, model, rows) if date is None else (np.full(d.shape[0], date), True)
    u = d - _null_mean(d, b, model)
    if not isinstance(lags, tuple):
        return np.where(ok, _lm(u, b, model, lags), np.nan), b
    p, fits = _select(u, lags[1], lags[0])                       # (rule, largest order): chosen on every path
    out = np.empty(d.shape[0])
    for q in np.unique(p):
        i = p == q
        out[i] = _lm(u[i], b[i], model, int(q))
    return np.where(ok & fits, out, np.nan), b


def _diff_scale(d, Y):
    """Standard deviations of the differences; an error if they are constant or lost to rounding."""
    top = _rms(d, "a series is constant")
    sd = (d / top).std(axis=0) * top
    if np.any(sd <= 1e-10 * np.abs(d).max(axis=0)):
        raise ValueError("a series has constant differences")
    if np.any(sd <= 64 * np.finfo(float).eps * np.abs(Y).max(axis=0)):
        raise ValueError("the level of a series is so large that its differences are lost to rounding; subtract a constant first")
    return sd


def _check_residuals(u):
    """u: residuals of the scaled differences (rows x series) under the null."""
    s = u.std(axis=0)
    if np.any(s <= 1e-9):
        raise SingularRegressionError("a series is a broken trend without noise: nothing is left to test")
    if u.shape[1] > 1 and np.linalg.svd(u / s, compute_uv=False)[-1] <= 1e-7 * np.sqrt(u.shape[0]):
        raise SingularRegressionError("the differences of the series are linearly dependent")


# ------------------------------------------------------------------ recommended test
@dataclass
class BreakTestResult:
    """Result of `break_test`. `pvalue` is against stationarity around the broken trend (lower tail
    of the t-ratio, upper tail of the trace); `pvalue_upper` is the other tail for one series.
    If the autoregression fitted under the null is unstable the test is inconclusive: both p-values and
    `reject` are None and `note` says why. Test `r.reject is None` first: `not r.reject` is also true for None."""
    stat: float
    pvalue: float | None
    pvalue_upper: float | None
    reject: bool | None
    level: float
    break_date: int
    model: str
    date_rule: str
    lags: int
    n: int
    length: int
    nsim: int
    lr: float
    level_shift: np.ndarray = field(repr=False, default=None)
    slope_change: np.ndarray = field(repr=False, default=None)
    series_stats: np.ndarray = field(repr=False, default=None)
    note: str = ""

    def __str__(self):
        null = "unit root" if self.n == 1 else f"{self.n} random walks without cointegration"
        rule = {"null": "estimated under the null", "min": "least favourable to the null (Lee-Strazicich)", "known": "given"}[self.date_rule]
        what = "LM t-ratio" if self.n == 1 else "trace statistic"
        out = [f"Break-robust unit-root test. Null: {null}, with a break in {'level and slope' if self.model == 'both' else 'level'} allowed",
               f"  series: {self.n}, observations: {self.length}, lagged differences: {self.lags}",
               f"  first observation after the break: {self.break_date} (0-based), {rule}",
               f"  {what} = {self.stat:.4f}" + ("" if self.pvalue is None else f", p-value = {self.pvalue:.4g} ({self.nsim} sign-flip bootstrap paths)")]
        if self.pvalue is None:
            return "\n".join(out + [f"  inconclusive: {self.note}"])
        if self.n == 1:
            out.append(f"  p-value in the upper tail (explosive side) = {self.pvalue_upper:.4g}")
        out.append(f"  decision at level {self.level:g}: {'rejected' if self.reject else 'not rejected'}")
        return "\n".join(out)


def break_test(Y, model: str = "both", lags="aic", date="null", trim: float = 0.15, nsim: int = 499, level: float = 0.05,
               seed=None, signs=None) -> BreakTestResult:
    """Unit-root test that allows one break in the trend under the null and under the alternative.

    Y      : one series, or a matrix (observations x series) with a common break date.
    model  : "both" (level and slope may break) or "level" (level only; more powerful when true,
             without power when the slope breaks too).
    lags   : lagged differences; a number, or "aic" (default) or "bic", chosen under the null, at most
             floor(8 (T/100)^(1/4)) for one series and half of that for several, and chosen anew on
             every bootstrap path. With date="min" the order chosen on the data is kept on all paths. "aic" is closer to the level when the
             differences have a negative moving average; "bic" has more power when they do not.
    date   : "null" (default), estimated from the differences; "min", the date with the smallest
             statistic (Lee and Strazicich's rule, one series only); or a known date, the 0-based
             position of the first observation after the break.
    trim   : share of the sample at each end that is not searched for a break.
    signs  : optional matrix of +1/-1, one row per path and T - 1 columns; independent fair signs, drawn without looking at Y.

    A regression without full rank, on the data at any candidate date or lag order or on any bootstrap path, stops
    the test with `SingularRegressionError`. Values that differ by rounding count as ties in both tails.

    The p-value is a bootstrap approximation. For one series `lr` is the t-ratio in rank form,
    n log(1 + t^2/df). It is not the value of `lagged_series_test` on the detrended series: the LM
    regression also removes the break terms and the row of the break.
    """
    Y = np.asarray(Y, dtype=float)
    Y = Y[:, None] if Y.ndim == 1 else Y
    if Y.ndim != 2 or Y.shape[1] < 1 or not np.all(np.isfinite(Y)):
        raise ValueError("Y must be a series or a matrix (observations x series) without missing values")
    if model not in _MODELS:
        raise ValueError('model must be "both" or "level"')
    level = _check_level(level)
    if not 0.02 <= trim < 0.5:
        raise ValueError("trim must be at least 0.02 and below 0.5")
    T, n = Y.shape

    def most(L):
        return int(np.floor(8 * (L / 100) ** 0.25) // (1 if n == 1 else 2))
    pmax = most(T)
    if isinstance(lags, str):
        if lags not in ("bic", "aic"):
            raise ValueError('lags must be a number, "bic" or "aic"')
    else:
        lags = pmax = _as_int(lags, "lags", 0)
    rows = _rows(T, trim)

    def short(L):
        r, q = _rows(L, trim), most(L) if isinstance(lags, str) else lags
        return L < 30 or r.size < 3 or r[0] <= q + 2 or L < (n + 1) * (q + 3) * 3
    if short(T):
        need = next((L for L in range(T + 1, 20000) if not short(L)), None)
        raise ValueError(f"series too short for these settings: {T} observations" + (f", need at least {need}" if need else "")
                         + (f" with the lag selection; fixed lags, such as lags=1, need fewer" if isinstance(lags, str) else ""))
    if T < 100:
        warnings.warn(f"length {T}: the test was checked by simulation from length 100 on", CalibrationWarning, stacklevel=2)
    d = np.diff(Y, axis=0)
    sd = _diff_scale(d, Y)
    d = ((d - d[0]) / sd)[None]                                # every fit has the means: a drift changes only the rounding error
    if isinstance(date, str):
        if date not in ("null", "min") or (date == "min" and n > 1):
            raise ValueError('date must be "null", "min" (one series only) or the position of the first observation after the break')
        rule, row = date, (None if date == "null" else "min")
    else:
        row = _as_int(date, "date", pmax + 4, T - 4) - 1
        rule = "known"
    if rule == "known":
        b0 = np.array([row])
    else:
        b0, fits = _null_date(d, model, rows)
        if not fits[0]:
            raise SingularRegressionError("the differences of the series are linearly dependent, or fit a broken trend exactly at one of the dates")
    mu = _null_mean(d, b0, model)
    u = d - mu
    _check_residuals(u[0])
    p = lags
    if isinstance(lags, str):
        p, fits = _select(u, pmax, lags)
        p = int(p[0])
        if not fits[0]:
            raise SingularRegressionError("the lagged differences are collinear, or explain the differences completely")
    if signs is None:
        nsim = _as_int(nsim, "nsim", 1)
        signs = np.random.default_rng(seed).choice(np.array([-1.0, 1.0]), size=(nsim, T - 1))
    else:
        signs = _check_signs(signs, T - 1)
        nsim = signs.shape[0]
    if (nsim + 1) * level < 1:
        raise ValueError(f"{nsim} paths cannot resolve level {level:g}")
    stat, b = _stat(d, model, p, row, rows)
    s = float(stat[0])
    if not np.isfinite(s):
        raise SingularRegressionError("a regression is singular, or fits exactly, on the data; the statistic is not defined")
    pv = pu = None
    note = ""
    if p and _max_root(_ar(u, p)[0][0], n) > 1 + _EXPLOSIVE_TOL:
        note = ("the autoregression fitted to the differences is not stationary, so there are no valid bootstrap paths "
                "(is the series integrated of order two?)")
        warnings.warn("inconclusive: " + note, CalibrationWarning, stacklevel=2)
    else:
        D = _null_paths(mu, u, b0, p, signs)
        again = (lags, pmax) if isinstance(lags, str) and rule != "min" else p
        ref = np.concatenate([_stat(D[i:i + 250], model, again, row, rows)[0] for i in range(0, nsim, 250)])
        if not np.all(np.isfinite(ref)):
            raise SingularRegressionError(f"a regression is singular on {int(np.sum(~np.isfinite(ref)))} of the {nsim} bootstrap paths; "
                                          "no p-value can be given")
        tied = _snap(np.r_[s, ref])
        lo, up = float(np.mean(tied <= tied[0])), float(np.mean(tied >= tied[0]))
        pv, pu = (lo, up) if n == 1 else (up, float("nan"))
    m, bb = T - 1, int(b[0])
    pre = _null_mean(d, b, model)[0]
    slope = (pre[-1] - pre[0]) * sd
    N, nu = m - p - 1, m - p - 1 - (3 if model == "both" else 2) - p
    each = np.array([_lm(d[:, :, [j]] - _null_mean(d[:, :, [j]], b, model), b, model, p)[0] for j in range(n)])
    return BreakTestResult(stat=s, pvalue=pv, pvalue_upper=pu, reject=None if pv is None else pv <= level, level=level, break_date=bb + 1,
                           model=model, date_rule=rule, lags=p, n=n, length=T, nsim=nsim,
                           lr=float(N * np.log1p(s * s / nu)) if n == 1 else s,
                           level_shift=d[0, bb] * sd - pre[-1] * sd, slope_change=slope, series_stats=each, note=note)


# ------------------------------------------------------------------ published procedures
@dataclass
class PublishedBreakResult:
    """Statistic, critical values and decision of a published break test."""
    name: str
    stat: float
    critical: dict
    level: float
    reject: bool
    breaks: list
    details: dict = field(default_factory=dict)
    note: str = ""

    def __str__(self):
        cv = ", ".join(f"{100 * k:g}%: {v:g}" for k, v in self.critical.items())
        out = [self.name, f"  statistic = {self.stat:.4f}; critical values {cv}", f"  break dates (0-based): {self.breaks if self.breaks else 'none'}"]
        out += [f"  {k}: {v}" for k, v in self.details.items()]
        out += [f"  decision at level {self.level:g}: {'rejected' if self.reject else 'not rejected'}"]
        return "\n".join(out + ([f"  note: {self.note}"] if self.note else []))


_ZA_NOTE = "a break under the unit root also leads to rejection; use break_test if that is possible"


def _level_key(level):
    level = _check_level(level)
    if level not in (0.01, 0.05, 0.10):
        raise ValueError("published critical values exist for levels 0.01, 0.05 and 0.10")
    return level


def _za(x, model, lags):
    """Zivot-Andrews minimum t-ratio over all dates; same regressions as ur.za of the R package urca."""
    T = x.size
    _diff_scale(np.diff(x)[:, None], x[:, None])
    # every model has a constant and a trend: a level and a drift are removed first, so that the limits below do not depend on them
    line = np.linalg.qr(np.column_stack([np.ones(T), np.arange(T) / T]))[0]
    x = x - x[0]
    x = x - line @ (line.T @ x)
    x = x / _rms(np.diff(x))
    dx = np.diff(x)
    t = np.arange(lags + 1, T)
    base = np.column_stack([np.ones(t.size), t / T] + [dx[t - 1 - i] for i in range(1, lags + 1)])
    Q = _qr_checked(base, "Zivot-Andrews regression")[0]
    out = lambda A: A - Q @ (Q.T @ A)
    y, lev = out(dx[t - 1]), out(x[t - 1])
    # a ramp from lags + 2 on is a straight line on the retained rows, so models with a slope start one later
    tb = np.arange(lags + (2 if model == "level" else 3), T - 2)
    raw, A = [], []
    if model in ("level", "both"):
        raw.append((t[:, None] >= tb).astype(float))
    if model in ("trend", "both"):
        raw.append(np.maximum(t[:, None] - tb + 1, 0) / T)
    A, full = [out(a) for a in raw], np.ones(tb.size, bool)
    syy, sxy, sxx = np.full(tb.size, y @ y), np.full(tb.size, lev @ y), np.full(tb.size, lev @ lev)
    for j, a in enumerate(A):
        if j:
            a = a - A[0] * (np.sum(a * A[0], axis=0) / np.sum(A[0] ** 2, axis=0))
        q = np.sum(a * a, axis=0)
        ok = q > _PIVOT_TOL * np.sum(raw[j] ** 2, axis=0)       # break term independent of trend, lags and the other term
        full, q = full & ok, np.where(ok, q, 1.0)
        ay, al = a.T @ y, a.T @ lev
        syy, sxy, sxx = syy - ay ** 2 / q, sxy - ay * al / q, sxx - al ** 2 / q
    nu = t.size - base.shape[1] - len(A) - 1
    y0, x0 = np.sum(dx[t - 1] ** 2), np.sum(x[t - 1] ** 2)      # sizes before any projection
    if y @ y <= _PIVOT_TOL * y0 or lev @ lev <= _PIVOT_TOL * x0:
        raise SingularRegressionError("nothing is left of the series after the trend and the lagged differences: no test is possible")
    with np.errstate(all="ignore"):
        rss = syy - sxy ** 2 / sxx
    full &= sxx > _PIVOT_TOL * x0                          # and the lagged level independent of them all
    if not full.any():
        raise SingularRegressionError("no candidate break date gives a full-rank regression")
    tb, sxy, sxx, rss = tb[full], sxy[full], sxx[full], rss[full]
    for c in np.flatnonzero((rss < 1e-8 * y0) | (sxx < 1e-8 * x0)):
        # differences of nearly equal sums: fit these dates again from the design
        i = int(tb[c]) - (lags + (2 if model == "level" else 3))
        D = np.column_stack([base] + [a[:, i] for a in raw])
        lv = x[t - 1] - D @ np.linalg.lstsq(D, x[t - 1], rcond=None)[0]
        ry = dx[t - 1] - D @ np.linalg.lstsq(D, dx[t - 1], rcond=None)[0]
        sxy[c], sxx[c] = lv @ ry, lv @ lv
        if sxx[c] <= _PIVOT_TOL * x0:                      # the fast sum had only rounding error left
            continue
        e = ry - lv * (sxy[c] / sxx[c])
        rss[c] = e @ e
    kept = sxx > _PIVOT_TOL * x0
    if not kept.any():
        raise SingularRegressionError("no candidate break date gives a full-rank regression")
    tb, sxy, sxx, rss = tb[kept], sxy[kept], sxx[kept], rss[kept]
    if not np.all(np.isfinite(rss)) or rss.min() <= _PIVOT_TOL * y0:
        raise SingularRegressionError("a broken trend fits the series exactly at one of the dates: no test is possible")
    st = sxy / np.sqrt(rss / nu * sxx)
    k = int(_first_min(st, 1.0))
    return float(st[k]), int(tb[k])


def za_test(x, model: str = "both", lags: int = 0, level: float = 0.05) -> PublishedBreakResult:
    """Zivot and Andrews (1992): smallest Dickey-Fuller t-ratio over break dates; model "level", "trend" or "both".

    Its null has no break. If a break accompanies the unit root it rejects far too often."""
    x, level, lags = _as_series(x), _level_key(level), _as_int(lags, "lags", 0)
    if model not in ZA_CRITICAL:
        raise ValueError('model must be "level", "trend" or "both"')
    if x.size < 20 + 4 * lags:
        raise ValueError("series too short")
    s, b = _za(x, model, lags)
    cv = dict(ZA_CRITICAL[model])
    return PublishedBreakResult(f"Zivot-Andrews test, break in {'level and slope' if model == 'both' else model}", s, cv, level,
                                s < cv[level], [b], {"lagged differences": lags}, _ZA_NOTE)


def za_lagged_test(x, model: str = "trend", lags: int = 0, k: int = 3, p: int = 1, level: float = 0.05,
                   cutoff: float = 20.09299) -> PublishedBreakResult:
    """Algorithm 2 of Herranz (2016): reject if Zivot-Andrews rejects or the lagged-series statistic is at least `cutoff`.

    `stat` is the Zivot-Andrews statistic, which a drift does not change. The lagged-series statistic has a constant only, as
    in the thesis, so a drift changes it and with it the decision; a drift of about 1e8 shocks per date is refused."""
    cutoff = _check_cutoff(cutoff)
    r = za_test(x, model, lags, level)
    lr = lagged_series_test(x, k=k, p=p).statistic
    r.name = "ZA-lagged-series test (Herranz 2016, Algorithm 2)"
    r.details = {"lagged-series statistic": round(float(lr), 4), "cutoff": cutoff}
    r.reject = bool(r.reject or lr >= cutoff)
    return r


def bai_perron(x, h: float = 0.15, max_breaks: int = 5) -> list:
    """Break dates of the regression of x_t on 1, t, x_{t-1}: least squares partitions, number by BIC (Bai and Perron 2003).

    Dates are 0-based positions of the first observation whose predecessor also belongs to the new regime."""
    x = _as_series(x)
    T, m = x.size, x.size - 1
    max_breaks = _as_int(max_breaks, "max_breaks", 0)
    if not np.isscalar(h) or not 0 < h <= 0.5:
        raise ValueError("h, the smallest share of the sample in a segment, must be above 0 and at most 0.5")
    w = _as_int(int(h * m), "minimum segment length", 5)
    X = np.column_stack([np.ones(T), np.arange(T) / T])
    _diff_scale(np.diff(x)[:, None], x[:, None])
    x = x / _rms(np.diff(x))
    x = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    x = x / np.diff(x).std()
    R = np.full((m, m), np.inf)
    for i in range(m - w + 1):
        t, a, z = np.arange(m - i) / T, x[i:m] - x[i], x[i + 1:] - x[i]
        k = np.arange(1.0, m - i + 1)
        c = lambda u, v: np.cumsum(u * v) - np.cumsum(u) * np.cumsum(v) / k
        with np.errstate(all="ignore"):
            tt, ta, tz, aa, az, zz = c(t, t), c(t, a), c(t, z), c(a, a), c(a, z), c(z, z)
            v = aa - ta ** 2 / tt
            # a segment whose lagged level is constant or a straight line has the trend as its only regressor
            v = np.where(v > _PIVOT_TOL * np.cumsum(a * a), v, np.inf)
            r = zz - tz ** 2 / tt - (az - ta * tz / tt) ** 2 / v
        if i == 0:
            tss = zz[-1]
        R[i, i + w - 1:] = np.maximum(r[w - 1:], 0)
    F, P = [R[0]], [None]
    for k in range(1, max_breaks + 1):
        if (k + 1) * w > m:
            break
        f, q = np.full(m, np.inf), np.zeros(m, int)
        for j in range((k + 1) * w - 1, m):
            c = np.arange(k * w - 1, j - w + 1)
            v = F[k - 1][c] + R[c + 1, j]
            q[j] = c[_first_min(v)]
            f[j] = v.min()
        F.append(f)
        P.append(q)
    if min(f[m - 1] for f in F) <= _PIVOT_TOL * tss:
        raise SingularRegressionError("a segmented trend fits the series exactly: no dates can be chosen")
    k = int(np.argmin([m * np.log(f[m - 1] / m) + np.log(m) * 4 * (i + 1) for i, f in enumerate(F)]))
    out, j = [], m - 1
    while k:
        j = int(P[k][j])
        out.append(j + 2)
        k -= 1
    return out[::-1]


def hbpza_test(x, h: float = 0.15, level: float = 0.05) -> PublishedBreakResult:
    """Hybrid Bai-Perron Zivot-Andrews test (Herranz 2016, Section 2.4): length-weighted mean of the
    Zivot-Andrews (trend) statistics of the Bai-Perron segments; at most the first three breaks are used.

    Critical values: Table 4 of Herranz, Gentle and Wang (2017), simulated at length 1000 for designs with
    0, 1 and 2 breaks. Here the row is chosen by the number of breaks *estimated*, and the last row also serves
    for three or more: a choice of this package, which those simulations do not cover."""
    x, level = _as_series(x), _level_key(level)
    if x.size < 100:
        raise ValueError("at least 100 observations are needed")
    br = bai_perron(x, h)
    e = [0] + br[:3] + [x.size]
    seg = [_za(x[a:b], "trend", 0)[0] for a, b in zip(e[:-1], e[1:])]
    s = float(sum((b - a) / x.size * v for a, b, v in zip(e[:-1], e[1:], seg)))
    cv = dict(HBPZA_CRITICAL[min(len(br), 2)])
    return PublishedBreakResult("Hybrid Bai-Perron Zivot-Andrews test (Herranz 2016)", s, cv, level, s < cv[level], br,
                                {"dates used": br[:3], "segment statistics": ", ".join(f"{v:.3f}" for v in seg)},
                                "critical values depend on the size of the break; no single set is exact")


def segment_adf_test(x, lags: int = 0, h: float = 0.15, level: float = 0.05) -> list:
    """Hybrid Bai-Perron ADF procedure (HBPADF; Herranz 2016, Section 2.5): Dickey-Fuller test with trend in every
    Bai-Perron segment. Returns one dict per segment: start, end (0-based, inclusive), stat, pvalue, order ("I(0)" or "I(1)").

    A description of the segments, not a test with a joint level: p-values ignore that the dates were estimated. They come
    from tables for lengths 50 to 2000; a shorter segment is given the values for length 50, with a `CalibrationWarning`.
    `level` must lie between 0.001 and 0.999, where the tables are censored."""
    from .hybrid import MIN_TABLE_LENGTH, _cdf, _clip
    x, level = _as_series(x), _check_level(level)
    _check_table_level(level, "use another level")
    e = [0] + bai_perron(x, h) + [x.size]
    if min(np.diff(e)) < MIN_TABLE_LENGTH:
        warnings.warn(f"the shortest segment has {min(np.diff(e))} observations: p-values below length {MIN_TABLE_LENGTH} are those of the "
                      f"table for {MIN_TABLE_LENGTH} and only rough", CalibrationWarning, stacklevel=2)
    out = []
    for a, b in zip(e[:-1], e[1:]):
        t, _, _, n = adf_tau(x[a:b], lags, "trend")
        p = float(_clip(_cdf(t, "tau_trend", n)))
        out.append({"start": a, "end": b - 1, "stat": t, "pvalue": p, "order": "I(0)" if p <= level else "I(1)"})
    return out


# ------------------------------------------------------------------ threshold reversion
@dataclass
class ThresholdResult:
    """Result of `threshold_test`."""
    stat: float
    pvalue: float
    reject: bool
    level: float
    band: tuple
    slopes: tuple
    nsim: int
    note: str = ""

    def __str__(self):
        return "\n".join(["Threshold test. Null: random walk without drift; alternative: reversion outside a band",
                          f"  largest F = {self.stat:.4f}, p-value = {self.pvalue:.4g} ({self.nsim} sign flips)",
                          f"  band at the maximum: [{self.band[0]:.4g}, {self.band[1]:.4g}]; slopes below and above: {self.slopes[0]:.4f}, {self.slopes[1]:.4f}",
                          f"  decision at level {self.level:g}: {'rejected' if self.reject else 'not rejected'}"] + ([f"  note: {self.note}"] if self.note else []))


def _band_score(X, qs):
    """Largest partial R^2 over the bands [q, 1 - q], for paths in rows; the band index and the slopes of every band.

    For a fixed length R^2 orders fits as F does and stays bounded. A band whose two regressors are not
    linearly independent on a path scores zero there, and so does a path without a usable band. The same
    rule holds for the data and the copies, so that they stay exchangeable."""
    d, z = np.diff(X, axis=1), X[:, :-1]
    y = d - d.mean(axis=1, keepdims=True)
    syy, span, score, sl = np.sum(y * y, axis=1), np.sum((z - z.mean(axis=1, keepdims=True)) ** 2, axis=1), [], []
    for q in qs:
        lo, hi = np.quantile(z, [q, 1 - q], axis=1)
        a, c = np.minimum(z - lo[:, None], 0), np.maximum(z - hi[:, None], 0)
        a, c = a - a.mean(axis=1, keepdims=True), c - c.mean(axis=1, keepdims=True)
        aa, cc = np.sum(a * a, axis=1), np.sum(c * c, axis=1)
        ok = (aa > 1e-10 * span) & (cc > 1e-10 * span) & (syy > 1e-10 * np.sum(d * d, axis=1))
        # QR step: the part of c orthogonal to a shows the rank without a determinant
        r = np.sum(a * c, axis=1) / np.where(ok, aa, 1.0)
        c = c - r[:, None] * a
        ee = np.sum(c * c, axis=1)
        ok &= ee > 1e-10 * cc
        ay, ey = np.sum(a * y, axis=1), np.sum(c * y, axis=1)
        aa, ee, sy = (np.where(ok, v, 1.0) for v in (aa, ee, syy))
        b2 = np.where(ok, ey / ee, 0.0)
        b1 = np.where(ok, ay / aa - r * b2, 0.0)
        score.append(np.clip(np.where(ok, (ay ** 2 / aa + ey ** 2 / ee) / sy, 0.0), 0.0, 1.0))
        sl.append((b1, b2, ok))
    score = np.array(score)
    return score.max(axis=0), np.argmax(score, axis=0), sl


def threshold_test(x, quantiles=None, nsim: int = 999, level: float = 0.05, seed=None, signs=None) -> ThresholdResult:
    """Random walk without drift against reversion outside a band (three-regime SETAR alternative).

    The differences are regressed on a constant and on the distances of x_{t-1} below and above a band; the
    band runs from the q-th to the (1-q)-th quantile, and the largest F over q in `quantiles` (default
    0.10, 0.15, ..., 0.45) is the statistic. The p-value counts sign-flipped copies of the differences and
    is valid in finite samples if the increments are independent and symmetric about zero. It is not
    valid with drift or serially dependent increments. The F is two-sided: check the sign of the slopes.
    `signs`, a matrix of +1 and -1 with one row per copy, replaces the random signs. The p-value is valid only if its rows are
    independent draws of independent fair signs, made without looking at x; this is not checked.
    With many tied levels some bands cannot be fitted and are left out on that path; if none can be
    fitted to the data the p-value is one and `note` says that the sample is uninformative.
    """
    x, level = _as_series(x), _check_level(level)
    if x.size < 50:
        raise ValueError("at least 50 observations are needed")
    qs = np.arange(10, 50, 5) / 100 if quantiles is None else np.asarray(quantiles, dtype=float)
    if qs.ndim != 1 or qs.size == 0 or not np.all((qs > 0.02) & (qs < 0.5)):
        raise ValueError("quantiles must lie between 0.02 and 0.5")
    d = np.diff(x)
    if signs is None:
        nsim = _as_int(nsim, "nsim", 1)
        signs = np.random.default_rng(seed).choice(np.array([-1.0, 1.0]), size=(nsim, d.size))
    else:
        signs = _check_signs(signs, d.size)
        nsim = signs.shape[0]
    d = d / _rms(d)
    D = np.vstack([d, signs * d])
    P = np.concatenate([np.zeros((nsim + 1, 1)), np.cumsum(D, axis=1)], axis=1)
    R2, k, sl = _band_score(P, qs)
    pv = float(np.mean(R2 >= R2[0] - 1e-10))
    none = not any(ok[0] for _, _, ok in sl)
    F = float("nan") if none else float("inf") if R2[0] >= 1 - 1e-12 else float(R2[0] / 2 / ((1 - R2[0]) / (d.size - 3)))
    q = qs[k[0]]
    band = tuple(float(v) for v in np.quantile(x[:-1], [q, 1 - q]))
    return ThresholdResult(F, pv, pv <= level, level, band, (float(sl[k[0]][0][0]), float(sl[k[0]][1][0])), nsim,
                           "" if not none else "the differences do not vary: the sample is uninformative" if d.std() <= 1e-5 else
                           "too many tied levels: no band can be fitted, the sample is uninformative")
