"""The ERS-lagged-series unit-root test (Herranz, 2016, Section 2.3) and its ingredients.

The lagged-series statistic is two-sided but has less power than the tests of Elliott, Rothenberg
and Stock (1996, "ERS") in the lower tail (stationary alternatives); the ERS tests are one-sided
and have no power in the upper tail (explosive alternatives). `ers_lagged_test` joins them: an ERS
test looks at the lower tail, the lagged-series statistic at the upper tail.

Two rules are offered.

* ``rule="thesis"`` is Algorithm 1 of the thesis: keep the unit root if the ERS test does not
  reject and the lagged-series statistic is below the fixed cutoff 20.09299. The cutoff is
  unsigned and fixed, so the rule has no stated size.
* ``rule="calibrated"`` (default) gives the lagged-series statistic the sign of the augmented
  Dickey-Fuller slope. Under the null the signed root sign(slope) * sqrt(statistic) has the limit
  law of the Dickey-Fuller t-ratio, so its upper tail gives a test of a chosen level. The overall
  level is split between the two tails (Bonferroni).

`ers_test` gives the two ERS statistics on their own (point-optimal P-test and DF-GLS).

Calibration. The tabulated p-values are for Gaussian random walks without lagged differences at
lengths 50 to 2000. They are approximations when lags are fitted and for short series: with them
the calibrated rule rejected about 5% of random walks at length 200, up to 6.6% at length 100 and
up to 11% at length 50 (trend, lag chosen by BIC), for a nominal 5% (replication/split_rule_size.py).
Tabulated p-values are refused below length 50 and come with a `CalibrationWarning` below length
100, or below 200 when a trend is fitted. ``pvalue="simulate"`` recomputes both statistics on
Gaussian random walks of the same length with the same settings; each of its two p-values is then
a valid Monte Carlo p-value for Gaussian random walks, and the rule's size is at most the level by
Bonferroni; in the same study it was between 4.6% and 5.3% at every length from 25 to 200.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ._tables_ers import ERS_PROBS, ERS_SIZES, ERS_TABLES
from .core import (SingularRegressionError, SHORT_SERIES, CalibrationWarning, _as_int, _as_series, _check_det, _at_most, _check_cutoff, _check_kp, _check_level, _check_table_level,
                   _det_cols, _lag_stat, _ls, _neg_n_log, _p_text, _rejects, _rms, _standardize, adf_tau)

__all__ = ["gls_detrend", "ers_test", "ers_lagged_test", "signed_root", "ers_critical_values",
           "ERSResult", "ERSLaggedResult", "THESIS_CUTOFF"]

_CBAR = {"const": -7.0, "trend": -13.5}
THESIS_CUTOFF = 20.09299
MIN_TABLE_LENGTH = 50
_LEVELS = (0.10, 0.05, 0.01)
_P_FLOOR = 0.001


def _check_ers_det(det) -> None:
    if not isinstance(det, str) or det not in _CBAR:
        raise ValueError('det must be "const" or "trend" for the ERS tests')


def _check_choice(value, allowed, name):
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}")


def _gls(xs: np.ndarray, det: str) -> dict:
    """GLS detrending of a standardized series (mean zero, unit root-mean-square difference)."""
    L = xs.size
    a = 1.0 + _CBAR[det] / L
    z = _det_cols(L, det)

    def quasi(r):
        xa = np.concatenate([xs[:1], xs[1:] - r * xs[:-1]])
        za = np.vstack([z[:1], z[1:] - r * z[:-1]])
        b, e, _ = _ls(za, xa, "GLS detrending regression")
        return b, float(e @ e)

    b, s_a = quasi(a)
    _, s_1 = quasi(1.0)
    return {"detrended": xs - z @ b, "a": a, "coef": b, "ssr_a": s_a, "ssr_1": s_1}


def gls_detrend(x, det: str = "const") -> dict:
    """Local-to-unity GLS detrending of Elliott, Rothenberg and Stock (1996).

    With a = 1 + c/L (c = -7 for a constant, -13.5 for a constant and trend; L observations) the
    series and the deterministic terms z_t are quasi-differenced, (x_1, x_2 - a x_1, ...), and
    regressed on each other. Returns the detrended series x_t - b'z_t, a, the coefficients b, and
    the residual sums of squares S(a) and S(1) of that regression at a and at 1, all in the units
    of x.
    """
    _check_ers_det(det)
    x = _as_series(x)
    if x.size < 5:
        raise ValueError("series too short")
    s = float(_rms(np.diff(x)))
    g = _gls(_standardize(x, det), det)
    coef = g["coef"] * s
    coef[0] += x.mean()
    return {"detrended": g["detrended"] * s, "a": g["a"], "coef": coef,
            "ssr_a": g["ssr_a"] * s * s, "ssr_1": g["ssr_1"] * s * s}


def _adf_design(x: np.ndarray, q: int, det: str):
    dx = np.diff(x)
    y, lev = dx[q:], x[q:-1]
    X = np.column_stack([lev, _det_cols(y.shape[0], det)] + [dx[q - i:dx.shape[0] - i] for i in range(1, q + 1)])
    return y, X


def _bic_lag(x: np.ndarray, max_lags: int, det: str) -> int:
    """Number of lagged differences (0..max_lags) minimising BIC on a common sample."""
    m = x.size - 1 - max_lags
    best, best_q = np.inf, 0
    for q in range(max_lags + 1):
        y, X = _adf_design(x, q, det)
        y, X = y[-m:], X[-m:]
        _, e, _ = _ls(X, y, "lag-selection regression")
        if not e @ e / (m - X.shape[1]) > 1e-24 * (y @ y):
            raise SingularRegressionError("lag-selection regression: the residual variance is zero (exact fit)")
        bic = m * np.log(e @ e / m) + X.shape[1] * np.log(m)
        if bic < best - 1e-12:
            best, best_q = bic, q
    return best_q


def _resolve_lags(lags, max_lags):
    if isinstance(lags, str):
        if lags != "bic":
            raise ValueError('lags must be a non-negative integer or "bic"')
        return None, _as_int(max_lags, "max_lags", 0)
    q = _as_int(lags, "lags", 0)
    return q, q


def _ers_stat(xs: np.ndarray, type: str, det: str, lags, max_lags: int):
    """(statistic, lags used, a, long-run variance or nan) for a standardized series."""
    g = _gls(xs, det)
    if not np.sum(g["detrended"] ** 2) > 1e-22 * np.sum(xs * xs):
        raise SingularRegressionError("the deterministic terms explain the series completely")
    if type == "dfgls":
        xd = g["detrended"]
        q = _bic_lag(xd, max_lags, "none") if lags is None else lags
        return adf_tau(xd, q, "none")[0], q, g["a"], float("nan")
    q = _bic_lag(xs, max_lags, det) if lags is None else lags
    y, X = _adf_design(xs, q, det)
    coef, e, _ = _ls(X, y, "long-run variance regression")
    s2 = e @ e / (y.shape[0] - X.shape[1])
    denom = 1.0 - np.sum(coef[X.shape[1] - q:]) if q > 0 else 1.0
    if not s2 > 1e-24 * (y @ y) or abs(denom) < 1e-8:
        raise SingularRegressionError("long-run variance estimate is zero or undefined")
    lrv = float(s2 / denom ** 2)
    return float((g["ssr_a"] - g["a"] * g["ssr_1"]) / lrv), q, g["a"], lrv


def _row(key: str, n: float) -> np.ndarray:
    """Quantiles at sample size n: linear in 1/n between the tabulated sizes, clamped at the ends."""
    tab = np.asarray(ERS_TABLES[key])
    u = 1.0 / np.asarray(ERS_SIZES, dtype=float)          # decreasing
    v = min(max(1.0 / n, u[-1]), u[0])
    j = int(np.searchsorted(-u, -v, side="left"))
    if j == 0:
        return tab[0]
    w = (u[j - 1] - v) / (u[j - 1] - u[j])
    return (1 - w) * tab[j - 1] + w * tab[j]


def _cdf(stat: float, key: str, n: float) -> float:
    return float(np.round(np.interp(stat, _row(key, n), ERS_PROBS, left=0.0, right=1.0), 12))


def _clip(p: float) -> float:
    return float(min(max(p, _P_FLOOR), 1 - _P_FLOOR))


def ers_critical_values(type: str = "ptest", det: str = "const", nobs: int = 2000) -> dict:
    """10%, 5% and 1% critical values of an ERS statistic (reject for values below them).

    From simulated Gaussian random walks without lagged differences, at lengths 50, 100, 200, 500
    and 2000, interpolated linearly in 1/nobs and held constant outside that range."""
    _check_ers_det(det)
    _check_choice(type, ("ptest", "dfgls"), "type")
    q = _row(f"{type}_{det}", _as_int(nobs, "nobs", 1))
    return {lev: float(np.interp(lev, ERS_PROBS, q)) for lev in _LEVELS}


@dataclass
class ERSResult:
    statistic: float
    pvalue: float
    type: str
    det: str
    lags: int
    nobs: int
    a: float
    long_run_variance: float
    critical: dict
    pvalue_method: str

    @property
    def tabulated(self) -> bool:
        return not self.pvalue_method.startswith("simulated,")

    def reject(self, level: float = 0.05) -> bool:
        return _rejects(self.pvalue, level, self.tabulated)

    def __str__(self) -> str:
        name = {"ptest": "point-optimal P-test", "dfgls": "DF-GLS t-ratio"}[self.type]
        cv = ", ".join(f"{int(100 * a)}%: {v:.2f}" for a, v in self.critical.items())
        return "\n".join([
            f"Elliott-Rothenberg-Stock unit-root test: {name}",
            f"  deterministic terms: {self.det}, lagged differences: {self.lags}, observations: {self.nobs}",
            f"  statistic = {self.statistic:.4f}, p-value {_p_text(self.pvalue, self.tabulated)} ({self.pvalue_method})",
            f"  critical values (reject below): {cv}",
        ])


def _table_checks(length: int, what: str, det: str) -> None:
    """Tabulated p-values: refused below length 50; warning below 100, and below 200 with a trend."""
    if length < MIN_TABLE_LENGTH:
        raise ValueError(f"tabulated p-values for {what} start at length {MIN_TABLE_LENGTH}; "
                         f'this series has {length} observations: use pvalue="simulate"')
    if length < (2 * SHORT_SERIES if det == "trend" else SHORT_SERIES):
        warnings.warn(f"tabulated p-values for {what} at length {length} are rough: with them and lag selection the split "
                      "rule rejected 6% to 11% of random walks at lengths 50 to 100 for a nominal 5% "
                      '(guide, table of sizes); use pvalue="simulate"', CalibrationWarning, stacklevel=3)


def ers_test(x, type: str = "ptest", det: str = "const", lags="bic", max_lags: int = 4,
             pvalue: str = "table", nsim: int = 2000, seed=None) -> ERSResult:
    """Unit-root tests of Elliott, Rothenberg and Stock (1996). Null: unit root; alternative: stationary.

    type : "ptest", the feasible point-optimal statistic [S(a) - a S(1)] / w2, with S(.) the residual
        sums of squares of `gls_detrend` and w2 the autoregressive estimate of the long-run variance
        of the differences, s2 / (1 - sum of the lag coefficients)^2, from the regression of dx_t on
        x_{t-1}, the deterministic terms and `lags` lagged differences; or "dfgls", the Dickey-Fuller
        t-ratio (no deterministic terms) of the GLS-detrended series.
    det : "const" or "trend" (constant and linear trend).
    lags : number of lagged differences, or "bic" to choose it in 0..max_lags.
    pvalue : "table" (simulated null law for the series length, without lagged differences; refused
        below length 50, with a warning below 100, or 200 with a trend) or "simulate" (`nsim` Gaussian random walks of the
        same length, same settings, lag choice included).
    Both statistics reject for small values.
    """
    _check_ers_det(det)
    _check_choice(type, ("ptest", "dfgls"), "type")
    _check_choice(pvalue, ("table", "simulate"), "pvalue")
    x = _as_series(x)
    fixed, mx = _resolve_lags(lags, max_lags)
    if x.size < 2 * mx + 12:
        raise ValueError("series too short for this number of lags")
    if pvalue == "table":
        _table_checks(x.size, "the ERS statistics", det)
    stat, q, a, lrv = _ers_stat(_standardize(x, det), type, det, fixed, mx)
    if pvalue == "table":
        pv, method = _clip(_cdf(stat, f"{type}_{det}", x.size)), "tabulated null law, no lagged differences"
    else:
        nsim = _as_int(nsim, "nsim", 1)
        rng = np.random.default_rng(seed)
        sims = np.array([_ers_stat(_standardize(np.cumsum(rng.standard_normal(x.size)), det), type, det, fixed, mx)[0]
                         for _ in range(nsim)])
        pv, method = float((1 + np.sum(sims <= stat)) / (nsim + 1)), f"simulated, {nsim} Gaussian random walks"
    return ERSResult(statistic=stat, pvalue=pv, type=type, det=det, lags=q, nobs=x.size, a=a,
                     long_run_variance=lrv, critical=ers_critical_values(type, det, x.size), pvalue_method=method)


def _signed(xs: np.ndarray, k: int, p: int, det: str) -> dict:
    eig, n, comp = _lag_stat(xs, k, p, det)
    stat = _neg_n_log(n, comp[1])
    try:
        t, slope, nu, _ = adf_tau(xs, k + p, det, nobs=n)
    except (ValueError, np.linalg.LinAlgError) as err:
        kind = SingularRegressionError if isinstance(err, SingularRegressionError) else ValueError
        raise kind(f"the regression that signs the statistic (Dickey-Fuller with k + p = {k + p} lagged "
                         f"differences on {n} observations) cannot be estimated: {err}") from None
    return {"statistic": stat, "adf_t": t, "adf_slope": slope, "adf_lags": k + p,
            "root": float(np.sign(t) * np.sqrt(stat)), "nobs": n, "df": nu}


def signed_root(x, k: int = 3, p: int = 1, det: str = "const") -> dict:
    """Lagged-series statistic with the sign of the augmented Dickey-Fuller slope.

    Returns the statistic LR, the t-ratio of the Dickey-Fuller regression with k + p lagged
    differences (the longest lag in the pair regression; same observations), and
    root = sign(t) * sqrt(LR). Under the null, root has the limit law of the Dickey-Fuller t-ratio.
    With p = k - 1, LR = n log(1 + t^2 / df) exactly, so root is an increasing function of t.
    Stops with an error if the signing regression has no more observations than coefficients.
    """
    x = _as_series(x)
    _check_det(det)
    k, p = _check_kp(k, p)
    if x.size < k + p + 1 + 10 + 4 * (p + 1):
        raise ValueError("series too short for this k and p")
    return _signed(_standardize(x, det), k, p, det)


def _upper_pvalue(root: float, det: str, n: int) -> float:
    return _clip(round(1.0 - _cdf(root, f"tau_{det}", n), 12))


@dataclass
class ERSLaggedResult:
    decision: str
    unit_root: bool
    tail: str | None
    pvalue: float
    level: float
    rule: str
    ers: ERSResult
    lagged_statistic: float
    signed_root: float
    adf_t: float
    pvalue_left: float
    pvalue_right: float
    right_share: float
    k: int
    p: int
    det: str
    det_lagged: str
    cutoff: float
    pvalue_method: str

    def __str__(self) -> str:
        tab = not self.pvalue_method.startswith("simulated,")
        lines = [f"ERS-lagged-series unit-root test ({self.rule} rule), level {self.level:g}",
                 f"  lower tail: ERS {self.ers.type}, deterministic terms {self.det}, lags {self.ers.lags}: "
                 f"statistic = {self.ers.statistic:.4f}, p-value {_p_text(self.pvalue_left, tab)}",
                 f"  upper tail: lagged-series statistic (k = {self.k}, p = {self.p}, {self.det_lagged}) = "
                 f"{self.lagged_statistic:.4f}"]
        if self.rule == "thesis":
            lines.append(f"    fixed, unsigned cutoff {self.cutoff:g} (Herranz 2016, Algorithm 1); no stated size")
        else:
            lines.append(f"    signed root = {self.signed_root:.4f} (sign from the Dickey-Fuller regression with "
                         f"{self.k + self.p} lagged differences), upper-tail p-value {_p_text(self.pvalue_right, tab)}")
            lines.append(f"  level split: {1 - self.right_share:g} lower tail, {self.right_share:g} upper tail; "
                         f"combined p-value {_p_text(self.pvalue, False)} ({self.pvalue_method})")
        lines.append(f"  decision: {self.decision}")
        return "\n".join(lines)


def ers_lagged_test(x, k: int = 3, p: int = 1, det: str = "const", ers: str = "ptest", lags="bic",
                    max_lags: int = 4, level: float = 0.05, right_share: float = 0.2,
                    rule: str = "calibrated", det_lagged: str | None = None, cutoff: float = THESIS_CUTOFF,
                    pvalue: str = "table", nsim: int = 2000, seed=None) -> ERSLaggedResult:
    """ERS test in the lower tail joined with the lagged-series statistic in the upper tail.

    rule : "calibrated" (default). The unit root is rejected in the lower tail if the ERS p-value is
        at most (1 - right_share) * level, and in the upper tail if the upper-tail p-value of the
        signed root (see `signed_root`) is at most right_share * level. The combined p-value is
        min(1, p_left / (1 - right_share), p_right / right_share). If both p-values are valid the
        size is at most `level` (Bonferroni); whether they are is a matter of calibration, below.
        "thesis": Algorithm 1 of Herranz (2016). The unit root is kept if the ERS test does not
        reject at `level` and the lagged-series statistic is below `cutoff` (20.09299, chosen in the
        thesis by simulation at length 1000). The cutoff is unsigned and fixed, so this rule has no
        combined p-value and no stated size.
    k, p : lag and lagged differences of the lagged-series statistic.
    det : "const" or "trend", for the ERS test.
    det_lagged : deterministic terms of the lagged-series statistic; default: the same as `det`.
        (The thesis tables use det="trend" with det_lagged="const". With the calibrated rule a
        constant-only upper tail is valid only if the series has no drift under the null.)
    ers, lags, max_lags : passed to `ers_test`.
    pvalue : "table": tabulated laws for Gaussian random walks without lagged differences. They are
        approximations here (lags are fitted): refused below length 50, a warning below 100
        (below 200 with a trend).
        "simulate": both statistics are recomputed on `nsim` Gaussian random walks of the same
        length with the same settings; each p-value is then exact for Gaussian random walks.

    `tail` is "lower", "upper" or None. A rejection in the lower tail is what a stationary root
    produces and one in the upper tail what an explosive root produces, but the result names the
    tail, not the cause: with a trend the upper critical point of the signed root is negative, and
    seasonal or moving-average dependence can produce either rejection. `unit_root` is True when
    the unit root is not rejected.
    """
    _check_ers_det(det)
    det_lagged = det if det_lagged is None else det_lagged
    _check_det(det_lagged)
    _check_choice(rule, ("calibrated", "thesis"), "rule")
    _check_choice(ers, ("ptest", "dfgls"), "ers")
    _check_choice(pvalue, ("table", "simulate"), "pvalue")
    level = _check_level(level)
    right_share = _check_level(right_share, "right_share")
    k, p = _check_kp(k, p)
    x = _as_series(x)
    fixed, mx = _resolve_lags(lags, max_lags)
    if x.size < max(2 * mx + 12, k + p + 1 + 10 + 4 * (p + 1)):
        raise ValueError("series too short for these settings")
    cutoff = _check_cutoff(cutoff)
    smallest = level if rule == "thesis" else level * min(right_share, 1 - right_share)
    if pvalue == "table":
        if smallest < _P_FLOOR * (1 - 1e-9):
            raise ValueError(f"tabulated p-values cannot resolve a tail level of {smallest:g}; "
                             'use a larger level or pvalue="simulate"')
        _table_checks(x.size, "the ERS-lagged-series test", "trend" if "trend" in (det, det_lagged) else det)
        if rule == "thesis":
            _check_table_level(level, 'use another level or pvalue="simulate"')
    else:
        nsim = _as_int(nsim, "nsim", 1)
        if (nsim + 1) * smallest < 1 - 1e-9:
            raise ValueError(f"nsim = {nsim} cannot resolve a tail level of {smallest:g}; "
                             f"use at least {int(np.ceil(1 / smallest - 1e-6)) - 1} draws")
    xs, xl = _standardize(x, det), _standardize(x, det_lagged)
    stat, q, a, lrv = _ers_stat(xs, ers, det, fixed, mx)
    sr = _signed(xl, k, p, det_lagged)
    if pvalue == "table":
        p_left = _clip(_cdf(stat, f"{ers}_{det}", x.size))
        p_right = _upper_pvalue(sr["root"], det_lagged, sr["nobs"])
        method, e_method = "tabulated null laws, no lagged differences", "tabulated null law, no lagged differences"
    else:
        rng = np.random.default_rng(seed)
        es, rs = np.empty(nsim), np.empty(nsim)
        for i in range(nsim):
            w = np.cumsum(rng.standard_normal(x.size))
            es[i] = _ers_stat(_standardize(w, det), ers, det, fixed, mx)[0]
            rs[i] = _signed(_standardize(w, det_lagged), k, p, det_lagged)["root"]
        p_left = float((1 + np.sum(es <= stat)) / (nsim + 1))
        p_right = float((1 + np.sum(rs >= sr["root"])) / (nsim + 1))
        method = e_method = f"simulated, {nsim} Gaussian random walks"
    e = ERSResult(statistic=stat, pvalue=p_left, type=ers, det=det, lags=q, nobs=x.size, a=a, long_run_variance=lrv,
                  critical=ers_critical_values(ers, det, x.size), pvalue_method=e_method)
    if rule == "thesis":
        left, right = p_left <= level, sr["statistic"] >= cutoff
        keep = not (left or right)
        tail = None if keep else "lower" if left else "upper" if sr["adf_t"] > 0 else "lower"
        decision = ("unit root not rejected" if keep else
                    "unit root rejected in the lower tail (ERS test)" if left else
                    "unit root rejected: lagged-series statistic above the fixed cutoff (signing t-ratio is "
                    + ("positive" if sr["adf_t"] > 0 else "negative") + ")")
        pv = float("nan")
    else:
        a_left, a_right = p_left / (1 - right_share), p_right / right_share
        pv = float(min(1.0, a_left, a_right))
        keep = not _at_most(pv, level)
        tail = None if keep else "lower" if a_left <= a_right else "upper"
        decision = ("unit root not rejected" if keep else
                    "unit root rejected in the lower tail (ERS test)" if tail == "lower" else
                    "unit root rejected in the upper tail (signed lagged-series root)")
    return ERSLaggedResult(decision=decision, unit_root=bool(keep), tail=tail, pvalue=pv, level=level, rule=rule, ers=e,
                           lagged_statistic=sr["statistic"], signed_root=sr["root"], adf_t=sr["adf_t"],
                           pvalue_left=p_left, pvalue_right=p_right, right_share=right_share, k=k, p=p,
                           det=det, det_lagged=det_lagged, cutoff=float(cutoff), pvalue_method=method)
