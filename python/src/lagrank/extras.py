"""Extensions of the lag-pair test.

* `partner_test`: pair the series with any weighted average of its own past whose weights sum to
  one (a moving average, a single lag, custom weights).
* `first_eigenvalue_test`: test for independent increments based on the first eigenvalue.
* `rolling_lagged_test`: the statistic and the tail it lies in over rolling windows.
* `alternating_root_test`: unit root at -1, by applying the test to (-1)^t x_t.

The null law of `partner_test` for partners other than a single lag, and everything about the
other three functions, rests on simulation; see the package guide.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import (SingularRegressionError, LaggedSeriesResult, _as_int, _as_series, _check_det, _check_kp, _lag_stat, _lagged_test, _neg_n_log,
                   _p_text, _sign_t, _standardize, adf_tau, critical_values, _johansen,
                   SHORT_SERIES, _rms, _warn_short, pvalue_from_table, simulate_null)

__all__ = ["ma_weights", "lag_weights", "partner_test", "first_eigenvalue_test",
           "rolling_lagged_test", "alternating_root_test", "PartnerResult",
           "FirstEigenvalueResult", "RollingResult"]


def ma_weights(m: int) -> np.ndarray:
    """Weights of the m-period moving average of the past: M_t = (x_{t-1} + ... + x_{t-m}) / m."""
    m = _as_int(m, "m", 1)
    return np.full(m, 1.0 / m)


def lag_weights(k: int) -> np.ndarray:
    """Weights of the single lag k: M_t = x_{t-k}."""
    w = np.zeros(_as_int(k, "k", 1))
    w[-1] = 1.0
    return w


def _pair_eig(x: np.ndarray, w: np.ndarray, p: int, det: str):
    m, L = w.size, x.size
    M = np.zeros(L - m)
    for j in range(1, m + 1):
        if w[j - 1] != 0.0:
            M += w[j - 1] * x[m - j:L - j]
    eig, _, n, comp = _johansen(np.column_stack([x[m:], M]), p, det)
    return eig, n, comp


@dataclass
class PartnerResult(LaggedSeriesResult):
    weights: tuple = ()

    def __str__(self) -> str:
        cv = ", ".join(f"{int(100 * a)}%: {v:.2f}" for a, v in self.critical.items())
        return "\n".join([
            "Partner rank test for a unit root: (x_t, weighted average of the past)",
            f"  weights on lags 1..{self.k}: {np.round(self.weights, 4).tolist()}",
            f"  lagged differences p = {self.p}, deterministic terms: {self.det}, observations: {self.nobs}",
            f"  statistic = {self.statistic:.4f}, p-value {_p_text(self.pvalue, self.tabulated)} ({self.pvalue_method})",
            f"  asymptotic critical values: {cv}",
            f"  eigenvalues: {self.eigenvalues[0]:.4f}, {self.eigenvalues[1]:.6f}",
            f"  Dickey-Fuller t-ratio on the same sample = {self.tau:.4f}; its square = {self.tau ** 2:.4f}",
            f"  tail of the signing t-ratio in which the statistic lies: {self.direction}"])


def partner_test(x, weights, p: int = 0, det: str = "const", pvalue: str = "asymptotic",
                 nsim: int = 2000, seed=None) -> PartnerResult:
    """Unit-root test from the pair (x_t, M_t) with M_t = sum_j weights[j-1] * x_{t-j}.

    The weights must sum to one, so that x_t - M_t is a combination of past increments and is
    stationary under a unit root. `lag_weights(k)` gives the lagged-series test; `ma_weights(m)`
    pairs the series with a moving average of its past. Only finitely many weights are accepted.
    p must be smaller than the largest lag carrying weight. The squared Dickey-Fuller law is proved
    for a single lag, and for p = 0 with any fixed weights (guide, section on partners; constant,
    independent and identically distributed increments); for p >= 1 it rests on simulation.
    """
    x = _as_series(x)
    _check_det(det)
    w = np.asarray(weights, dtype=float).ravel()
    if w.size < 1 or not np.all(np.isfinite(w)) or abs(w.sum() - 1.0) > 1e-10:
        raise ValueError("weights must be finite and sum to one")
    kmax = int(np.max(np.nonzero(w)[0]) + 1)
    w = w[:kmax]
    p = _as_int(p, "p")
    if not 0 <= p <= kmax - 1:
        raise ValueError("p must satisfy 0 <= p <= (largest lag with non-zero weight) - 1")
    if pvalue not in ("asymptotic", "simulate"):
        raise ValueError('pvalue must be "asymptotic" or "simulate"')
    if x.size < kmax + p + 1 + 10 + 4 * (p + 1):
        raise ValueError("series too short for these weights and p")
    length = x.size
    x = _standardize(x, det)
    eig, n, comp = _pair_eig(x, w, p, det)
    stat = _neg_n_log(n, comp[1])
    tau, slope, _, _ = adf_tau(x, 0, det, nobs=n)
    sg = _sign_t(x, kmax, p, det, n)
    if pvalue == "asymptotic":
        pv, method = pvalue_from_table(stat, 1, det), "asymptotic, squared Dickey-Fuller law"
        if length < SHORT_SERIES:
            _warn_short(length, 3)
    else:
        nsim = _as_int(nsim, "nsim", 1)
        rng = np.random.default_rng(seed)
        sims = np.empty(nsim)
        for i in range(nsim):
            _, m, e = _pair_eig(np.cumsum(rng.standard_normal(length)), w, p, det)
            sims[i] = _neg_n_log(m, e[1])
        pv, method = float((1 + np.sum(sims >= stat)) / (nsim + 1)), f"simulated, {nsim} Gaussian random walks"
    single = np.count_nonzero(w) == 1
    return PartnerResult(
        statistic=stat, pvalue=pv, k=kmax, p=p, det=det, nobs=n,
        eigenvalues=(float(eig[0]), float(eig[1])),
        first_eig_target=1.0 / (kmax - p) if single else float("nan"),
        tau=float(tau), slope=float(slope),
        direction=("not available (too few observations for the sign regression)" if sg is None else
                   "lower tail (negative slope)" if sg[0] < 0 else "upper tail (positive slope)"),
        critical=critical_values(1, det), pvalue_method=method, weights=tuple(w.tolist()),
        sign_t=None if sg is None else float(sg[0]), sign_lags=kmax + p)


@dataclass
class FirstEigenvalueResult:
    eigenvalue: float
    target: float
    pvalue: float
    k: int
    p: int
    nobs: int
    nsim: int

    def __str__(self) -> str:
        return ("First-eigenvalue test for independent increments\n"
                f"  lag k = {self.k}, lagged differences p = {self.p}, observations: {self.nobs}\n"
                f"  first eigenvalue = {self.eigenvalue:.4f}; value under independent increments = {self.target:.4f}\n"
                f"  two-sided p-value = {self.pvalue:.4g} (simulated, {self.nsim} Gaussian random walks)")


def first_eigenvalue_test(x, k: int = 3, p: int = 1, det: str = "const", nsim: int = 2000,
                          seed=None) -> FirstEigenvalueResult:
    """Test that a unit-root series has independent, identically distributed Gaussian increments.

    Under a unit root with independent, identically distributed increments the first eigenvalue of
    the lag pair tends to 1 / (k - p). The test rejects when it is far from that value, with a
    p-value simulated from Gaussian random walks of the same length, so its null is that model and
    nothing wider. Zero autocorrelation alone does not give the limit 1 / (k - p), and the test
    over-rejects under conditional heteroskedasticity, as the Ljung-Box and variance-ratio tests
    do. Use p >= 1: with p = 0 the test has almost no power against negative autocorrelation.
    Requires p < k - 1 (for p = k - 1 the eigenvalue is 1).
    """
    x = _as_series(x)
    k, p = _check_kp(k, p)
    nsim = _as_int(nsim, "nsim", 1)
    if p >= k - 1:
        raise ValueError("first_eigenvalue_test needs p < k - 1 (the first eigenvalue is identically 1 otherwise)")
    _check_det(det)
    if x.size < k + p + 1 + 10 + 4 * (p + 1):
        raise ValueError("series too short for this k and p")
    eig, n, _ = _lag_stat(_standardize(x, det), k, p, det)
    sims = simulate_null(x.size, k, p, det, nsim, seed)["first_eigenvalue"]
    target = 1.0 / (k - p)
    pv = (1 + np.sum(np.abs(sims - target) >= abs(eig[0] - target))) / (nsim + 1)
    return FirstEigenvalueResult(float(eig[0]), target, float(pv), k, p, n, nsim)


@dataclass
class RollingResult:
    end: np.ndarray
    statistic: np.ndarray
    tau: np.ndarray
    slope: np.ndarray
    sign_t: np.ndarray
    window: int
    step: int
    k: int
    p: int
    critical: dict
    sup_upper: float
    sup_lower: float
    p_sup_upper: float | None = None
    p_sup_lower: float | None = None

    @property
    def upper_tail(self) -> np.ndarray:
        """Windows whose signing t-ratio (k + p lagged differences) is positive."""
        return self.sign_t > 0

    def __str__(self) -> str:
        fw = "not computed (set nsim > 0)"
        pe = fw if self.p_sup_upper is None else f"{self.p_sup_upper:.4g}"
        ps = fw if self.p_sup_lower is None else f"{self.p_sup_lower:.4g}"
        return ("Rolling lagged-series test\n"
                f"  windows: {self.end.size} of length {self.window}, step {self.step}; k = {self.k}, p = {self.p}\n"
                f"  largest statistic among windows in the upper tail (positive slope): {self.sup_upper:.3f}; family-wise p-value: {pe}\n"
                f"  largest statistic among windows in the lower tail (negative slope): {self.sup_lower:.3f}; family-wise p-value: {ps}\n"
                "  each family-wise p-value covers one tail only; to watch both, use half the level for each\n"
                f"  per-window 5% critical value (not adjusted for repeated testing): {self.critical[0.05]:.2f}")


def _rolling_core(x, window, step, k, p, det):
    ends = np.arange(window, x.size + 1, step)
    stat, tau, slope, sgn = (np.empty(ends.size) for _ in range(4))
    for i, e in enumerate(ends):
        seg = _standardize(x[e - window:e], det)
        eig, n, comp = _lag_stat(seg, k, p, det)
        stat[i] = _neg_n_log(n, comp[1])
        tau[i], slope[i], _, _ = adf_tau(seg, 0, det, nobs=n)
        sg = _sign_t(seg, k, p, det, n)
        if sg is None:
            raise SingularRegressionError(f"the regression that signs the statistic cannot be estimated on the window ending at {e}")
        sgn[i] = sg[0]
    return ends, stat, tau, slope, sgn


def _sups(stat, sgn):
    up, lo = stat[sgn > 0], stat[sgn <= 0]
    return (float(up.max()) if up.size else 0.0), (float(lo.max()) if lo.size else 0.0)


def rolling_lagged_test(x, window: int = 100, step: int = 1, k: int = 3, p: int = 1, det: str = "const",
                        nsim: int = 0, seed=None) -> RollingResult:
    """Lagged-series statistic and the tail it lies in, on rolling windows.

    Window i covers x[end[i] - window : end[i]]. `sup_upper` and `sup_lower` are the largest
    statistics among windows whose signing t-ratio (Dickey-Fuller regression with k + p lagged
    differences on the window) is positive and negative. With nsim > 0 their family-wise p-values
    are simulated from Gaussian random walks of the same length (this allows for the repeated
    testing within one tail; it costs nsim times the rolling computation). nsim = 0 skips them.
    Each p-value covers its own tail; monitoring both needs the level split between them.
    In simulations one-sided rolling Dickey-Fuller tests detected episodes more often and sooner
    than this procedure; it is provided for completeness.
    """
    x = _as_series(x)
    _check_det(det)
    k, p = _check_kp(k, p)
    # the second bound leaves five residual degrees of freedom to the signing regression (k + p lagged differences)
    window = _as_int(window, "window", max(k + p + 1 + 10 + 4 * (p + 1), 2 * (k + p) + 7 + {"none": 0, "const": 1, "trend": 2}[det]))
    step = _as_int(step, "step", 1)
    nsim = _as_int(nsim, "nsim", 0)
    if window > x.size:
        raise ValueError("window is longer than the series")
    ends, stat, tau, slope, sgn = _rolling_core(x, window, step, k, p, det)
    su, sl = _sups(stat, sgn)
    out = RollingResult(ends, stat, tau, slope, sgn, window, step, k, p, critical_values(1, det), su, sl)
    if nsim > 0:
        rng = np.random.default_rng(seed)
        sims = np.empty((nsim, 2))
        for i in range(nsim):
            r = _rolling_core(np.cumsum(rng.standard_normal(x.size)), window, step, k, p, det)
            sims[i] = _sups(r[1], r[4])
        out.p_sup_upper = float((1 + np.sum(sims[:, 0] >= su)) / (nsim + 1))
        out.p_sup_lower = float((1 + np.sum(sims[:, 1] >= sl)) / (nsim + 1))
    return out


def _alternator(n: int, det: str):
    """x -> (-1)^t (x_t - fitted level or trend). The fit includes (-1)^t (and (-1)^t t), so that neither the level nor the
    trend of x, nor the starting value of the series at root -1, changes the result."""
    s = (-1.0) ** np.arange(n)
    if det == "none":
        return lambda x: x * s
    z = np.ones((n, 1)) if det == "const" else np.column_stack([np.ones(n), (np.arange(n) - (n - 1) / 2) / n])
    Z = np.column_stack([z, z * s[:, None]])
    H = np.linalg.pinv(Z)

    def f(x):
        top = np.abs(x).max()
        x = x - x[0]
        b = H @ x
        b = b + H @ (x - Z @ b)
        if _size(x - Z @ b) <= max(1e-12 * _size(x), 64 * np.finfo(float).eps * top):
            raise SingularRegressionError("the level, the trend and an alternating pattern explain the series completely: nothing is left to test")
        return (x - z @ b[:z.shape[1]]) * s
    return f


def _size(v) -> float:
    m = np.abs(v).max()
    return float(m * np.sqrt(np.mean((v / m) ** 2))) if m > 0 else 0.0


def alternating_root_test(x, k: int = 3, p: int | str = 1, det: str = "const", pvalue: str = "asymptotic",
                          nsim: int = 2000, seed=None) -> LaggedSeriesResult:
    """Test for a unit root at -1 (x_t = -x_{t-1} + e_t): the lagged-series test on (-1)^t x_t.

    If x has a root at -1, y_t = (-1)^t x_t has a root at +1. The level of x (with det="trend" its linear trend) is
    subtracted first: a level a in x would be the term a (-1)^t in y, which a constant does not remove. It is estimated
    together with a term (-1)^t, so that the starting value does not matter either. The limit law is that of
    `lagged_series_test` (guide, section on roots at -1). With det="none" x is taken as it is. pvalue="simulate" treats
    each simulated series in the same way as x. The lagged-series test applied to x itself rejects such a series.
    """
    x = _as_series(x)
    _check_det(det)
    k, p = _check_kp(k, p)
    if x.size < k + p + 1 + 10 + 4 * (p + 1):
        raise ValueError("series too short for this k and p")
    _rms(np.diff(x), "the series is constant")
    f = _alternator(x.size, det)
    s = (-1.0) ** np.arange(x.size)
    return _lagged_test(f(x), k, p, det, pvalue, nsim, seed, lambda w: f(w * s))
