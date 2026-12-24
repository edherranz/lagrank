"""Joint two-sided tests for several series.

`joint_unit_root_test` gives one decision at one level from three statistics computed on the same
data: a rank statistic for the whole system, the largest signed lagged-series root among the
series, and the smallest. The first reacts to a further stationary linear combination of the
series, the other two to a single series whose root is above or below one. The idea of joining
the scalar and the vector statistics is Edward Herranz's (December 2026).

Three questions can be put to it.

1. Are all series random walks, with no cointegration? (``rank=0``, the default.) Reference
   paths are common sign flips of the differences. If Y_t = Y_{t-1} + e_t and the joint law of
   (e_1, ..., e_T) is unchanged when any of the vectors e_t is multiplied by -1 (independent
   symmetric shocks with any dependence between the series; also changing variances and
   symmetric GARCH), the observed path and its copies are exchangeable and the p-value is valid
   in finite samples, with no table and no covariance estimate. The argument does not cover
   drift, serially dependent differences or asymmetric shocks.

2. Are there exactly r stationary combinations, the other n - r trends being random walks?
   (``rank=r``, and ``rank=0`` with ``null_lags >= 1`` for random walks with serially dependent
   differences.) Reference paths then come from a model fitted under that hypothesis: reduced
   rank regression with a constant in the stationary combinations and `null_lags` lagged
   differences, residuals multiplied by one random sign per date, and the fitted model run
   forward from zero. This is the restricted wild bootstrap of Cavaliere, Rahbek and Taylor
   (2012, 2014) for Johansen's rank test, with signs as multipliers and residuals not
   recentred, applied here to the three statistics together. Their theory covers the trace
   statistic with their own multipliers; the evidence for the procedure as implemented is
   simulation. If the fitted model has a root outside the unit circle the test is
   inconclusive.

3. Which series are responsible? The result carries, for every series and each tail, a p-value
   adjusted for having looked at all series and both tails: by default single-step min-p over
   the same reference paths, or, with series_pvalue="table", the tabulated law of the
   Dickey-Fuller t-ratio with a Bonferroni adjustment. The two tails carry the weights of the
   two departures, and a tail of weight zero is left out. With sign flips the p-values from
   the reference paths control the chance of flagging any series that is a sign-symmetric
   random walk, whatever the other series do, but they seldom flag a series that grows fast;
   the tabulated ones do, and are not robust to changing variances. Neither says anything
   about stationary combinations, which belong to no single series.

`weights` chooses how the level is shared between the three departures (a further stationary
combination, a root above one, a root below one). Equal weights are the default; a weight of
zero leaves a departure out.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import warnings

from .core import (_EXACT_FIT, _EXPLOSIVE_TOL, _P_FLOOR, _RANK_TOL, SHORT_SERIES, CalibrationWarning, SingularRegressionError, _as_int, _at_most, _check_kp,
                   _check_level, _check_signs, _check_table_level, _complement, _qr_checked, _rms, _snap, _stack_stats, _standardize, johansen_eigen)
from .hybrid import MIN_TABLE_LENGTH, _cdf, _clip, _signed, _upper_pvalue

__all__ = ["joint_unit_root_test", "JointResult"]

_VECTOR = ("direct", "stack", "none")
_PARTS = ("vector", "upper", "lower")
_FULL = {"vector": "system statistic", "upper": "largest signed root", "lower": "smallest signed root"}


def _bqr(X: np.ndarray):
    """Batched QR with unit-length columns; second value: False for a path whose columns have lost rank."""
    c = np.sqrt(np.sum(X * X, axis=-2, keepdims=True))
    Q, R = np.linalg.qr(X / np.where(c > 0, c, 1.0))
    d = np.abs(np.diagonal(R, axis1=-2, axis2=-1))
    return Q, np.all(c[..., 0, :] > 0, axis=-1) & (d.min(axis=-1) > _RANK_TOL * d.max(axis=-1))


def _bresid(A: np.ndarray, W: np.ndarray):
    """Residuals of A on W; False for a path where W has lost rank or a column of A is wholly explained."""
    Q, ok = _bqr(W)
    R = A - Q @ (np.swapaxes(Q, -1, -2) @ A)
    R = R / np.sqrt(np.maximum(np.sum(A * A, axis=-2, keepdims=True), 1e-300))     # units: norms before the projection
    return R, ok & np.all(np.sum(R * R, axis=-2) > _RANK_TOL ** 2, axis=-1)


def _bjoh(Y: np.ndarray, p: int):
    """1 - squared canonical correlations for a batch of systems Y (batch, L, m) with a constant and p lags,
    the number of rows, and False for every path whose regressions have lost rank."""
    dY = np.diff(Y, axis=1)
    Y0, Y1 = dY[:, p:], Y[:, p:-1]
    T = Y0.shape[1]
    W = np.concatenate([np.ones((Y.shape[0], T, 1))] + [dY[:, p - i:dY.shape[1] - i] for i in range(1, p + 1)], axis=2)
    (R0, a), (R1, b) = _bresid(Y0, W), _bresid(Y1, W)
    (Q0, c), (Q1, d) = _bqr(R0), _bqr(R1)
    ok = a & b & c & d
    s = np.linalg.svd(np.swapaxes(Q0, -1, -2) @ Q1, compute_uv=False)
    return _complement(Q0, Q1, s), T, ok


def _btrace(T: int, comp: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = -T * np.sum(np.log(comp), axis=1)
    out[np.any(comp <= _EXACT_FIT, axis=1)] = np.inf
    return out


def _bstandardize(Y: np.ndarray) -> np.ndarray:
    d = np.diff(Y, axis=1)
    top = np.max(np.abs(d), axis=1, keepdims=True)
    top = np.where(top > 0, top, 1.0)
    s = top * np.sqrt(np.mean((d / top) ** 2, axis=1, keepdims=True))
    Y = (Y - Y[:, :1]) / np.where(s > 0, s, 1.0)
    return Y - Y.mean(axis=1, keepdims=True)


def _components(Y: np.ndarray, k: int, p: int, vector: str, lags: int, rank: int = 0):
    """Statistics for a batch of paths Y (batch, L, n): columns vector, largest root, minus smallest root,
    then the n signed roots. Second value: False for a path on which one of them is not defined (a regression
    without full rank, or an exact fit). The rule is the same for the data and the reference paths."""
    b, L, n = Y.shape
    Y = _bstandardize(Y)
    X = np.ascontiguousarray(np.swapaxes(Y, 1, 2)).reshape(b * n, L)
    comp, T, ok1 = _bjoh(np.stack([X[:, k:], X[:, :-k]], axis=2), p)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = -T * np.log(comp[:, 1])
    lr[comp[:, 1] <= _EXACT_FIT] = np.inf
    q = k + p
    dx = np.diff(X, axis=1)
    W = np.concatenate([np.ones((b * n, T, 1))] + [dx[:, q - i:dx.shape[1] - i, None] for i in range(1, q + 1)], axis=2)
    R, ok2 = _bresid(np.stack([dx[:, q:], X[:, q:-1]], axis=2), W)
    with np.errstate(invalid="ignore"):
        roots = np.sign(np.sum(R[:, :, 0] * R[:, :, 1], axis=1)) * np.sqrt(np.maximum(lr, 0.0))
        e = R[:, :, 0] - R[:, :, 1] * (np.sum(R[:, :, 0] * R[:, :, 1], axis=1) / np.sum(R[:, :, 1] ** 2, axis=1))[:, None]
    # an exact fit of the signing regression, by the rule of adf_tau
    ok2 = ok2 & (np.sum(e * e, axis=1) / (T - q - 2) > 1e-24)
    ok = (ok1 & ok2 & np.isfinite(roots)).reshape(b, n).all(axis=1)
    roots = roots.reshape(b, n)
    if vector == "direct":
        e, Tv, ok3 = _bjoh(Y, lags)
        vec = _btrace(Tv, e[:, rank:])
    elif vector == "stack":
        e, Tv, ok3 = _bjoh(np.concatenate([Y[:, k:], Y[:, :-k]], axis=2), p)
        vec = _btrace(Tv, e[:, n + rank:])
    else:
        vec, ok3 = np.zeros(b), True
    ok = ok & ok3 & np.isfinite(vec)
    return np.column_stack([vec, roots.max(axis=1), (-roots).max(axis=1), roots]), ok


def _null_model(Ys: np.ndarray, rank: int, q: int):
    """Estimates under the null of rank `rank` with q lagged differences and a constant restricted to the
    stationary combinations. Ys: standardized levels (L, n). Returns alpha (n, r), beta (n, r), the q
    matrices Gamma_i, the residuals (T, n) and the largest modulus among the roots that are not unit roots."""
    L, n = Ys.shape
    dY = np.diff(Ys, axis=0)
    T = L - 1 - q
    Z0 = dY[q:]
    Z2 = np.column_stack([dY[q - i:L - 1 - i] for i in range(1, q + 1)]) if q else np.empty((T, 0))
    E = np.empty((T, 0))
    beta = np.empty((n, 0))
    if rank > 0:
        Z1 = np.column_stack([Ys[q:-1], np.ones(T)])
        if q:
            Q2 = _qr_checked(Z2, "null model, lagged differences")[0]
            R0, R1 = Z0 - Q2 @ (Q2.T @ Z0), Z1 - Q2 @ (Q2.T @ Z1)
        else:
            R0, R1 = Z0, Z1
        Q0 = _qr_checked(R0, "null model, differences")[0]
        Q1, R1q, sc = _qr_checked(R1, "null model, levels")
        V = np.linalg.svd(Q0.T @ Q1)[2].T[:, :rank]
        bstar = np.linalg.solve(R1q, V) / sc[:, None]           # (n + 1, r): combinations and their constants
        E, beta = Z1 @ bstar, bstar[:n]
    X = np.column_stack([E, Z2])
    if X.shape[1]:
        Qx, Rx, sx = _qr_checked(X, "null model")
        coef = np.linalg.solve(Rx, Qx.T @ Z0) / sx[:, None]     # (r + q n, n)
        resid = Z0 - X @ coef
    else:
        coef, resid = np.empty((0, n)), Z0
    alpha = coef[:rank].T
    gammas = [coef[rank + i * n:rank + (i + 1) * n].T for i in range(q)]
    root = 0.0
    if X.shape[1]:
        A = [np.eye(n) + alpha @ beta.T + (gammas[0] if q else 0.0)]
        A += [gammas[i] - gammas[i - 1] for i in range(1, q)] + ([-gammas[-1]] if q else [])
        comp = np.zeros((n * (q + 1), n * (q + 1)))
        comp[:n] = np.hstack(A)
        comp[n:, :-n] = np.eye(n * q)
        ev = np.linalg.eigvals(comp)
        rest = ev[np.argsort(np.abs(ev - 1.0))[n - rank:]]      # the n - r roots nearest one are the unit roots
        root = float(np.max(np.abs(rest))) if rest.size else 0.0
    return alpha, beta, gammas, resid, root


def _bootstrap_paths(alpha, beta, gammas, resid, S: np.ndarray, L: int) -> np.ndarray:
    """Paths (B, L, n) from the null model, started at zero, with residuals multiplied by the signs S (B, T)."""
    B, T = S.shape
    n, q = resid.shape[1], len(gammas)
    Y = np.zeros((B, L, n))
    D = np.zeros((B, L, n))
    Pi = (alpha @ beta.T).T
    G = [g.T for g in gammas]
    for t in range(q + 1, L):
        d = S[:, t - q - 1, None] * resid[t - q - 1][None]
        if Pi.size:
            d = d + Y[:, t - 1] @ Pi
        for i in range(q):
            d = d + D[:, t - 1 - i] @ G[i]
        D[:, t] = d
        Y[:, t] = Y[:, t - 1] + d
    return Y


def _weights(weights, vector: str) -> np.ndarray:
    if weights is None:
        w = np.ones(3)
    elif isinstance(weights, dict):
        if not set(weights) <= set(_PARTS):
            raise ValueError(f"weights: the names must be among {_PARTS}")
        w = np.array([float(weights.get(k, 1.0)) for k in _PARTS])
    else:
        w = np.array(weights, dtype=float).ravel()              # a copy: the caller's array is never changed
        if w.size != 3:
            raise ValueError("weights must have three entries: system statistic, upper tail, lower tail")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("weights must be finite and not negative")
    if vector == "none":
        w[0] = 0.0
    if not np.any(w > 0):
        raise ValueError("at least one departure must have a positive weight")
    return w / w.max()


def _upper_p(M: np.ndarray) -> np.ndarray:
    """Column by column: the share of rows whose value is at least that of each row."""
    return np.column_stack([(M.shape[0] - np.searchsorted(np.sort(c), c, side="left")) for c in M.T]) / float(M.shape[0])


@dataclass
class JointResult:
    """Result of `joint_unit_root_test`. When the test is inconclusive `pvalue` and `reject` are None: test
    `r.reject is None` first, because `not r.reject` is also true for None."""
    pvalue: float | None
    reject: bool | None
    level: float
    statistics: dict
    component_pvalues: dict
    leading: str
    roots: np.ndarray
    series_upper: int
    series_lower: int
    vector: str
    k: int
    p: int
    lags: int
    n: int
    length: int
    nsim: int
    names: list = field(default_factory=list)
    rank: int = 0
    null_lags: int = 0
    weights: dict = field(default_factory=dict)
    method: str = "sign flips"
    series_method: str = "reference paths"
    series_pvalues: dict = field(default_factory=dict)
    flagged: list = field(default_factory=list)
    null_root: float = 0.0
    note: str = ""

    def _bound(self, tail: str, p: float) -> str:
        """"<= " for an adjusted p-value from the smallest entry of the table, which says only "at most"."""
        w = self.weights
        return "<= " if self.series_method == "table" and p <= _P_FLOOR * self.n * (w["upper"] + w["lower"]) / w[tail] * (1 + 1e-9) else ""

    def series_table(self) -> list:
        """One row per series: name, signed root, adjusted p-value in the lower tail, in the upper tail
        (nan for a tail whose weight is zero)."""
        return [(nm, float(self.roots[j]), float(self.series_pvalues["lower"][j]), float(self.series_pvalues["upper"][j]))
                for j, nm in enumerate(self.names)]

    def __str__(self) -> str:
        vec = {"direct": f"Johansen trace statistic, rank {self.rank}, {self.lags} lagged difference{'' if self.lags == 1 else 's'}",
               "stack": f"trace statistic of the lag stack (k = {self.k}, p = {self.p}), rank at most n + {self.rank}",
               "none": "none"}[self.vector]
        null = ("n random walks without cointegration" if self.rank == 0 else
                f"{self.rank} stationary combination{'s' if self.rank > 1 else ''}, {self.n - self.rank} random-walk trend"
                f"{'s' if self.n - self.rank > 1 else ''}")
        ref = (f"{self.nsim} common sign flips of the differences" if self.method == "sign flips" else
               f"{self.nsim} paths from the model fitted under the null ({self.null_lags} lagged difference"
               f"{'' if self.null_lags == 1 else 's'}, residuals sign-flipped)")
        w = self.weights
        lines = [f"Joint two-sided test. Null: {null}",
                 f"  series: {self.n}, observations: {self.length}; reference: {ref}"]
        how = "tabulated law, Bonferroni" if self.series_method == "table" else "reference paths, min-p"
        tails = ("both tails" if w["upper"] > 0 and w["lower"] > 0 else "the upper tail" if w["upper"] > 0 else
                 "the lower tail" if w["lower"] > 0 else "no tail (not used)")
        single = (f"  single series ({how}), p-values adjusted for all series and {tails}: "
                  + (", ".join(f"{nm} ({tail} tail, {self._bound(tail, pv)}{pv:.3g})" for nm, tail, pv in self.flagged) if self.flagged else "none flagged"))
        if self.pvalue is None:
            return "\n".join(lines + [f"  {self.note}", f"  decision at level {self.level:g}: none (inconclusive)"])
        fmt = lambda v: "not used" if not np.isfinite(v) else f"{v:.4g}"
        lines += [f"  system statistic ({vec}): "
                  + ("not used" if self.vector == "none" else
                     f"{self.statistics['vector']:.4f}, p-value {fmt(self.component_pvalues['vector'])}"),
                  f"  largest signed root:  {self.statistics['upper']:.4f} (series {self.names[self.series_upper]}), "
                  f"p-value {fmt(self.component_pvalues['upper'])}",
                  f"  smallest signed root: {-self.statistics['lower']:.4f} (series {self.names[self.series_lower]}), "
                  f"p-value {fmt(self.component_pvalues['lower'])}",
                  "  (component p-values are not adjusted for looking at three statistics)"]
        if len(set(w.values())) > 1:
            lines.append("  weights: " + ", ".join(f"{_FULL[k]} {w[k]:g}" for k in _PARTS))
        lines += [f"  joint p-value = {self.pvalue:.4g}; component furthest in its own tail: {self.leading}",
                  f"  decision at level {self.level:g}: " + ("rejected" if self.reject else "not rejected"),
                  single]
        if self.note:
            lines.append(f"  note: {self.note}")
        return "\n".join(lines)


def joint_unit_root_test(Y, k: int = 3, p: int = 1, vector: str = "direct", lags: int | None = None, nsim: int = 499,
                         level: float = 0.05, seed=None, signs=None, names=None, rank: int = 0,
                         null_lags: int | None = None, weights=None, series_pvalue: str = "paths") -> JointResult:
    """One two-sided test about n series, with the series responsible named where that is possible.

    Three statistics are computed: a system statistic, the largest signed lagged-series root
    among the series, and the smallest. Each is turned into its percentile among the observed
    path and `nsim` reference paths; the percentiles are weighted, the test statistic is the most
    extreme of the three, and the p-value is the share of all nsim + 1 paths whose test statistic
    is at least as extreme as the observed one.

    rank : the number r of stationary combinations under the null, 0 <= r < n. Default 0: all
        series are random walks and none of their combinations is stationary.
    null_lags : lagged differences in the model that generates the reference paths. Default: 0
        when rank = 0, otherwise the same as `lags`. With rank = 0 and null_lags = 0 the reference
        paths are common sign flips of the differences, and the p-value is valid in finite
        samples under sign symmetry. Otherwise they come from the model fitted under the null
        (restricted wild bootstrap); the p-value is then an approximation: the literature
        proves asymptotic validity for the trace statistic, and the evidence for the procedure
        as implemented here is simulation.
    weights : how the level is shared between the three departures, as three numbers (system
        statistic, upper tail, lower tail) or a dict with keys "vector", "upper", "lower". Equal
        by default. Zero leaves a departure out. Choose them before looking at the data. The
        weights of the two tails are used in the same way for the single-series p-values.
    series_pvalue : how the p-values for single series are obtained. "paths" (default): from the
        reference paths, by the single-step min-p method; with sign flips these are valid in
        finite samples, but a series that grows fast is seldom flagged, because its sign-flipped
        copies inherit the growing differences (in the guide's simulation a root of 1.02 was
        flagged in 91% of samples, a root of 1.05 in one in six and a root of 1.10 in almost
        none). "table": from the tabulated law of the Dickey-Fuller t-ratio, with a Bonferroni
        adjustment over the series and tails in use; valid asymptotically for independent
        increments with constant variance, whatever the dependence between the series, and with
        power that grows with the distance from one; not robust to changing variances (a random
        walk was flagged in 11.5% of systems when the standard deviation doubled in mid-sample).
    vector : "direct" (default): Johansen's trace statistic for the null rank on the series
        themselves, with `lags` lagged differences and a constant. "stack": the trace statistic of
        the lag stack (Y_t, Y_{t-k}) for rank at most n + r, with p lagged differences. "none":
        signed roots only.
    k, p : lag and lagged differences of the signed roots (and of the stack).
    lags : lagged differences in the direct system statistic; default: the same number as `p`.
        Without lagged differences (lags = 0) the sign-flip test is somewhat more powerful when
        the differences are independent, and rejects far too often when they are autocorrelated.
    nsim : number of reference paths; at least 1/level - 1.
    signs : optional array (nsim, L - 1) of +1 and -1 to use in place of random signs. The p-value is valid only if the
        rows are independent draws of independent fair signs, made without looking at Y; this is not checked.
    names : optional labels for the series.

    Result: `pvalue`, `reject`, the three statistics with unadjusted component p-values,
    `series_pvalues` (for each series and tail, adjusted for all series and both tails) and
    `flagged`, the series whose adjusted p-value is at most `level`.

    If the model fitted under the null has a root outside the unit circle, reference paths from it
    would be explosive and there is no valid comparison. The result is then inconclusive:
    `pvalue` and `reject` are None, no series is flagged, and `note` says so. It is not evidence
    against the null: a true null whose differences are close to a unit root gives such an
    estimate often. Try fewer `null_lags`, or `rank=0, null_lags=0` if the differences are not
    serially dependent.

    A regression without full rank, or with an exact fit, on the data or on any reference path stops the test
    with `SingularRegressionError`: the paths can then not be ranked. No path is dropped or given a value.

    A rejection says that the null fails. The flagged series are those whose own root appears to
    differ from one; a stationary combination belongs to no single series and is never flagged.
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2 or Y.shape[1] < 1:
        raise ValueError("Y must be a two-dimensional array (observations x series)")
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y contains missing or non-finite values")
    if not isinstance(vector, str) or vector not in _VECTOR:
        raise ValueError(f"vector must be one of {_VECTOR}")
    k, p = _check_kp(k, p)
    lags = p if lags is None else _as_int(lags, "lags", 0)
    level = _check_level(level)
    L, n = Y.shape
    rank = _as_int(rank, "rank", 0)
    if rank > max(n - 1, 0):
        raise ValueError(f"rank must be smaller than the number of series ({n})")
    null_lags = (0 if rank == 0 else lags) if null_lags is None else _as_int(null_lags, "null_lags", 0)
    w = _weights(weights, vector)
    need = max(k + p + 1 + 10 + 4 * (p + 1), 2 * (k + p) + 6, (2 * n + 2) * (max(lags, p, null_lags) + 2) + k)
    if L < need:
        raise ValueError(f"series too short for these settings: {L} observations, need at least {need}")
    names = [str(j + 1) for j in range(n)] if names is None else [str(v) for v in names]
    if len(names) != n:
        raise ValueError("names must have one entry per series")
    if not isinstance(series_pvalue, str) or series_pvalue not in ("paths", "table"):
        raise ValueError('series_pvalue must be "paths" or "table"')
    if series_pvalue == "table":
        if L < MIN_TABLE_LENGTH:
            raise ValueError(f"tabulated single-series p-values start at length {MIN_TABLE_LENGTH}; this sample has {L} "
                             'observations: use series_pvalue="paths"')
        if L < SHORT_SERIES:
            warnings.warn(f"tabulated single-series p-values at length {L} are rough: the single-series test rejects about "
                          "6.5% of random walks at length 50 for a nominal 5%", CalibrationWarning, stacklevel=2)
    # the observed path goes through the checked scalar routines first, so that bad input stops here
    checked = [_signed(_standardize(Y[:, j], "const"), k, p, "const") for j in range(n)]
    tw = np.repeat(w[1:], n)                               # weights of the 2n single-series statistics: upper tails, lower tails
    table_p = None
    if series_pvalue == "table" and np.any(tw > 0):
        # a tail is flagged when its raw p-value is at most this; the table must be able to show it
        _check_table_level(float(level * tw[tw > 0].min() / tw.sum()), 'use series_pvalue="paths" or a larger level')
    if series_pvalue == "table":
        raw = np.array([_upper_pvalue(c["root"], "const", c["nobs"]) for c in checked]
                       + [_clip(_cdf(c["root"], "tau_const", c["nobs"])) for c in checked])
        table_p = np.where(tw > 0, np.minimum(1.0, raw * tw.sum() / np.where(tw > 0, tw, 1.0)), np.nan)

    def series_part(adj):
        sp = {"upper": adj[:n], "lower": adj[n:]}
        fl = sorted(((names[j], tail, float(sp[tail][j])) for tail in ("upper", "lower") for j in range(n)
                     if _at_most(sp[tail][j], level)), key=lambda t: t[2])
        return dict(series_pvalues=sp, flagged=fl)
    if vector == "direct":
        johansen_eigen(Y, lags, "const")
    elif vector == "stack":
        _stack_stats(Y, k, p)
    if signs is None:
        nsim = _as_int(nsim, "nsim", 1)
        S = np.random.default_rng(seed).choice(np.array([-1.0, 1.0]), size=(nsim, L - 1))
    else:
        S = _check_signs(signs, L - 1)
        nsim = S.shape[0]
    if (nsim + 1) * level < 1:
        raise ValueError(f"{nsim} reference paths cannot resolve level {level:g}; use at least {int(np.ceil(1 / level)) - 1}")
    if np.sum(w > 0) / (nsim + 1) > level:
        warnings.warn(f"with {nsim} reference paths and {int(np.sum(w > 0))} statistics combined the joint p-value may be unable to reach "
                      f"{level:g}; use more paths (499 or more)", CalibrationWarning, stacklevel=2)
    flips = rank == 0 and null_lags == 0
    common = dict(level=level, vector=vector, k=k, p=p, lags=lags, n=n, length=L, nsim=nsim, names=names, rank=rank,
                  null_lags=null_lags, weights=dict(zip(_PARTS, (float(v) for v in w))),
                  method="sign flips" if flips else "restricted wild bootstrap", series_method=series_pvalue)
    if flips:
        dY = np.diff(Y, axis=0)
        dY = dY / _rms(dY)
        paths = np.concatenate([np.zeros((nsim + 1, 1, n)),
                                np.cumsum(np.vstack([np.ones((1, L - 1)), S])[:, :, None] * dY[None], axis=1)], axis=1)
        root = 0.0
    else:
        Ys = (Y - Y[0]) / _rms(np.diff(Y, axis=0))
        Ys = Ys - Ys.mean(axis=0)
        alpha, beta, gammas, resid, root = _null_model(Ys, rank, null_lags)
        if root > 1.0 + _EXPLOSIVE_TOL:
            C0 = _components(Ys[None], k, p, vector, lags, rank)[0][0]
            nan = float("nan")
            note = (f"the model fitted under the null has a root of modulus {root:.4f}, outside the unit circle; "
                    "there are no valid reference paths and the test is inconclusive")
            warnings.warn(note, CalibrationWarning, stacklevel=2)
            return JointResult(
                pvalue=None, reject=None,
                statistics={"vector": float(C0[0]) if vector != "none" else nan, "upper": float(C0[1]), "lower": float(C0[2])},
                component_pvalues={"vector": nan, "upper": nan, "lower": nan}, leading="", roots=C0[3:],
                series_upper=int(np.argmax(C0[3:])), series_lower=int(np.argmin(C0[3:])),
                null_root=root, **series_part(np.full(2 * n, nan)),
                note=note, **common)
        boot = _bootstrap_paths(alpha, beta, gammas, resid, S[:, -resid.shape[0]:], L)
        paths = np.concatenate([Ys[None], boot], axis=0)
    C, ok = _components(paths, k, p, vector, lags, rank)
    if not ok.all():
        where = "the data" if not ok[0] else f"{int(np.sum(~ok))} of the {nsim} reference paths"
        raise SingularRegressionError(f"a regression is singular or fits exactly on {where}; the comparison is not defined")
    seen = C[0].copy()                                      # reported as computed; the snapped values are only for ranking
    C = np.column_stack([_snap(c) for c in C.T])            # values that differ by rounding count as ties, in every tail
    tail = _upper_p(C[:, :3])                               # share of paths at least as large, the path itself included
    use = w > 0
    with np.errstate(divide="ignore"):
        score = np.where(use[None, :], tail / np.where(use, w, 1.0)[None, :], np.inf)
    m = score.min(axis=1)
    pv = float(np.mean(m <= m[0] + 1e-12))
    cp = {lab: (float(np.mean(C[:, i] >= C[0, i])) if use[i] else float("nan")) for i, lab in enumerate(_PARTS)}
    roots = seen[3:]
    if table_p is None:
        # C is snapped, so -C keeps the same ties. Single series: min-p over the n series and the tails in use, the tails weighted like the departures
        pm = _upper_p(np.column_stack([C[:, 3:], -C[:, 3:]]))
        ps = np.where(tw[None, :] > 0, pm / np.where(tw > 0, tw, 1.0)[None, :], np.inf)
        adj = np.where(tw > 0, np.mean(ps.min(axis=1)[:, None] <= ps[0][None, :] + 1e-12, axis=0), np.nan)
    else:
        adj = table_p
    return JointResult(
        pvalue=pv, reject=bool(pv <= level),
        statistics={"vector": float(seen[0]) if vector != "none" else float("nan"), "upper": float(seen[1]), "lower": float(seen[2])},
        component_pvalues=cp,
        leading=" and ".join(_FULL[lab] for i, lab in enumerate(_PARTS) if use[i] and score[0, i] <= m[0] + 1e-12),
        roots=roots, series_upper=int(np.argmax(roots)), series_lower=int(np.argmin(roots)),
        null_root=root, **series_part(adj), **common)
