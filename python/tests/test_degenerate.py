"""Singular systems, trends without noise, copies of the data as ties, undefined reference paths, extreme units.
The same cases are in r/lagrank/tests/test-degenerate.R."""
import itertools
import warnings

import numpy as np
import pytest

import lagrank as lr
from lagrank import breaks as bk

Singular = lr.SingularRegressionError


def _walk(seed, n=120):
    return np.random.default_rng(seed).normal(size=n).cumsum()


def test_01_response_in_the_span_of_the_levels():
    u = np.random.default_rng(0).standard_normal(119)
    u[59] = 0
    keep = np.arange(119) != 59
    u[keep] -= u[keep].mean()
    Y = np.vstack([np.zeros(2), np.cumsum(np.column_stack([u, np.r_[0, np.cumsum(u)[:-1]]]), axis=0)])
    noise = np.random.default_rng(5).standard_normal(Y.shape).cumsum(axis=0)
    for eps in (0.0, 1e-12, 1e-9, 1e-7):
        with pytest.raises(Singular):
            lr.break_test(Y + eps * noise, model="level", date=60, lags=0, nsim=99, seed=1)
    assert np.isfinite(lr.break_test(Y + noise, model="level", date=60, lags=0, nsim=99, seed=1).stat)


@pytest.mark.parametrize("Y", [np.column_stack([_walk(1), _walk(1)]), np.column_stack([_walk(1), _walk(2), _walk(1) - _walk(2)])])
@pytest.mark.parametrize("lags", [0, 2, "aic"])
def test_01_dependent_series(Y, lags):
    with pytest.raises(ValueError):
        lr.break_test(Y, lags=lags, nsim=19, seed=1)


def test_01_trace_against_least_squares():
    """The elimination against log determinants of residuals from separate QR fits."""
    Y = np.column_stack([_walk(3), _walk(4)])
    for lags in (0, 1, 2):
        r = lr.break_test(Y, lags=lags, date=60, nsim=19, seed=1)
        d = np.diff(Y, axis=0)
        d, b = d / d.std(axis=0), 59
        u = d - bk._null_mean(d[None], np.array([b]), "both")[0]
        S = np.cumsum(u, axis=0) - u
        i = np.arange(lags, u.shape[0])
        i = i[i != b]
        C = np.column_stack([i < b, i > b] + [u[i - j] for j in range(1, lags + 1)]).astype(float)
        res = lambda X: u[i] - X @ np.linalg.lstsq(X, u[i], rcond=None)[0]
        ld = lambda e: np.linalg.slogdet(e.T @ e)[1]
        assert r.stat == pytest.approx(i.size * (ld(res(C)) - ld(res(np.column_stack([C, S[i]])))), rel=1e-9)


@pytest.mark.parametrize("n,b", [(50, 16), (120, 40), (120, 41), (200, 70)])
def test_02_ramp_without_noise(n, b):
    x = np.maximum(0.0, np.arange(n) - b)
    for f in (lr.za_test, lr.bai_perron):
        with pytest.raises(Singular):
            f(x)


def test_02_constant_stretch_is_an_ordinary_segment():
    """A stretch without movement gives a singular segment regression, which must not spoil the partition."""
    x = np.r_[np.zeros(60), _walk(8, 60)]
    br = lr.bai_perron(x)
    assert all(isinstance(v, int) and 0 < v < 120 for v in br)
    # the partition is the best one: compare one break with a direct search
    t = np.arange(119) / 120
    rss = lambda a, c: (lambda X, y: np.sum((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2))(
        np.column_stack([np.ones(c - a), t[a:c], x[a:c]]), x[a + 1:c + 1])
    if len(br) == 1:
        w = int(0.15 * 119)
        best = min(range(w, 119 - w + 1), key=lambda c: rss(0, c) + rss(c, 119))
        assert rss(0, br[0] - 1) + rss(br[0] - 1, 119) == pytest.approx(rss(0, best) + rss(best, 119), abs=1e-8)


@pytest.mark.parametrize("kw", [{"lags": 0}, {"lags": 1}, {"lags": 3}, {"lags": "aic"}, {"lags": "bic", "model": "level"}, {"lags": 1, "date": "min"}])
def test_03_copies_of_the_data_are_ties(kw):
    for x in (_walk(0), _walk(3)):
        r = lr.break_test(x, signs=np.ones((99, 119)), **kw)
        assert (r.pvalue, r.pvalue_upper, r.reject) == (1.0, 1.0, False)


def test_03_copies_of_a_system_are_ties():
    Y = np.column_stack([_walk(0), _walk(1)])
    assert lr.break_test(Y, lags=1, signs=np.ones((99, 119))).pvalue == 1.0
    r = lr.joint_unit_root_test(Y, signs=np.ones((99, 119)))
    assert r.pvalue == 1.0 and set(r.component_pvalues.values()) == {1.0}


def test_04_undefined_paths_stop_the_joint_test():
    d = np.random.default_rng(71).choice([-1.0, 1.0], 99)
    with pytest.raises(Singular, match="99 of the 99 reference paths"):
        lr.joint_unit_root_test(np.r_[0, np.cumsum(d)], vector="none", weights=(0, 1, 0), signs=np.tile(d, (99, 1)))


def test_06_projection_that_leaves_nothing():
    for Y in (np.arange(100.0), np.column_stack([np.arange(100.0), _walk(1, 100)])):
        with pytest.raises(Singular):
            lr.johansen_eigen(Y, 0, "const")


def test_07_weights_are_not_changed():
    Y, w = np.column_stack([_walk(1), _walk(2)]), np.ones(3)
    w.setflags(write=False)
    a = lr.joint_unit_root_test(Y, vector="none", weights=w, nsim=99, seed=1)
    assert list(w) == [1, 1, 1] and a.pvalue == lr.joint_unit_root_test(Y, vector="none", nsim=99, seed=1).pvalue


def test_08_window_leaves_degrees_of_freedom():
    x = _walk(1, 130)
    with pytest.raises(ValueError, match=">= 94"):
        lr.rolling_lagged_test(x, window=80, k=42, p=1)
    r = lr.rolling_lagged_test(x, window=94, k=42, p=1, step=5)
    assert r.sign_t[0] == pytest.approx(lr.signed_root(x[:94], 42, 1)["adf_t"], rel=1e-9)


def test_10_inconclusive_joint_test_warns():
    x = np.cumsum(1.05 ** np.arange(150)) + _walk(2, 150)
    with pytest.warns(lr.CalibrationWarning, match="inconclusive"):
        r = lr.joint_unit_root_test(np.column_stack([x, _walk(5, 150)]), null_lags=1, nsim=99, seed=1)
    assert r.pvalue is None and r.reject is None


@pytest.mark.parametrize("c", [1e-200, 1e-6, 1e8, 1e200])
def test_12_units(c):
    x = _walk(0, 110)
    f = lambda v: (lr.lagged_series_test(v).statistic, lr.break_test(v, lags=1, nsim=49, seed=1).pvalue, lr.za_test(v).stat,
                   lr.ers_test(v).statistic, lr.threshold_test(v, nsim=99, seed=1).stat, lr.threshold_test(v, nsim=99, seed=1).pvalue,
                   lr.joint_unit_root_test(np.column_stack([v, v[::-1]]), nsim=99, seed=1).pvalue)
    assert f(x * c) == pytest.approx(f(x), rel=1e-7)
    assert lr.bai_perron(x * c) == lr.bai_perron(x)
    assert "do not vary" in lr.threshold_test(np.arange(80.0) * c, nsim=99, seed=1).note


def test_13_critical_values_give_their_level():
    for det in ("none", "const", "trend"):
        for level, c in lr.critical_values(1, det).items():
            assert lr.pvalue_from_table(c, 1, det) == level
    for bad in (-1.0, float("nan"), -np.inf):
        with pytest.raises(ValueError):
            lr.pvalue_from_table(bad)
    assert lr.pvalue_from_table(np.inf) == 0.001


def test_sign_matrices_and_quantiles_are_checked():
    x = _walk(1)
    for f in (lr.break_test, lr.threshold_test, lr.joint_unit_root_test):
        for bad in (np.ones((0, 119)), np.ones(119), np.ones((9, 118)), np.full((9, 119), np.nan)):
            with pytest.raises(ValueError):
                f(x, signs=bad)
    for q in ([np.nan], [], [0.3, np.inf]):
        with pytest.raises(ValueError):
            lr.threshold_test(x, quantiles=q)


def test_threshold_over_all_sign_vectors():
    """All 256 sign vectors of a path with eight moves. The score equals a separate least squares fit, and whichever
    vector is taken as the data, the share of p-values at or below any level is at most that level."""
    d = np.zeros(49)
    d[[3, 8, 14, 19, 27, 33, 38, 45]] = 1
    s = np.ones((256, 49))
    s[:, d != 0] = np.array(list(itertools.product([-1, 1], repeat=8)))
    P = np.column_stack([np.zeros(256), np.cumsum(s * d, axis=1)])
    qs = np.arange(10, 50, 5) / 100
    score, _, sl = bk._band_score(P, qs)
    used = np.array([ok for _, _, ok in sl])
    want = np.zeros(256)
    for i in range(256):
        z, y = P[i, :-1], np.diff(P[i])
        for j, q in enumerate(qs):
            if used[j, i]:
                lo, hi = np.quantile(z, [q, 1 - q])
                X = np.column_stack([np.ones(49), np.minimum(z - lo, 0), np.maximum(z - hi, 0)])
                e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
                want[i] = max(want[i], 1 - e @ e / np.sum((y - y.mean()) ** 2))
    assert score == pytest.approx(want, abs=1e-12)
    assert len(set(used.sum(axis=0))) > 1 and not used.any(axis=0).all()          # paths differ in the bands they allow
    p = np.array([np.mean(score >= v - 1e-10) for v in score])
    for a in (0.01, 0.05, 0.1, 0.25):
        assert np.mean(p <= a) <= a
