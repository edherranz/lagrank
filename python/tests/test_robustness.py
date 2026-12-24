"""Nearly exact fits, large drifts, collinear regressors, statistics that must not depend on the reference paths.
The same cases are in r/lagrank/tests/test-robustness.R."""
import re

import numpy as np
import pytest

import lagrank as lr
from lagrank import core

Singular = lr.SingularRegressionError
T = np.arange(120.0)


def _walk(seed, n=120):
    return np.random.default_rng(seed).normal(size=n).cumsum()


@pytest.mark.parametrize("date", ["null", "min"])
@pytest.mark.parametrize("eps", [0.0, 1e-10, 1e-7])
def test_01_nearly_exact_broken_trend(date, eps):
    with pytest.raises(Singular):
        lr.break_test(np.maximum(0, T - 60) + eps * _walk(42), lags=0, date=date, nsim=49, seed=1)


@pytest.mark.parametrize("c", [1e3, 1e6, 1e8])
def test_02_break_test_ignores_a_drift(c):
    x = _walk(1)
    for kw in ({"lags": 1}, {"lags": 0, "model": "level"}, {"lags": "aic"}):
        a, b = (lr.break_test(v, nsim=49, seed=1, **kw) for v in (x, x + c * T))
        assert b.stat == pytest.approx(a.stat, abs=1e-5) and (b.pvalue, b.break_date) == (a.pvalue, a.break_date)
    Y = np.column_stack([x, _walk(2)])
    assert lr.break_test(Y + c * T[:, None], lags=1, nsim=49, seed=1).stat == pytest.approx(lr.break_test(Y, lags=1, nsim=49, seed=1).stat, abs=1e-5)


def test_03_exact_fit_of_the_signing_regression_on_a_path():
    """The first copy is a sum of two cosines: exact with three lagged differences, while the lag pair is regular."""
    x, rng = np.cos(0.3 * T) + np.cos(0.7 * T), np.random.default_rng(5)
    S = rng.choice([-1.0, 1.0], size=(19, 119))
    Y = np.column_stack([np.r_[0, np.cumsum(S[0] * np.diff(x))], _walk(6)])
    with pytest.raises(Singular, match="1 of the 19 reference paths"):
        lr.joint_unit_root_test(Y, k=3, p=0, signs=S, level=0.1)


@pytest.mark.parametrize("model", ["level", "trend", "both"])
def test_04_lagged_differences_collinear_with_the_trend(model):
    x = np.arange(100.0) ** 2
    x[-1] += 500
    with pytest.raises(Singular):
        lr.za_test(x, model=model, lags=1)


def test_05_ers_tests_without_residual():
    q = np.arange(100.0) ** 2
    for kw in ({"type": "ptest", "lags": 0}, {"type": "ptest", "lags": "bic"}, {"type": "dfgls", "lags": "bic"}):
        with pytest.raises(Singular):
            lr.ers_test(q, det="trend", **kw)


def test_05_dfgls_of_a_straight_line():
    for lags in (0, 2, "bic"):
        with pytest.raises(Singular):
            lr.ers_test(T, type="dfgls", det="trend", lags=lags)


def test_06_reported_statistics_do_not_depend_on_the_paths():
    d = np.random.default_rng(123).standard_normal((119, 2))
    d[20] = 1e-8
    Y, F = np.vstack([np.zeros(2), d.cumsum(axis=0)]), np.ones((19, 119))
    F[:, 20] = -1
    a, b = lr.joint_unit_root_test(Y, nsim=19, seed=1, level=0.1), lr.joint_unit_root_test(Y, signs=F, level=0.1)
    assert a.statistics == b.statistics and np.array_equal(a.roots, b.roots)
    assert b.statistics["upper"] == b.roots.max() and b.statistics["lower"] == -b.roots.min()


def test_08_arguments_of_bai_perron():
    x = _walk(3)
    for kw in ({"max_breaks": 1.5}, {"max_breaks": -1}, {"h": 0}, {"h": 0.6}, {"h": 1.5}, {"h": float("nan")}):
        with pytest.raises(ValueError):
            lr.bai_perron(x, **kw)
    assert lr.bai_perron(x, max_breaks=0) == [] and len(lr.bai_perron(x, h=0.5)) <= 1


def test_09_class_of_the_error():
    with pytest.raises(Singular):
        lr.signed_root(np.cos(0.3 * T) + np.cos(0.7 * T), k=3, p=0)


def test_10_ties_are_the_same_after_a_change_of_sign():
    v = np.array([10.0, 10.0 - 5e-9, 3.0, 10.0 - 1.4e-8])
    same = lambda s: s[:, None] == s[None, :]
    assert np.array_equal(same(core._snap(v)), same(core._snap(-v)))


def test_sweep_first_of_equal_dates():
    assert core._first_min(np.array([3.0, 1.0 + 1e-13, 2.0, 1.0])) == 1
    r = lr.break_test(np.maximum(0, T - 45), model="level", lags=0, date="min", nsim=19, seed=1)
    assert np.isfinite(r.stat)


# The statistic against 60-digit arithmetic when the drift is a million times the shocks: x + c t, x = sin(t^2)
@pytest.mark.parametrize("p,c", [(0, 1e6), (1, 1e6), (0, 3e6)])
def test_sweep_statistic_with_a_large_drift(p, c):
    mp = pytest.importorskip("mpmath")
    x = np.sin(T ** 2) + c * T
    with mp.workdps(60):
        z = [mp.mpf(float(v)) for v in x]
        Y = [(z[t], z[t - 3]) for t in range(3, 120)]
        d = [(a[0] - b[0], a[1] - b[1]) for a, b in zip(Y[1:], Y[:-1])]
        r = range(p, len(d))
        W = mp.matrix([[1] + [d[i - j][s] for j in range(1, p + 1) for s in (0, 1)] for i in r])
        G = mp.inverse(W.T * W)
        R0, R1 = (Z - W * (G * (W.T * Z)) for Z in (mp.matrix([list(d[i]) for i in r]), mp.matrix([list(Y[i]) for i in r])))
        M = mp.inverse(R1.T * R1) * (R1.T * R0) * mp.inverse(R0.T * R0) * (R0.T * R1)
        tr, det = M[0, 0] + M[1, 1], M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
        want = float(-len(d[p:]) * mp.log(1 - (tr - mp.sqrt(tr * tr - 4 * det)) / 2))
    assert lr.lagged_series_test(x, k=3, p=p).statistic == pytest.approx(want, rel=1e-4)


# ---- results that must not change with the level, the drift or the sign: integer walks, so that the changes are exact ----
W = np.cumsum(np.round(64 * np.random.default_rng(3).standard_normal((120, 2))), axis=0)
D = 64.0 * np.arange(120)                                            # a drift of one shock per date


@pytest.mark.parametrize("model", ["level", "trend", "both"])
@pytest.mark.parametrize("lags", [0, 2])
def test_za_does_not_depend_on_a_drift(model, lags):
    a = lr.za_test(W[:, 0], model, lags)
    for c in (1e4, 25e3, 3e4, 1e6, 1e8):
        b = lr.za_test(W[:, 0] + c * D, model, lags)
        assert b.stat == pytest.approx(a.stat, rel=1e-4) and b.breaks == a.breaks


def test_za_hybrids_do_not_depend_on_a_drift():
    a, h = lr.za_lagged_test(W[:, 0]), lr.hbpza_test(W[:, 0])
    for c in (25e3, 1e6):
        assert lr.za_lagged_test(W[:, 0] + c * D).stat == pytest.approx(a.stat, rel=1e-6)
        g = lr.hbpza_test(W[:, 0] + c * D)
        assert g.stat == pytest.approx(h.stat, rel=1e-6) and g.breaks == h.breaks


@pytest.mark.parametrize("kw", [{"null_lags": 1}, {"rank": 1}, {"rank": 1, "null_lags": 2}])
def test_joint_bootstrap_does_not_depend_on_the_level(kw):
    a, b = (lr.joint_unit_root_test(Y, nsim=39, seed=1, level=0.1, **kw) for Y in (W, W + 1e14))
    assert a.pvalue == b.pvalue
    assert list(b.statistics.values()) == pytest.approx(list(a.statistics.values()), rel=1e-9)


def test_alternating_root_does_not_depend_on_the_level():
    x = W[:, 0] * (-1.0) ** np.arange(120)
    a = lr.alternating_root_test(x)
    assert lr.alternating_root_test(x + 1e8).statistic == pytest.approx(a.statistic, rel=1e-6)
    t = lr.alternating_root_test(x, det="trend")
    assert lr.alternating_root_test(x + 1e8 + 1e3 * D, det="trend").statistic == pytest.approx(t.statistic, rel=1e-6)
    # a level of three shocks used to double the size: 200 true nulls
    e = np.random.default_rng(4).standard_normal((200, 150))
    X = 3 + np.cumsum(e, axis=1) * (-1.0) ** np.arange(150)
    assert np.mean([lr.alternating_root_test(v).pvalue <= 0.05 for v in X]) <= 0.09


@pytest.mark.parametrize("f", [lr.johansen_eigen, lr.break_test, lr.joint_unit_root_test, lr.stacked_rank_test])
def test_a_matrix_without_columns(f):
    with pytest.raises(ValueError, match="Y must be"):
        f(np.empty((100, 0)))


# ---- root at -1: preparation of the data and of the simulated series, straight lines ----
@pytest.mark.parametrize("x", [0.3 * T, 5.7 + 1.3 * T, 0.3 * T + 1e-13 * W[:, 0], T, 2 + 0.7 * T + 3 * (-1.0) ** T])
def test_alternating_root_on_a_line(x):
    with pytest.raises(Singular):
        lr.alternating_root_test(x, det="trend")


@pytest.mark.parametrize("det", ["const", "trend"])
@pytest.mark.parametrize("n", [59, 60])
def test_alternating_root_treats_simulated_series_like_the_data(det, n):
    s = (-1.0) ** np.arange(n)
    x = W[:n, 0] * s
    a = lr.alternating_root_test(x, det=det, pvalue="simulate", nsim=99, seed=7)
    rng = np.random.default_rng(7)
    ref = [lr.alternating_root_test(s * rng.standard_normal(n).cumsum(), det=det, pvalue="simulate", nsim=1, seed=1).statistic for _ in range(99)]
    assert a.pvalue == (1 + sum(v >= a.statistic for v in ref)) / 100
    # the starting value does not matter
    b = lr.alternating_root_test(x + 1e6 * s, det=det, pvalue="simulate", nsim=99, seed=7)
    assert b.statistic == pytest.approx(a.statistic, rel=1e-7) and b.pvalue == a.pvalue


def test_alternating_root_without_data():
    with pytest.raises(ValueError, match="too short"):
        lr.alternating_root_test(np.array([]))


# ---- decisions that the tables cannot make ----
def test_levels_beyond_the_tables():
    e = np.random.default_rng(1).standard_normal((200, 26))
    for level in (0.0005, 0.9995):
        with pytest.raises(ValueError, match="censored"):
            lr.stacked_rank_test(e[:, :2], level=level)
        with pytest.raises(ValueError, match="censored"):
            lr.segment_adf_test(e[:, 0], level=level)
    with pytest.raises(ValueError, match="censored"):
        lr.joint_unit_root_test(e[:, :2], level=0.003, nsim=1999, series_pvalue="table")
    with pytest.raises(ValueError, match="censored"):                # 52 single-series tests at 5%
        lr.joint_unit_root_test(e.cumsum(axis=0), vector="none", nsim=99, series_pvalue="table")
    assert "<= 0.004" in str(lr.joint_unit_root_test(e[:, :2], nsim=99, seed=1, series_pvalue="table"))


def test_results_do_not_share_their_critical_values():
    for f in (lr.za_test, lr.hbpza_test, lr.za_lagged_test):
        a = f(W[:, 0])
        want = dict(a.critical)
        a.critical[0.05] = 100
        b = f(W[:, 0])
        assert b.critical == want and b.reject == (b.stat < want[0.05])


@pytest.mark.parametrize("cutoff", [-1.0, np.nan, np.inf, None, True, "20"])
def test_cutoff(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        lr.za_lagged_test(W[:, 0], cutoff=cutoff)
    for rule in ("thesis", "calibrated"):
        with pytest.raises(ValueError, match="cutoff"):
            lr.ers_lagged_test(W[:, 0], rule=rule, cutoff=cutoff)


def test_za_lagged_components_under_a_drift():
    a, b = lr.za_lagged_test(W[:, 0]), lr.za_lagged_test(W[:, 0] + 1e4 * D)
    assert b.stat == pytest.approx(a.stat, rel=1e-8)
    want = lr.lagged_series_test(W[:, 0] + 1e4 * D).statistic      # constant only: this part does change with a drift
    assert b.details["lagged-series statistic"] == pytest.approx(want, abs=1e-4)
    assert b.reject == (b.stat < b.critical[0.05] or want >= 20.09299)
    with pytest.raises(Singular):
        lr.za_lagged_test(W[:, 0] + 1e9 * D)


def test_tied_dates_under_a_drift():
    for seed in range(40):
        rng = np.random.default_rng(seed)
        x = rng.choice([-1.0, 1.0], size=120).cumsum()
        S = rng.choice([-1.0, 1.0], size=(19, 119))
        a, b = (lr.break_test(z, "level", 0, "min", signs=S, level=0.1) for z in (x, x + 1e8 * T))
        assert (a.break_date, a.pvalue) == (b.break_date, b.pvalue)


def test_warnings_for_short_series():
    with pytest.warns(lr.CalibrationWarning, match="length 30"):
        lr.partner_test(W[:30, 0], lr.ma_weights(3))
    with pytest.warns(lr.CalibrationWarning, match="length 120"):
        lr.ers_lagged_test(W[:, 0], det="const", det_lagged="trend")
    with pytest.warns(lr.CalibrationWarning, match="shortest segment"):
        lr.segment_adf_test(W[:35, 0])


def test_a_level_exactly_at_the_resolution():
    # 1 - 0.9 is slightly below 0.1 in floating point
    e = np.random.default_rng(2).standard_normal(200)                  # stationary: both ERS p-values are the smallest possible
    for level, share in ((0.01, 0.9), (0.005, 0.8), (0.002, 0.5)):
        a = lr.ers_lagged_test(e, level=level, right_share=share)
        assert a.pvalue_left == 0.001 and a.pvalue == pytest.approx(level) and not a.unit_root
    b = lr.ers_lagged_test(e, level=0.1, right_share=0.9, pvalue="simulate", nsim=99, seed=1)
    assert b.pvalue_left == 0.01 and b.pvalue == pytest.approx(0.1) and not b.unit_root


def test_break_test_states_the_length_it_needs():
    for n, Y in ((40, W[:40, 0]), (60, W[:60, 0]), (40, W[:40])):
        for kw in ({}, {"lags": 4}):
            try:
                lr.break_test(Y, nsim=19, level=0.1, seed=1, **kw)
                continue
            except ValueError as e:
                need = int(re.search(r"at least (\d+)", str(e)).group(1))
            Z = np.concatenate([W, W + W[-1] + 1])
            Z = Z[:, 0] if Y.ndim == 1 else Z
            lr.break_test(Z[:need], nsim=19, level=0.1, seed=1, **kw)
            with pytest.raises(ValueError, match="too short"):
                lr.break_test(Z[:need - 1], nsim=19, level=0.1, seed=1, **kw)
