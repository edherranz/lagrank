"""Break and threshold tests: brute-force checks, shared reference values, invariance, size, errors."""
import csv
import pathlib

import numpy as np
import pytest

import lagrank as lr
from lagrank import breaks as bk

D = pathlib.Path(__file__).parent / "data"
B = np.loadtxt(D / "break_series.csv", delimiter=",", skiprows=1)
SG = np.loadtxt(D / "break_signs.csv", delimiter=",")
KW = {"default": {}, "bic": {"lags": "bic"}, "lags3": {"lags": 3}, "lags2": {"lags": 2}, "level": {"model": "level"},
      "known": {"date": 120, "lags": 1}, "min": {"date": "min", "lags": 1}}


def test_reference_values():
    n = 0
    for row in csv.DictReader(open(D / "expected_breaks.csv")):
        w = row["case"].split("_")
        if w[0] not in KW:
            continue
        kw = dict(KW[w[0]])
        if w[0] == "level" and w[-1] != "all":
            kw["lags"] = 0
        r = lr.break_test(B if w[-1] == "all" else B[:, int(w[-1]) - 1], signs=SG, **kw)
        assert r.stat == pytest.approx(float(row["stat"]), rel=1e-8) and r.pvalue == pytest.approx(float(row["pvalue"]), abs=1e-12)
        assert r.break_date + 1 == int(row["date"]) and r.lags == int(row["lags"])
        n += 1
    assert n == 19


@pytest.mark.parametrize("model,lags", [("both", 0), ("both", 3), ("level", 2)])
def test_lm_statistic_brute_force(model, lags):
    """Lee-Strazicich statistic from its definition: ordinary regressions with all dummies written out."""
    x, b = B[:, 1], 120
    t, d = np.arange(1, x.size), np.diff(x)
    dZ = np.column_stack([np.ones(t.size), t == b] + ([t >= b] if model == "both" else [])).astype(float)
    S = np.r_[0, np.cumsum(d - dZ @ np.linalg.lstsq(dZ, d, rcond=None)[0])]
    dS, r = np.diff(S), np.arange(lags, d.size)
    X = np.column_stack([S[r], dZ[r]] + [dS[r - i] for i in range(1, lags + 1)])
    c = np.linalg.lstsq(X, d[r], rcond=None)[0]
    e = d[r] - X @ c
    t_ratio = c[0] / np.sqrt(e @ e / (r.size - X.shape[1]) * np.linalg.inv(X.T @ X)[0, 0])
    got = lr.break_test(x, model=model, date=b, lags=lags, nsim=19, seed=1)
    assert got.stat == pytest.approx(t_ratio, rel=1e-8)
    # rank form: the lagged-series pair on the detrended series has LR = n log(1 + t^2/df)
    assert got.lr == pytest.approx((r.size - 1) * np.log1p(t_ratio ** 2 / (r.size - X.shape[1])), rel=1e-8)


def test_null_date_and_trace_brute_force():
    d = np.diff(B, axis=0)
    d = d / d.std(axis=0)
    rows = bk._rows(200, 0.15)
    for model in ("both", "level"):
        for cols in ([0], [0, 1, 2]):
            y, best = d[:, cols], []
            for b in rows:
                i = np.arange(199)
                Z = np.column_stack([np.ones(199), i == b] + ([i > b] if model == "both" else [])).astype(float)
                e = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
                best.append(np.linalg.slogdet(e.T @ e)[1])
            assert bk._null_date(y[None], model, rows)[0] == rows[int(np.argmin(best))]
    b, i, L = 119, np.arange(1, 199), 1
    u = d - bk._null_mean(d[None], np.array([b]), "both")[0]
    S = np.cumsum(u, axis=0) - u
    W = np.column_stack([np.ones(i.size), i == b, i > b, u[i - 1]]).astype(float)
    rs = lambda A, X: A - X @ np.linalg.lstsq(X, A, rcond=None)[0]
    e0, e1 = rs(u[i], W), rs(u[i], np.column_stack([W, S[i]]))
    trace = (i.size - 1) * (np.linalg.slogdet(e0.T @ e0)[1] - np.linalg.slogdet(e1.T @ e1)[1])
    assert bk._lm(u[None], np.array([b]), "both", L)[0] == pytest.approx(trace, rel=1e-8)


def test_invariance_to_break_units_and_trend():
    x, t = B[:, 1], np.arange(200)
    z = 1e3 * (x + 50 * (t >= 120) - 3 * np.maximum(t - 119, 0) + 0.4 * t + 7)
    for lags in (0, 2):
        a, b = (lr.break_test(v, date=120, lags=lags, signs=SG) for v in (x, z))
        assert a.stat == pytest.approx(b.stat, rel=1e-7) and a.pvalue == b.pvalue
        assert b.level_shift[0] == pytest.approx(1e3 * (a.level_shift[0] + 50 - 0), rel=1e-6)
        assert b.slope_change[0] == pytest.approx(1e3 * (a.slope_change[0] - 3), rel=1e-6)
    c, e = lr.break_test(B, signs=SG, lags=1), lr.break_test(B[:, [2, 0, 1]] * [1, -5, .01], signs=SG, lags=1)
    assert c.stat == pytest.approx(e.stat, rel=1e-7) and c.pvalue == e.pvalue and c.break_date == e.break_date


def test_zivot_andrews_against_statsmodels_regression():
    sm = pytest.importorskip("statsmodels.api")
    x, T = B[:, 0], 200
    for model, lags in (("level", 0), ("trend", 1), ("both", 2)):
        t, dx, best = np.arange(lags + 1, T), np.diff(x), []
        first = lags + (2 if model == "level" else 3)      # one earlier the ramp is collinear with the trend
        for b in range(first, T - 2):
            X = [np.ones(t.size), t, x[t - 1]] + [dx[t - 1 - i] for i in range(1, lags + 1)]
            X += [t >= b] * (model != "trend") + [np.maximum(t - b + 1, 0)] * (model != "level")
            best.append(sm.OLS(dx[t - 1], np.column_stack(X).astype(float)).fit().tvalues[2])
        r = lr.za_test(x, model, lags)
        assert r.stat == pytest.approx(min(best), rel=1e-7) and r.breaks == [first + int(np.argmin(best))]


def test_bai_perron_and_procedures_of_the_thesis():
    rng = np.random.default_rng(5)
    e, t = rng.standard_normal(300), np.arange(300)
    x = np.zeros(300)
    for i in range(1, 300):
        x[i] = 0.3 * x[i - 1] + e[i]
    x = x + 30 * (t >= 180)
    assert lr.bai_perron(x) == [180]
    h = lr.hbpza_test(x)
    assert h.reject and h.breaks == [180]
    parts = [lr.za_test(x[:180], "trend").stat, lr.za_test(x[180:], "trend").stat]
    assert h.stat == pytest.approx(0.6 * parts[0] + 0.4 * parts[1])
    s = lr.segment_adf_test(x)
    assert [(q["start"], q["end"], q["order"]) for q in s] == [(0, 179, "I(0)"), (180, 299, "I(0)")]
    assert s[0]["stat"] == pytest.approx(lr.adf_tau(x[:180], 0, "trend")[0])
    a = lr.za_lagged_test(x)
    assert a.reject == (lr.za_test(x, "trend").reject or lr.lagged_series_test(x).statistic >= 20.09299) and a.details["lagged-series statistic"] == pytest.approx(lr.lagged_series_test(x).statistic, abs=1e-4)
    for r in (h, a, lr.za_test(x)):
        assert "decision" in str(r)


def test_break_under_the_null_is_not_a_rejection():
    """Zivot-Andrews rejects a random walk with a slope change; the break test holds its level."""
    t, za, bt = np.arange(150), 0, 0
    for i in range(200):
        x = np.cumsum(np.random.default_rng(i).standard_normal(150)) + 2.0 * np.maximum(t - 74, 0)
        za += lr.za_test(x).reject
        bt += lr.break_test(x, nsim=39, seed=i).reject
    assert za > 150 and bt / 200 < 0.05 + 3.3 * np.sqrt(0.05 * 0.95 / 200)


def test_threshold_brute_force_and_symmetry():
    x = B[:, 1] - np.r_[np.zeros(120), 4 + 0.8 * np.arange(1, 81)]
    z, y, best = x[:-1], np.diff(x), []
    for q in np.arange(10, 50, 5) / 100:
        lo, hi = np.quantile(z, [q, 1 - q])
        X = np.column_stack([np.ones(199), np.minimum(z - lo, 0), np.maximum(z - hi, 0)])
        e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        s0 = np.sum((y - y.mean()) ** 2)
        best.append((s0 - e @ e) / 2 / (e @ e / 196))
    r = lr.threshold_test(x, signs=SG)
    assert r.stat == pytest.approx(max(best), rel=1e-8) and r.reject and max(r.slopes) < 0
    m = lr.threshold_test(-5 * x + 3, signs=SG)
    assert m.stat == pytest.approx(r.stat, rel=1e-8) and m.pvalue == r.pvalue
    assert "Threshold test" in str(r)


def test_errors_warnings_and_output():
    x = B[:, 0]
    for bad in (dict(lags="hq"), dict(lags=-1), dict(date="max"), dict(date=199), dict(trim=0.6), dict(model="trend"), dict(nsim=9), dict(signs=SG[:, 1:])):
        with pytest.raises(ValueError):
            lr.break_test(x, **bad)
    for y in (x[:25], np.ones(100), np.r_[x, np.nan]):
        with pytest.raises(ValueError):
            lr.break_test(y)
    with pytest.raises(ValueError):
        lr.break_test(B, date="min")
    with pytest.raises(ValueError):
        lr.za_test(x, level=0.07)
    with pytest.raises(ValueError):
        lr.threshold_test(x, quantiles=[0.6])
    with pytest.warns(lr.CalibrationWarning):
        lr.break_test(x[:80], nsim=19, seed=1)
    with pytest.warns(lr.CalibrationWarning, match="inconclusive"):
        r = lr.break_test(np.cumsum(1.05 ** np.arange(200)) + x, lags=1, nsim=19, seed=1)
    assert r.pvalue is None and r.pvalue_upper is None and r.reject is None and np.isfinite(r.stat) and "inconclusive" in str(r)
    assert "3 random walks" in str(lr.break_test(B, nsim=19, seed=1)) and "explosive" in str(lr.break_test(x, nsim=19, seed=1))


def test_threshold_pvalues_with_ties():
    """Discrete increments must not give zero p-values or excess rejections."""
    for prob, seed in (((0.5, 0.0, 0.5), 1), ((0.1, 0.8, 0.1), 2)):
        rng, rej, reps = np.random.default_rng(seed), 0, 400
        for i in range(reps):
            d = rng.choice([-1.0, 0.0, 1.0], size=49, p=prob)
            if not d.any():
                continue
            r = lr.threshold_test(np.r_[0, np.cumsum(d)], nsim=99, seed=i)
            assert 0.01 <= r.pvalue <= 1
            rej += r.reject
        assert rej / reps < 0.05 + 3.3 * np.sqrt(0.05 * 0.95 / reps)
    r = lr.threshold_test(np.arange(100) % 2, nsim=99, seed=1)
    assert r.pvalue == 1 and "uninformative" in r.note and np.isnan(r.stat)


def test_exact_fits_are_errors():
    """No p-value and no decision from a regression without residuals."""
    ramp = np.maximum(np.arange(100.0) - 49, 0)
    for f in (lambda: lr.break_test(ramp, lags=0, nsim=99, seed=5), lambda: lr.break_test(ramp, nsim=99), lambda: lr.za_test(np.ones(100)),
              lambda: lr.za_test(ramp), lambda: lr.hbpza_test(np.repeat(ramp, 2)), lambda: lr.bai_perron(np.ones(200)),
              lambda: lr.break_test(np.column_stack([B[:, 0], 2 * B[:, 0]]), nsim=99), lambda: lr.threshold_test(np.ones(60)),
              lambda: lr.break_test(B[:, 0] + 1e16, nsim=99)):
        with pytest.raises(ValueError):
            f()


def test_large_level():
    """Rounding at a level of 1e10 changes neither the date nor, materially, the statistic."""
    a, b = lr.break_test(B[:, 0], lags=0, signs=SG), lr.break_test(np.round(B[:, 0], 2) + 1e10, lags=0, signs=SG)
    assert b.stat == pytest.approx(a.stat, abs=0.05) and b.break_date == a.break_date


def test_bootstrap_replays_the_data_with_positive_signs():
    """With all signs +1 the fitted null model returns the observed path, the break row included."""
    d = np.diff(B, axis=0)
    for cols in ([0], [0, 1, 2]):
        y = d[None][:, :, cols]
        for lags in (0, 1, 3):
            b = np.array([119])
            mu = bk._null_mean(y, b, "both")
            assert bk._null_paths(mu, y - mu, b, lags, np.ones((1, 199)))[0] == pytest.approx(y[0], abs=1e-10)


def test_threshold_is_invariant_to_scale_and_shift():
    """Rounding must not turn tied levels into regressors."""
    walks = [B[:, 0], np.cumsum(np.random.default_rng(4).choice([-1.0, 0.0, 1.0], size=150, p=[0.1, 0.8, 0.1]))]
    for x in walks:
        a = lr.threshold_test(x, nsim=199, seed=1)
        for c, m in ((0.1, 0), (1e-6, 0), (1e8, 0), (0.1, 1e4), (1, 1e6), (-3, 0)):
            b = lr.threshold_test(c * x + m, nsim=199, seed=1)
            assert (b.pvalue, b.reject) == (a.pvalue, a.reject) and b.stat == pytest.approx(a.stat, rel=1e-6)


def test_pvalues_are_attainable_ranks():
    """Every p-value is j/(paths + 1) with j >= 1, for continuous, tied and heavy-tailed increments."""
    rng = np.random.default_rng(11)
    for d in (rng.standard_normal(149), rng.choice([-1.0, 1.0], 149), rng.standard_t(1, 149)):
        x = np.r_[0, np.cumsum(d)]
        r, h = lr.break_test(x, lags=1, nsim=39, seed=2), lr.threshold_test(x, nsim=39, seed=2)
        for p in (r.pvalue, r.pvalue_upper, h.pvalue):
            assert p >= 1 / 40 and p * 40 == pytest.approx(round(p * 40), abs=1e-9)
        assert r.pvalue + r.pvalue_upper >= 1


@pytest.mark.parametrize("model", ["level", "both"])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_matched_lag_pair(model, k):
    """`lr` is the lag-pair statistic with p = k - 1 only if the pair is built from the cumulated
    residuals on the same rows, with the impulse and the split means removed from both blocks (lags = 2k - 1)."""
    x, row, q, p = B[:, 0], 119, 2 * k - 1, k - 1
    r = lr.break_test(x, model=model, lags=q, date=row + 1, signs=SG)
    d = np.diff(x)
    u = d - bk._null_mean(d[None, :, None], np.array([row]), model)[0, :, 0]
    S, i = np.r_[0, np.cumsum(u)], np.arange(q, u.size)
    D = [np.ones(i.size), i == row] + ([i > row] if model == "both" else [])
    shared = np.column_stack(D + [u[i - j] for j in range(1, p + 1)] + [u[i - k - j] for j in range(1, p + 1)]).astype(float)
    Q = np.linalg.qr(shared)[0]
    R0, R1 = (np.linalg.qr(Z - Q @ (Q.T @ Z))[0] for Z in (np.column_stack([u[i], u[i - k]]), np.column_stack([S[i], S[i - k]])))
    lam = np.linalg.svd(R0.T @ R1, compute_uv=False)[1] ** 2
    N = i.size - 1                                             # the impulse removes one row
    assert -N * np.log1p(-lam) == pytest.approx(r.lr, rel=1e-8)
