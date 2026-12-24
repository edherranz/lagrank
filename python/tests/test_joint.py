"""Tests for the joint two-sided test: sign-flip calibration, null models with lags or positive rank, weights,
single-series p-values."""
import csv
import pathlib

import numpy as np
import pytest

import lagrank as lr
from lagrank.joint import _components

DATA = pathlib.Path(__file__).parent / "data"
S = np.loadtxt(DATA / "series.csv", delimiter=",", skiprows=1)
YJ = S[:, [0, 3, 5]]
SG = np.loadtxt(DATA / "joint_signs.csv", delimiter=",")
YC = np.column_stack([S[:, 0], S[:, 0] + S[:, 1], S[:, 3]])        # cointegrated: random walk, the same plus a stationary series, another
OPTIONS = {"weights": (YJ, {"weights": (1, 2, 0.5)}), "upper_only": (YJ, {"weights": {"vector": 0, "lower": 0}}),
           "null_lags_1": (YJ, {"null_lags": 1}), "rank_1": (YC, {"rank": 1}),
           "rank_1_stack": (YC, {"rank": 1, "vector": "stack", "null_lags": 2}), "rank_0_on_cointegrated": (YC, {}),
           "series_table": (YJ, {"series_pvalue": "table"}),
           "series_table_upper_rank_1": (YC, {"series_pvalue": "table", "rank": 1, "weights": {"lower": 0}})}


def system(seed, L=160, n=3, corr=0.5, root=None):
    rng = np.random.default_rng(seed)
    E = rng.standard_normal((L, n)) @ np.linalg.cholesky((1 - corr) * np.eye(n) + corr).T
    Y = np.zeros((L, n))
    A = np.ones(n)
    if root is not None:
        A[0] = root
    for t in range(1, L):
        Y[t] = A * Y[t - 1] + E[t]
    return Y


def test_joint_reference():
    """Fixed series and fixed sign flips; shared with the R package."""
    for row in csv.DictReader(open(DATA / "expected_joint.csv")):
        r = lr.joint_unit_root_test(YJ, vector=row["vector"], signs=SG)
        assert r.pvalue == pytest.approx(float(row["pvalue"]), abs=1e-12) and r.nsim == 39
        for key, col in (("upper", "stat_upper"), ("lower", "stat_lower"), ("vector", "stat_vector")):
            if row[col] != "NA":
                assert r.statistics[key] == pytest.approx(float(row[col]), rel=1e-8)
        assert r.series_upper + 1 == int(row["series_upper"]) and r.series_lower + 1 == int(row["series_lower"])


def test_batch_statistics_equal_the_package_functions():
    Y = system(3, L=205, n=4)
    C = _components((Y - Y[0])[None], 3, 1, "direct", 0)[0][0]
    roots = np.array([lr.signed_root(Y[:, j])["root"] for j in range(4)])
    eig, _, nobs = lr.johansen_eigen(Y, 0, "const")
    assert C[3:] == pytest.approx(roots, rel=1e-9) and C[1] == pytest.approx(roots.max()) and C[2] == pytest.approx(-roots.min())
    assert C[0] == pytest.approx(-nobs * np.log1p(-eig).sum(), rel=1e-9)
    V = _components((Y - Y[0])[None], 3, 1, "stack", 0)[0][0, 0]
    assert V == pytest.approx(lr.stacked_rank_test(Y, pvalue="simulate", nsim=19, seed=0).table[0]["statistic"], rel=1e-9)
    C2 = _components((Y - Y[0])[None], 4, 2, "direct", 2)[0][0]
    assert C2[3:] == pytest.approx([lr.signed_root(Y[:, j], 4, 2)["root"] for j in range(4)], rel=1e-9)
    e2, _, n2 = lr.johansen_eigen(Y, 2, "const")
    assert C2[0] == pytest.approx(-n2 * np.log1p(-e2).sum(), rel=1e-9)


def test_joint_properties():
    Y = system(5)
    a = lr.joint_unit_root_test(Y, nsim=99, seed=7)
    b = lr.joint_unit_root_test(Y, nsim=99, seed=7)
    assert a.pvalue == b.pvalue and 0 < a.pvalue <= 1 and a.n == 3 and "Joint two-sided test" in str(a)
    sg = np.random.default_rng(1).choice([-1.0, 1.0], size=(59, Y.shape[0] - 1))
    base = lr.joint_unit_root_test(Y, signs=sg)
    for Z in (Y * np.array([1e-3, 3.0, 1e4]) + np.array([5e3, 0.0, -2.0]), -Y, Y[:, [2, 0, 1]]):
        assert lr.joint_unit_root_test(Z, signs=sg).pvalue == pytest.approx(base.pvalue, abs=1e-12)
    one = lr.joint_unit_root_test(Y[:, 0], nsim=59, seed=1, vector="none", names=["only"])
    assert one.n == 1 and "only" in str(one)


def test_joint_detects_a_mildly_explosive_series_and_holds_size():
    r = lr.joint_unit_root_test(system(11, L=205, n=4, root=1.03), nsim=199, seed=1, names=list("abcd"))
    assert r.reject and r.pvalue <= 0.01 and "largest signed root" in r.leading and r.names[r.series_upper] == "a"
    rej = np.mean([lr.joint_unit_root_test(system(1000 + i, L=120), nsim=59, seed=i).reject for i in range(200)])
    assert rej < 0.05 + 3.3 * np.sqrt(0.05 * 0.95 / 200)              # valid for any sample size under sign symmetry


def test_joint_bad_arguments():
    Y = system(5)
    for kw in ({"vector": "both"}, {"nsim": 10}, {"level": 0}, {"lags": -1}, {"k": 2, "p": 2}, {"names": ["a"]},
               {"signs": np.ones((30, 5))}, {"signs": np.zeros((30, Y.shape[0] - 1))}):
        with pytest.raises(ValueError):
            lr.joint_unit_root_test(Y, **kw)
    with pytest.raises(ValueError):
        lr.joint_unit_root_test(np.r_[Y, [[np.nan, 0, 0]]])
    with pytest.raises(ValueError):
        lr.joint_unit_root_test(Y[:20])


def test_joint_options_reference():
    """Weights, null models with lags and with positive rank, single-series p-values; shared with the R package."""
    rows = list(csv.DictReader(open(DATA / "expected_joint_options.csv")))
    assert {row["case"] for row in rows} == set(OPTIONS)
    for row in rows:
        data, kw = OPTIONS[row["case"]]
        r = lr.joint_unit_root_test(data, signs=SG, **kw)
        assert r.pvalue == pytest.approx(float(row["pvalue"]), abs=1e-12)
        assert r.null_root == pytest.approx(float(row["null_root"]), abs=1e-7)
        assert r.statistics["vector"] == pytest.approx(float(row["stat_vector"]), rel=1e-8)
        for tail in ("upper", "lower"):
            for j in range(3):
                want = row[f"p_{tail}_{j + 1}"]
                got = r.series_pvalues[tail][j]
                assert np.isnan(got) if want == "NA" else got == pytest.approx(float(want), abs=1e-12)


def test_weights():
    Y = system(5)
    sg = np.random.default_rng(2).choice([-1.0, 1.0], size=(99, Y.shape[0] - 1))
    base = lr.joint_unit_root_test(Y, signs=sg)
    for w in ((1, 1, 1), (4, 4, 4), {"vector": 1}, {}):                       # only the ratios count; names left out keep weight one
        r = lr.joint_unit_root_test(Y, signs=sg, weights=w)
        assert r.pvalue == base.pvalue and r.weights == {"vector": 1.0, "upper": 1.0, "lower": 1.0}
    # one departure alone: the joint p-value is that component's own p-value
    for key in ("vector", "upper", "lower"):
        r = lr.joint_unit_root_test(Y, signs=sg, weights={k: float(k == key) for k in ("vector", "upper", "lower")})
        assert r.pvalue == pytest.approx(base.component_pvalues[key], abs=1e-12) and r.leading == lr.joint._FULL[key]
        assert all(np.isnan(v) for k, v in r.component_pvalues.items() if k != key)
    up = lr.joint_unit_root_test(Y, signs=sg, weights={"vector": 0, "lower": 0})
    assert np.all(np.isnan(up.series_pvalues["lower"])) and np.all(up.series_pvalues["upper"] <= base.series_pvalues["upper"] + 1e-12)
    assert "the upper tail" in str(up) and "weights:" in str(up)
    # vector = "none" is the same as a zero weight on the system statistic
    assert lr.joint_unit_root_test(Y, signs=sg, vector="none").pvalue == lr.joint_unit_root_test(Y, signs=sg, weights=(0, 1, 1)).pvalue
    # more weight on a departure cannot raise the p-value when that departure leads
    lead = max(("upper", "lower"), key=lambda k: -base.component_pvalues[k])
    heavy = lr.joint_unit_root_test(Y, signs=sg, weights={lead: 3})
    assert heavy.component_pvalues == base.component_pvalues
    for bad in ((1, 1), (1, -1, 1), (0, 0, 0), {"upper": float("nan")}, {"left": 1}, {"vector": 0, "upper": 0, "lower": 0}):
        with pytest.raises(ValueError):
            lr.joint_unit_root_test(Y, signs=sg, weights=bad)
    with pytest.raises(ValueError):
        lr.joint_unit_root_test(Y, signs=sg, vector="none", weights={"upper": 0, "lower": 0})


def test_rank_and_null_lags():
    Y = system(5)
    sg = np.random.default_rng(2).choice([-1.0, 1.0], size=(99, Y.shape[0] - 1))
    a = lr.joint_unit_root_test(Y, signs=sg)
    assert a.method == "sign flips" and a.rank == 0 and a.null_lags == 0 and a.null_root == 0.0
    b = lr.joint_unit_root_test(Y, signs=sg, null_lags=1)
    assert b.method == "restricted wild bootstrap" and b.null_lags == 1 and 0 < b.null_root < 1
    assert b.statistics == pytest.approx(a.statistics) and "fitted under the null (1 lagged difference," in str(b)
    c = lr.joint_unit_root_test(YC, signs=SG, rank=1)
    assert c.rank == 1 and c.null_lags == c.lags == 1 and c.method == "restricted wild bootstrap" and "1 stationary combination," in str(c)
    # the system statistic for rank 1 is the trace statistic without the largest eigenvalue
    eig, _, nobs = lr.johansen_eigen(YC, 1, "const")
    assert c.statistics["vector"] == pytest.approx(-nobs * np.log1p(-eig[1:]).sum(), rel=1e-9)
    # units, shifts and the order of the series do not matter to the bootstrap either
    Z = (YC * np.array([1e-3, 3.0, 1e4]) + np.array([5e3, 0.0, -2.0]))[:, [2, 0, 1]]
    d = lr.joint_unit_root_test(Z, signs=SG, rank=1)
    assert d.pvalue == pytest.approx(c.pvalue, abs=1e-12) and d.null_root == pytest.approx(c.null_root, abs=1e-8)
    for kw in ({"rank": 3}, {"rank": -1}, {"rank": 1.5}, {"null_lags": -1}):
        with pytest.raises(ValueError):
            lr.joint_unit_root_test(YC, signs=SG, **kw)
    with pytest.raises(ValueError):
        lr.joint_unit_root_test(Y[:, 0], nsim=59, vector="none", rank=1)


def test_null_model_recovers_a_known_system():
    """A long cointegrated system: the fitted null model has the true adjustment and the true stationary root."""
    from lagrank.joint import _bootstrap_paths, _null_model
    rng = np.random.default_rng(4)
    L = 20000
    w, u = np.cumsum(rng.standard_normal(L)), np.zeros(L)
    e = rng.standard_normal(L)
    for t in range(1, L):
        u[t] = 0.8 * u[t - 1] + e[t]
    Y = np.column_stack([w, w + u])
    sd = np.sqrt(np.mean(np.diff(Y, axis=0) ** 2, axis=0))
    Ys = (Y - Y.mean(axis=0)) / sd
    alpha, beta, gammas, resid, root = _null_model(Ys, 1, 1)
    assert root == pytest.approx(0.8, abs=0.02) and np.abs(gammas[0]).max() < 0.03
    b = beta[:, 0] / sd                                            # the stationary combination in the units of Y
    assert b[0] / b[1] == pytest.approx(-1.0, abs=0.01)            # Y2 - Y1 is the stationary combination
    assert alpha[:, 0] * sd * b[1] == pytest.approx([0.0, -0.2], abs=0.02)   # only the second series adjusts, by 0.8 - 1
    # with all signs +1 the recursion returns the observed differences from the first fitted date on, the constant apart
    boot = _bootstrap_paths(alpha, beta, gammas, resid, np.ones((1, resid.shape[0])), 400)
    assert boot.shape == (1, 400, 2) and np.all(boot[0, :2] == 0) and np.all(np.isfinite(boot))
    a0, b0, g0, r0, root0 = _null_model(Ys[:500], 0, 0)
    assert a0.shape == (2, 0) and g0 == [] and root0 == 0.0 and np.array_equal(r0, np.diff(Ys[:500], axis=0))
    flip = _bootstrap_paths(a0, b0, g0, r0, np.ones((1, 499)), 500)
    assert flip[0] == pytest.approx(Ys[:500] - Ys[0], abs=1e-9)


def test_explosive_null_model_is_inconclusive():
    r = lr.joint_unit_root_test(system(3, L=205, root=1.04), null_lags=1, nsim=99, seed=1)
    assert r.pvalue is None and r.reject is None and r.null_root > 1 and "inconclusive" in r.note
    assert r.flagged == [] and np.all(np.isnan(r.series_pvalues["upper"])) and "none (inconclusive)" in str(r)
    assert np.isfinite(r.statistics["upper"]) and r.series_upper == 0


def test_single_series_pvalues():
    Y = system(11, L=205, n=4, root=1.03)
    r = lr.joint_unit_root_test(Y, nsim=499, seed=1, names=list("abcd"))
    tab = r.series_table()
    assert [row[0] for row in tab] == list("abcd") and len(tab[0]) == 4
    up, lo = r.series_pvalues["upper"], r.series_pvalues["lower"]
    assert np.all((up > 0) & (up <= 1) & (lo > 0) & (lo <= 1))
    assert np.argmin(up) == 0 and all(name == "a" and tail == "upper" for name, tail, _ in r.flagged)
    # an adjusted p-value is never below the unadjusted one, which is the one-series, one-tail test with the same signs
    sg = np.random.default_rng(1).choice(np.array([-1.0, 1.0]), size=(499, 204))
    for j in range(4):
        for tail, other in (("upper", "lower"), ("lower", "upper")):
            alone = lr.joint_unit_root_test(Y[:, j], signs=sg, vector="none", weights={other: 0})
            assert r.series_pvalues[tail][j] >= alone.pvalue - 1e-12
    # family-wise error under sign symmetry: random walks are seldom flagged, here next to an explosive series
    hits = 0
    for i in range(200):
        q = lr.joint_unit_root_test(system(3000 + i, L=120, n=3, root=1.03), nsim=59, seed=i, vector="none")
        hits += any(name != "1" for name, _, _ in q.flagged)
    assert hits / 200 < 0.05 + 3.3 * np.sqrt(0.05 * 0.95 / 200)


def test_tabulated_single_series_pvalues():
    Y = system(11, L=205, n=4, root=1.05)
    a = lr.joint_unit_root_test(Y, nsim=99, seed=1, names=list("abcd"))
    b = lr.joint_unit_root_test(Y, nsim=99, seed=1, names=list("abcd"), series_pvalue="table")
    assert a.series_method == "paths" and b.series_method == "table" and b.pvalue == a.pvalue
    assert "tabulated law, Bonferroni" in str(b) and "reference paths, min-p" in str(a)
    # Bonferroni over the 8 statistics of the tabulated one-series, one-tail p-values
    for j in range(4):
        sr = lr.signed_root(Y[:, j])
        up = min(max(1 - lr.hybrid._cdf(sr["root"], "tau_const", sr["nobs"]), 0.001), 0.999)
        lo = min(max(lr.hybrid._cdf(sr["root"], "tau_const", sr["nobs"]), 0.001), 0.999)
        assert b.series_pvalues["upper"][j] == pytest.approx(min(1, 8 * up)) and b.series_pvalues["lower"][j] == pytest.approx(min(1, 8 * lo))
    # the fast-growing series is flagged with the table and its smallest possible adjusted p-value, 8 x 0.001
    assert b.flagged[0][:2] == ("a", "upper") and b.flagged[0][2] == pytest.approx(0.008)
    # one tail only: four statistics; unequal weights: weighted Bonferroni
    c = lr.joint_unit_root_test(Y, nsim=99, seed=1, series_pvalue="table", weights={"lower": 0})
    assert np.all(np.isnan(c.series_pvalues["lower"])) and c.series_pvalues["upper"][0] == pytest.approx(0.004)
    d = lr.joint_unit_root_test(Y, nsim=99, seed=1, series_pvalue="table", weights={"upper": 3})
    assert d.series_pvalues["upper"][0] == pytest.approx(0.001 * 16 / 3) and d.series_pvalues["lower"][0] == 1.0
    # a null model with a root outside the unit circle: no decision and no attribution, with the table either
    e = lr.joint_unit_root_test(Y, nsim=99, seed=1, series_pvalue="table", null_lags=1, names=list("abcd"))
    assert e.pvalue is None and e.reject is None and e.flagged == []
    with pytest.raises(ValueError):
        lr.joint_unit_root_test(Y, nsim=99, series_pvalue="holm")
    with pytest.raises(ValueError):
        lr.joint_unit_root_test(Y[:45, :2], nsim=99, series_pvalue="table")
    with pytest.warns(lr.CalibrationWarning):
        lr.joint_unit_root_test(Y[:80, :2], nsim=99, seed=1, series_pvalue="table")


def test_true_null_with_nearly_integrated_differences_is_not_rejected_by_rule():
    """An unstable estimate is no evidence against the null."""
    none = 0
    for i in range(150):
        rng = np.random.default_rng(i)
        d = np.zeros(99)
        d[0] = rng.standard_normal() / np.sqrt(1 - 0.99 ** 2)
        for t in range(1, 99):
            d[t] = 0.99 * d[t - 1] + rng.standard_normal()
        r = lr.joint_unit_root_test(np.r_[0, np.cumsum(d)], null_lags=1, nsim=59, seed=i)
        none += r.pvalue is None
        assert (r.pvalue is None) == (r.reject is None)
    assert none > 3


def test_effective_grid_warning():
    x = system(5)[:, 0]
    with pytest.warns(lr.CalibrationWarning, match="unable to reach"):
        r = lr.joint_unit_root_test(x, nsim=19, seed=1, vector="none")
    assert r.pvalue >= 2 / 20
