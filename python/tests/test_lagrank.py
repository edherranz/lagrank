"""Tests for lagrank. Each test states which result in the notes it reproduces."""
import csv
import pathlib

import numpy as np
import pytest

from lagrank import (adf_tau, critical_values, johansen_eigen, lagged_series_test, pvalue_from_table,
                     simulate_null, stacked_rank_test)

DATA = pathlib.Path(__file__).parent / "data"
S = np.loadtxt(DATA / "series.csv", delimiter=",", skiprows=1)
COL = {"rw": 0, "ar": 1, "ex": 2, "rw2": 3}


def test_reference_values():
    """Fixed series, fixed answers; the R package is tested against the same file."""
    with open(DATA / "expected.csv") as f:
        for row in csv.DictReader(f):
            r = lagged_series_test(S[:, COL[row["series"]]], k=int(row["k"]), p=int(row["p"]), det=row["det"])
            assert r.statistic == pytest.approx(float(row["statistic"]), rel=1e-8)
            assert r.eigenvalues[0] == pytest.approx(float(row["lambda1"]), rel=1e-8)
            assert r.tau == pytest.approx(float(row["tau"]), rel=1e-8)
    with open(DATA / "expected_stacked.csv") as f:
        for row in csv.DictReader(f):
            res = stacked_rank_test(S[:, [0, 3]], k=int(row["k"]), p=int(row["p"]))
            assert res.table[int(row["r"])]["statistic"] == pytest.approx(float(row["statistic"]), rel=1e-8)


@pytest.mark.parametrize("k", [1, 2, 3, 5])
@pytest.mark.parametrize("det", ["none", "const", "trend"])
def test_exact_adf_identity(k, det):
    """Exact identity (proof note, Corollary 1): with p = k - 1 the statistic equals
    T log(1 + t^2 / nu), t the augmented Dickey-Fuller t-ratio with 2k - 1 lagged differences.
    Holds for any data, so it is checked on unit-root, stationary and explosive series."""
    for j in range(4):
        r = lagged_series_test(S[:, j], k=k, p="max", det=det)
        assert r.eigenvalues[0] == pytest.approx(1.0, abs=1e-9)
        t, _, nu, n = adf_tau(S[:, j], 2 * k - 1, det, nobs=r.nobs)
        assert n == r.nobs
        assert r.statistic == pytest.approx(r.nobs * np.log1p(t * t / nu), rel=1e-7)
        assert r.adf_identity["statistic_from_adf"] == pytest.approx(r.statistic, rel=1e-7)


@pytest.mark.parametrize("k", [2, 3])
def test_exact_vector_identity(k):
    """Exact identity (proof note, Theorem 1): with p = k - 1 the stacked system has n eigenvalues
    equal to 1 and the others equal Johansen's eigenvalues for Y with 2k - 1 lagged differences."""
    Y = S[:, [0, 1, 3]]
    n = Y.shape[1]
    res = stacked_rank_test(Y, k=k, p="max")
    direct, _, nobs = johansen_eigen(Y, 2 * k - 1, "const", nobs=res.nobs)
    assert nobs == res.nobs
    np.testing.assert_allclose(res.eigenvalues[:n], 1.0, atol=1e-9)
    np.testing.assert_allclose(res.eigenvalues[n:], direct, rtol=1e-7, atol=1e-10)


def test_against_statsmodels():
    """The statistic is Johansen's r <= 1 statistic for the pair, as computed by statsmodels."""
    sm = pytest.importorskip("statsmodels.tsa.vector_ar.vecm")
    for j in range(4):
        for k, p in ((3, 1), (3, 2), (4, 1), (4, 3)):
            x = S[:, j]
            r = lagged_series_test(x, k=k, p=p)
            jo = sm.coint_johansen(np.column_stack([x[k:], x[:-k]]), det_order=0, k_ar_diff=p)
            assert r.statistic == pytest.approx(jo.lr2[1], rel=1e-7)


def test_first_eigenvalue_limit():
    """Under a random walk the first eigenvalue tends to 1 / (k - p) (Lean: mu_lim_p0, mu_lim_p1)."""
    x = np.cumsum(np.random.default_rng(1).standard_normal(40_000))
    for k, p in ((3, 0), (3, 1), (5, 1), (4, 2)):
        r = lagged_series_test(x, k=k, p=p)
        assert r.eigenvalues[0] == pytest.approx(1 / (k - p), abs=0.02)
        assert r.first_eig_target == pytest.approx(1 / (k - p))


def test_statistic_tracks_squared_dickey_fuller():
    """LR - tau^2 -> 0 in probability under the null (Lean: lr_sub_dfTau_sq_tendsto and the p = 1 analogue)."""
    rng = np.random.default_rng(2)
    gaps = {}
    for T in (250, 4000):
        g = []
        for _ in range(200):
            r = lagged_series_test(np.cumsum(rng.standard_normal(T)), k=3, p=1)
            g.append(abs(r.statistic - r.tau ** 2))
        gaps[T] = np.median(g)
    assert gaps[4000] < 0.5 * gaps[250]
    assert gaps[4000] < 0.2


def test_size_and_two_sided_power():
    """Size near 5% under the null; rejects stationary and explosive series; reports the side."""
    rng = np.random.default_rng(3)
    rej = np.mean([lagged_series_test(np.cumsum(rng.standard_normal(500))).reject() for _ in range(600)])
    assert 0.025 < rej < 0.085
    r_ar, r_ex = lagged_series_test(S[:, 1]), lagged_series_test(S[:, 2])
    assert r_ar.reject() and r_ar.direction.startswith("lower tail")
    assert r_ex.reject() and r_ex.direction.startswith("upper tail")
    assert r_ex.tau > 0 > r_ar.tau


def test_tables_and_pvalues():
    cv = critical_values(1, "const")
    assert cv[0.05] == pytest.approx(8.18, abs=0.15)          # 2.86 squared
    assert pvalue_from_table(cv[0.05], 1, "const") == pytest.approx(0.05, abs=1e-6)
    assert pvalue_from_table(0.0) == 0.999 and pvalue_from_table(1e6) == 0.001
    assert critical_values(2)[0.05] > critical_values(1)[0.05]
    r = lagged_series_test(S[:, 0], pvalue="simulate", nsim=300, seed=5)
    assert 0 < r.pvalue <= 1
    sims = simulate_null(300, 3, 1, nsim=50, seed=1)
    assert sims["statistic"].shape == (50,) and np.all(sims["first_eigenvalue"] <= 1)


def test_stacked_rank_estimate():
    """Two series sharing one trend: one common trend, so one cointegrating relation."""
    rng = np.random.default_rng(7)
    w = np.cumsum(rng.standard_normal(1500))
    Y = np.column_stack([w + rng.standard_normal(1500), 0.5 * w + rng.standard_normal(1500)])
    res = stacked_rank_test(Y, k=3, p=1)
    assert res.rank_estimate == 1
    assert "trace statistic" in str(res)


def test_input_validation():
    x = S[:, 0]
    with pytest.raises(ValueError):
        lagged_series_test(x, k=3, p=3)
    with pytest.raises(ValueError):
        lagged_series_test(x, k=0)
    with pytest.raises(ValueError):
        lagged_series_test(x[:12])
    with pytest.raises(ValueError):
        lagged_series_test(np.r_[x[:50], np.nan, x[50:]])
    with pytest.raises(ValueError):
        lagged_series_test(x, det="quadratic")
    assert "Lagged-series rank test" in str(lagged_series_test(x))
