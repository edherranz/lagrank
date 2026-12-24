"""Tests for the extensions: partners, first-eigenvalue test, rolling windows, root at -1."""
import csv
import pathlib

import numpy as np
import pytest

from lagrank import (alternating_root_test, first_eigenvalue_test, lag_weights, lagged_series_test,
                     ma_weights, partner_test, rolling_lagged_test)

DATA = pathlib.Path(__file__).parent / "data"
S = np.loadtxt(DATA / "series.csv", delimiter=",", skiprows=1)
COL = {"rw": 0, "ar": 1, "ex": 2, "rw2": 3, "alt": 4, "rwar": 5}


def test_extras_reference():
    """Fixed series, fixed answers; shared with the R package."""
    rr = rolling_lagged_test(S[:, COL["ex"]], window=80, step=20)
    roll = {"roll_sup_upper": rr.sup_upper, "roll_sup_lower": rr.sup_lower, "roll_nwin": rr.end.size}
    with open(DATA / "expected_extras.csv") as f:
        for row in csv.DictReader(f):
            x, what = S[:, COL[row["series"]]], row["what"]
            if what == "ma":
                v = partner_test(x, ma_weights(int(row["arg"])), p=int(row["p"])).statistic
            elif what == "custom":
                v = partner_test(x, [0.5, 0.2, 0.3], p=1).statistic
            elif what == "alternating":
                v = alternating_root_test(x).statistic
            else:
                v = roll[what]
            assert v == pytest.approx(float(row["value"]), rel=1e-8)


def test_single_lag_partner_is_the_lagged_series_test():
    for k, p in ((3, 1), (5, 2), (1, 0)):
        for j in range(4):
            a, b = partner_test(S[:, j], lag_weights(k), p=p), lagged_series_test(S[:, j], k=k, p=p)
            assert a.statistic == pytest.approx(b.statistic, rel=1e-12)
            assert a.first_eig_target == pytest.approx(1 / (k - p))


def test_moving_average_partner_null_law():
    """Simulation finding (guide, section on partners): with a moving-average partner the statistic
    still follows the squared Dickey-Fuller law and stays close to tau^2 path by path."""
    rng = np.random.default_rng(21)
    stats, gaps = [], []
    for _ in range(500):
        r = partner_test(np.cumsum(rng.standard_normal(400)), ma_weights(3), p=1)
        stats.append(r.statistic)
        gaps.append(abs(r.statistic - r.tau ** 2))
    assert 0.025 < np.mean(np.array(stats) > 8.16) < 0.085
    assert 7.0 < np.quantile(stats, 0.95) < 9.6
    assert np.median(gaps) < 0.45
    assert np.isnan(r.first_eig_target) and "weights" in str(r)


def test_partner_validation():
    with pytest.raises(ValueError):
        partner_test(S[:, 0], [0.5, 0.4])
    with pytest.raises(ValueError):
        partner_test(S[:, 0], ma_weights(3), p=3)


def test_first_eigenvalue_test():
    """Increments with AR(0.5) dependence are detected; a plain random walk is not."""
    r = first_eigenvalue_test(S[:, COL["rwar"]], nsim=300, seed=1)
    assert r.pvalue < 0.05 and r.eigenvalue > r.target
    assert first_eigenvalue_test(S[:, COL["rw"]], nsim=300, seed=1).pvalue > 0.05
    with pytest.raises(ValueError):
        first_eigenvalue_test(S[:, 0], k=2, p=1)
    assert "First-eigenvalue test" in str(r)


def test_rolling():
    rr = rolling_lagged_test(S[:, COL["ex"]], window=80, step=20, nsim=30, seed=2)
    assert rr.end.size == 9 and rr.end[-1] == S.shape[0]
    assert rr.upper_tail[-1] and rr.sup_upper > 8.16
    assert 0 < rr.p_sup_upper <= 1 and 0 < rr.p_sup_lower <= 1
    assert "Rolling lagged-series test" in str(rr)
    with pytest.raises(ValueError):
        rolling_lagged_test(S[:50, 0], window=80)


def test_alternating_root():
    """A root at -1 is rejected by the plain test and kept by the test on (-1)^t x_t."""
    x = S[:, COL["alt"]]
    assert lagged_series_test(x).pvalue < 0.01
    assert alternating_root_test(x).pvalue > 0.05
