"""Replication of tables in Herranz (2016), Chapter 2, at reduced size (seeded).
The full-size replication is replication/thesis_tables.py. Thesis design: AR(1) series of length
1000, lag 3, one lagged difference, constant."""
import numpy as np
import pytest

from lagrank import lagged_series_test


def _ar1(rng, phi, L=1000):
    e = rng.standard_normal(L)
    x = np.empty(L)
    x[0] = e[0]
    for t in range(1, L):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _run(phi, m, seed):
    rng = np.random.default_rng(seed)
    rows = [lagged_series_test(_ar1(rng, phi)) for _ in range(m)]
    return (np.array([r.eigenvalues for r in rows]), np.array([r.statistic for r in rows]))


@pytest.mark.parametrize("phi,lam1,lam2", [(0.0, 0.343, 0.326), (0.25, 0.343, 0.233), (0.5, 0.377, 0.153),
                                           (0.75, 0.436, 0.090), (1.0, 0.501, 0.003), (1.01, 0.696, 0.183)])
def test_thesis_table_2_1(phi, lam1, lam2):
    """Table 2.1: mean eigenvalues of an AR(1) series paired with itself lagged by 3."""
    eig, _ = _run(phi, 60, 2016)
    assert eig[:, 0].mean() == pytest.approx(lam1, abs=0.012)
    assert eig[:, 1].mean() == pytest.approx(lam2, abs=0.012)


@pytest.mark.parametrize("phi,q95,m,tol", [(1.004, 181.39, 300, 0.10), (1.0, 8.24, 1000, 0.12), (0.95, 34.41, 300, 0.10),
                                             (0.5, 193.20, 300, 0.10), (0.0, 432.01, 300, 0.10)])
def test_thesis_table_2_5(phi, q95, m, tol):
    """Table 2.5: 0.95 quantile of the r <= 1 statistic (more replications under the null,
    where the quantile is noisier relative to its size)."""
    _, stat = _run(phi, m, 2017)
    assert np.quantile(stat, 0.95) == pytest.approx(q95, rel=tol)


@pytest.mark.parametrize("phi,fail", [(1.01, 0.000), (1.0, 0.948), (0.99, 0.670), (0.98, 0.195)])
def test_thesis_table_2_9(phi, fail):
    """Table 2.9: proportion of failures to reject at 5% with the thesis critical value 8.18."""
    _, stat = _run(phi, 300, 2018)
    assert np.mean(stat <= 8.18) == pytest.approx(fail, abs=0.07)
