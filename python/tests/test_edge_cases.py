"""Invariance to shifts and units, underdetermined regressions, rank selection, short series, invalid arguments,
conflicting p-values, labels and censoring. The same cases are in r/lagrank/tests/test-edge-cases.R."""
import math
import pathlib
import warnings

import numpy as np
import pytest

import lagrank as lr
from lagrank import CalibrationWarning

DATA = pathlib.Path(__file__).parent / "data"
S = np.loadtxt(DATA / "series.csv", delimiter=",", skiprows=1)
RW, AR, EX = S[:, 0], S[:, 1], S[:, 2]


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CalibrationWarning)
        return f(*a, **k)


@pytest.mark.parametrize("det", ["const", "trend"])
def test_02_adding_a_constant_or_changing_units_changes_nothing(det):
    x = np.random.default_rng(0).normal(size=100).cumsum()
    base = lr.ers_lagged_test(x, det=det)
    for y in (x + 1e8, x - 3e6, x * 1e-9 + 5.0, x * 1e7):
        r = lr.ers_lagged_test(y, det=det)
        assert r.decision == base.decision and r.tail == base.tail
        assert r.pvalue == pytest.approx(base.pvalue, rel=1e-6)
        assert r.signed_root == pytest.approx(base.signed_root, rel=1e-6)
        assert r.ers.statistic == pytest.approx(base.ers.statistic, rel=1e-6)
        assert lr.lagged_series_test(y, det=det).statistic == pytest.approx(lr.lagged_series_test(x, det=det).statistic, rel=1e-6)
        assert lr.adf_tau(y, 4, det)[0] == pytest.approx(lr.adf_tau(x, 4, det)[0], rel=1e-6)
        assert lr.ers_test(y, "dfgls", det).statistic == pytest.approx(lr.ers_test(x, "dfgls", det).statistic, rel=1e-6)


def test_02_units_do_not_matter_without_deterministic_terms_or_in_systems():
    x = np.random.default_rng(1).normal(size=150).cumsum()
    a, b = lr.lagged_series_test(x, det="none"), lr.lagged_series_test(x * 1e-8, det="none")
    assert b.statistic == pytest.approx(a.statistic, rel=1e-9)
    Y = np.cumsum(np.random.default_rng(2).standard_normal((300, 3)), axis=0)
    r0, r1 = quiet(lr.stacked_rank_test, Y), quiet(lr.stacked_rank_test, Y * np.array([1e-3, 1.0, 1e4]) + np.array([1e3, -4.0, 0.0]))
    assert [t["statistic"] for t in r1.table] == pytest.approx([t["statistic"] for t in r0.table], rel=1e-6)


def test_01_the_regression_that_signs_the_statistic_must_be_estimable():
    x = np.cumsum(np.random.default_rng(1).standard_normal(80))
    with pytest.raises(ValueError, match="cannot be estimated"):
        lr.signed_root(x, 42, 1)
    with pytest.raises(ValueError, match="cannot be estimated"):
        quiet(lr.ers_lagged_test, x, k=42, p=1)
    r = quiet(lr.lagged_series_test, x, 42, 1)               # the pair regression itself is estimable
    assert r.sign_t is None and r.direction.startswith("not available")
    with pytest.raises(ValueError, match="observations for"):
        lr.adf_tau(x[:20], 15)


def test_03_rank_selection_stops_where_there_is_no_pvalue():
    for n in (7, 8, 9):
        Y = np.cumsum(np.random.default_rng(100 + n).standard_normal((400, n)), axis=0)
        r = quiet(lr.stacked_rank_test, Y)
        assert r.rank_estimate is None and "tables stop at 6" in r.note and r.table[0]["pvalue"] is None
    Y = np.cumsum(np.random.default_rng(107).standard_normal((300, 7)), axis=0)
    r = lr.stacked_rank_test(Y, pvalue="simulate", nsim=199, seed=1)
    assert r.rank_estimate == 0 and all(0 < t["pvalue"] <= 1 for t in r.table)
    with pytest.raises(ValueError, match="cannot resolve"):
        lr.stacked_rank_test(Y, pvalue="simulate", nsim=10)


def test_18_asymptotic_system_pvalues_warn_when_the_sample_is_short_for_the_dimension():
    Y = np.cumsum(np.random.default_rng(18).standard_normal((205, 4)), axis=0)
    with pytest.warns(CalibrationWarning, match="over-reject"):
        lr.stacked_rank_test(Y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lr.stacked_rank_test(Y, pvalue="simulate", nsim=39, seed=0)
        lr.stacked_rank_test(np.cumsum(np.random.default_rng(3).standard_normal((900, 2)), axis=0))


def test_04_tabulated_pvalues_are_refused_or_flagged_for_short_series():
    x = np.cumsum(np.random.default_rng(4).standard_normal(300))
    with pytest.raises(ValueError, match="start at length 50"):
        lr.ers_lagged_test(x[:40])
    with pytest.raises(ValueError, match="start at length 50"):
        lr.ers_test(x[:40])
    with pytest.warns(CalibrationWarning):
        lr.ers_lagged_test(x[:70])
    with pytest.warns(CalibrationWarning):
        lr.lagged_series_test(x[:60])
    with pytest.warns(CalibrationWarning):                 # with a trend the warning extends to length 200
        lr.ers_lagged_test(x[:150], det="trend")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lr.ers_lagged_test(x[:200])
        lr.ers_lagged_test(x[:200], det="trend")
        lr.ers_lagged_test(x[:150])
        lr.lagged_series_test(x[:200])
        r = lr.ers_lagged_test(x[:30], pvalue="simulate", nsim=99, seed=1)     # simulation has no length floor
    assert 0 < r.pvalue <= 1 and r.pvalue_method.startswith("simulated")


def test_11_invalid_inputs_stop_with_an_error():
    x = np.cumsum(np.random.default_rng(41).standard_normal(150))
    bad = [lambda: lr.ers_test(x, pvalue="simulate", nsim=-2), lambda: lr.lagged_series_test(x, pvalue="simulate", nsim=0),
           lambda: lr.adf_tau(x, 0, "const", nobs=1000), lambda: lr.johansen_eigen(x, 1, "const", nobs=1000),
           lambda: lr.lagged_series_test(np.column_stack([x, x[::-1]])), lambda: lr.stacked_rank_test(np.column_stack([x, x[::-1]]), p=0.5),
           lambda: lr.lagged_series_test(x, k=2.5), lambda: lr.lagged_series_test(x, k=True), lambda: lr.lagged_series_test(x, p="most"),
           lambda: lr.lagged_series_test(np.ones(100)), lambda: lr.ers_test(np.zeros(100)), lambda: lr.lagged_series_test(np.r_[x[:-1], np.nan]),
           lambda: lr.rolling_lagged_test(x, window=60, step=-5), lambda: lr.rolling_lagged_test(np.r_[x, np.inf], window=60),
           lambda: lr.rolling_lagged_test(x, window=60, nsim=-1), lambda: lr.first_eigenvalue_test(x, nsim=0),
           lambda: lr.ers_lagged_test(x, level=1.0), lambda: lr.ers_lagged_test(x, right_share=0), lambda: lr.ers_lagged_test(x, det=None),
           lambda: lr.partner_test(x, [0.5, 0.5], p=1.5), lambda: lr.ma_weights(0), lambda: lr.simulate_null(100, nsim=0),
           lambda: lr.ers_critical_values("ptest", "const", 0)]
    for i, f in enumerate(bad):
        with pytest.raises((ValueError, np.linalg.LinAlgError)):
            f()
            pytest.fail(f"case {i} did not raise")
    assert lr.lagged_series_test(x[:, None]).statistic == lr.lagged_series_test(x).statistic      # a single column is a series


def test_12_simulated_results_carry_one_set_of_pvalues():
    x = np.cumsum(np.random.default_rng(41).standard_normal(150))
    c = lr.ers_lagged_test(x, pvalue="simulate", nsim=99, seed=41)
    assert c.ers.pvalue == c.pvalue_left and c.ers.pvalue_method == c.pvalue_method and not c.ers.tabulated
    assert c.pvalue == min(1.0, c.pvalue_left / 0.8, c.pvalue_right / 0.2)
    with pytest.raises(ValueError, match="cannot resolve"):
        lr.ers_lagged_test(x, pvalue="simulate", nsim=50)          # a 1% tail needs at least 99 draws
    t = lr.ers_lagged_test(x, rule="thesis", pvalue="simulate", nsim=19, seed=1)
    assert math.isnan(t.pvalue) and t.ers.pvalue == t.pvalue_left


def test_14_results_name_a_tail_not_a_mechanism():
    w = np.cumsum(np.random.default_rng(35).standard_normal(200))
    r = lr.ers_lagged_test(w, det="trend")
    assert r.tail == "upper" and r.adf_t < 0 and "upper tail" in r.decision      # an upper-tail rejection with a negative slope
    texts = [r.decision, str(r), lr.lagged_series_test(EX).direction, lr.lagged_series_test(AR).direction, str(lr.lagged_series_test(EX)),
             lr.ers_lagged_test(EX, rule="thesis").decision, lr.ers_lagged_test(AR).decision, str(lr.rolling_lagged_test(EX, window=80, step=20))]
    for t in texts:
        assert "explosive" not in t and "stationary" not in t
    m, s = lr.lagged_series_test(EX), lr.signed_root(EX)
    assert m.sign_t == pytest.approx(s["adf_t"], rel=1e-12) and m.sign_lags == s["adf_lags"] == 4   # one sign convention


def test_19_censoring_boundaries_and_perfect_fits():
    assert lr.pvalue_from_table(1e6) == 0.001 and lr.format_pvalue(0.001) == "<= 0.001" and lr.format_pvalue(0.999) == ">= 0.999"
    assert lr.format_pvalue(0.001, tabulated=False) == "0.001"
    r = lr.lagged_series_test(EX)
    assert r.pvalue == 0.001 and r.reject(0.001) and "p-value <= 0.001" in str(r)
    with pytest.raises(ValueError, match="cannot resolve"):
        r.reject(0.0005)
    with pytest.raises(ValueError, match="cannot resolve"):
        lr.ers_lagged_test(RW, level=0.004)                         # its upper tail would need 0.0008
    q = lr.critical_values(1, "const")[0.05]
    assert lr.core._rejects(0.05, 0.05, True) and not lr.core._rejects(0.0500001, 0.05, True) and lr.pvalue_from_table(q) == pytest.approx(0.05)
    cyc = np.tile([0.0, 1.0, 0.0], 40)                              # an exactly fitted regression
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        lr.adf_tau(cyc, 1)


def test_20_size_inside_a_stated_binomial_band():
    """1,500 Gaussian random walks of length 200, fixed seed. Band: 0.05 +/- 3.3 standard errors for the main
    test; for the split rule with tabulated p-values the documented size is 0.05 to 0.06, so the band is 0.035 to 0.08."""
    rng = np.random.default_rng(2026)
    a = b = 0
    for _ in range(1500):
        x = np.cumsum(rng.standard_normal(200))
        a += lr.lagged_series_test(x).reject()
        b += not lr.ers_lagged_test(x).unit_root
    assert abs(a / 1500 - 0.05) < 3.3 * math.sqrt(0.05 * 0.95 / 1500)
    assert 0.035 < b / 1500 < 0.08


def test_17_first_eigenvalue_limit_needs_independence_not_only_zero_correlation():
    """Moving-average differences with coefficient +0.5 or -0.5: the first eigenvalue goes to 0.750 or 0.297, not 0.5."""
    for theta, target in ((0.5, 0.7504), (-0.5, 0.2965)):
        rng = np.random.default_rng(17)
        lam = []
        for _ in range(60):
            z = rng.standard_normal(2001)
            lam.append(lr.lagged_series_test(np.cumsum(z[1:] + theta * z[:-1])).eigenvalues[0])
        assert np.mean(lam) == pytest.approx(target, abs=0.01)


# ---- accuracy on fast-growing paths (reference values from 60-digit arithmetic) ----
def _lcg_path(rho, L, seed=12345):
    """x_t = rho x_{t-1} + e_t with e_t = +-1 from a linear congruential generator; exact in doubles."""
    s, prev, x = float(seed), 0.0, []
    for _ in range(L):
        s = (s * 69069.0 + 1.0) % 4294967296.0
        prev = rho * prev + (1.0 if s >= 2147483648.0 else -1.0)
        x.append(prev)
    return np.array(x)


@pytest.mark.parametrize("rho,L,stat,t,tol", [(0.97, 600, 6.502184546731138, -2.543983422897702, 1e-10),
                                              (1.03, 600, 120.36868280643013, 12.393264716585287, 1e-7),
                                              (1.03, 800, 168.64046000179817, 14.717440781637963, 1e-5)])
def test_02_statistics_on_explosive_paths_match_60_digit_arithmetic(rho, L, stat, t, tol):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = lr.lagged_series_test(_lcg_path(rho, L))
    assert abs(r.statistic - stat) <= tol * stat and abs(r.sign_t - t) <= tol * abs(t)


def test_02_a_path_that_has_grown_beyond_working_precision_is_refused():
    with pytest.raises(ValueError, match="collinear"):          # the last value is about 1.6e15
        lr.lagged_series_test(_lcg_path(1.05, 700))


def test_near_perfect_correlation_is_not_an_exact_fit():
    """A noisy sinusoid with full-rank regressors has a finite statistic."""
    import numpy as np
    import lagrank as lr
    rng = np.random.default_rng(1)
    for noise in (1e-4, 1e-6, 1e-8):
        x = np.sin(np.arange(200.0)) + noise * rng.standard_normal(200)
        for k in (2, 3):
            r = lr.lagged_series_test(x, k=k, p="max")
            assert np.isfinite(r.statistic)
            assert abs(r.statistic - r.adf_identity["statistic_from_adf"]) <= 1e-6 * r.statistic
