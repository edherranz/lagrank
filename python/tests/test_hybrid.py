"""Tests for the ERS tests and the ERS-lagged-series combination."""
import csv
import math
import pathlib

import numpy as np
import pytest

from lagrank import (THESIS_CUTOFF, adf_tau, ers_critical_values, ers_lagged_test, ers_test, gls_detrend,
                     lagged_series_test, signed_root)
from lagrank.hybrid import _ers_stat

DATA = pathlib.Path(__file__).parent / "data"
S = np.loadtxt(DATA / "series.csv", delimiter=",", skiprows=1)
COL = {"rw": 0, "ar": 1, "ex": 2, "rw2": 3, "alt": 4, "rwar": 5}
TREND = np.arange(1.0, S.shape[0] + 1.0)


def series(name):
    if name == "trended":
        return S[:, COL["ar"]] + 0.2 * TREND
    if name == "rwdrift":
        return S[:, COL["rw"]] + 0.3 * TREND
    return S[:, COL[name]]


def close(a, b, rel=1e-8):
    return abs(a - b) <= rel * max(1.0, abs(b))


def test_hybrid_reference():
    """Fixed series, fixed answers; shared with the R package."""
    n = 0
    with open(DATA / "expected_hybrid.csv") as f:
        for r in csv.DictReader(f):
            x = series(r["series"])
            if r["what"] == "ers":
                lags = "bic" if r["c"] == "bic" else int(r["c"])
                e = ers_test(x, r["a"], r["b"], lags, int(r["d"]))
                assert close(e.statistic, float(r["v1"])) and e.lags == int(r["v2"]) and close(e.pvalue, float(r["v3"]), 1e-6)
            elif r["what"] == "root":
                s = signed_root(x, int(r["a"]), int(r["b"]), r["c"])
                assert close(s["statistic"], float(r["v1"])) and close(s["adf_t"], float(r["v2"]))
                assert close(s["root"], float(r["v3"])) and s["nobs"] == int(r["v4"])
            else:
                c = ers_lagged_test(x, det=r["b"], det_lagged=r["c"], ers=r["d"], rule=r["a"])
                assert math.isnan(c.pvalue) if r["v1"] == "NA" else close(c.pvalue, float(r["v1"]), 1e-6)
                assert close(c.pvalue_left, float(r["v2"]), 1e-6) and close(c.pvalue_right, float(r["v3"]), 1e-6)
                assert int(c.unit_root) == int(r["v4"])
            n += 1
    assert n == 105


def test_statistics_match_the_program_that_made_the_tables():
    """tools/ers_tables.c wrote these paths and its own values of the seven statistics."""
    rows = list(csv.DictReader(open(DATA / "ers_paths.csv")))
    for path in sorted({r["path"] for r in rows}):
        x = np.array([float(r["value"]) for r in rows if r["path"] == path and r["kind"] == "x"])
        ref = {r["kind"]: float(r["value"]) for r in rows if r["path"] == path and r["kind"] != "x"}
        for det in ("none", "const", "trend"):
            assert close(adf_tau(x, 0, det)[0], ref[f"tau_{det}"], 1e-10)
        for det in ("const", "trend"):
            assert close(_ers_stat(x, "dfgls", det, 0, 0)[0], ref[f"dfgls_{det}"], 1e-10)
            assert close(_ers_stat(x, "ptest", det, 0, 0)[0], ref[f"ptest_{det}"], 1e-10)


def test_dfgls_equals_urca():
    """urca::ur.ers(type = "DF-GLS") on the same series (replication/oracle/urca_oracle.R)."""
    n = 0
    for r in csv.DictReader(open(DATA / "urca_ers.csv")):
        if r["type"] == "DF-GLS":
            det = {"constant": "const", "trend": "trend"}[r["model"]]
            q = int(r["lagmax"])
            assert close(ers_test(series(r["series"]), "dfgls", det, lags=q).statistic, float(r["stat"]), 1e-9)
            n += 1
    assert n == 48


def test_dfgls_equals_arch():
    DFGLS = pytest.importorskip("arch.unitroot").DFGLS
    for name in ("rw", "ar", "rwar", "trended"):
        for det, tr in (("const", "c"), ("trend", "ct")):
            for q in (0, 3):
                assert close(ers_test(series(name), "dfgls", det, lags=q).statistic, DFGLS(series(name), lags=q, trend=tr).stat, 1e-9)


@pytest.mark.parametrize("type_", ["ptest", "dfgls"])
def test_invariance_to_the_deterministic_terms(type_):
    x = series("rwar")
    for lags in ("bic", 2):
        a = ers_test(x, type_, "trend", lags).statistic
        assert close(ers_test(5.0 - 0.7 * TREND + x, type_, "trend", lags).statistic, a, 1e-7)
        b = ers_test(x, type_, "const", lags).statistic
        assert close(ers_test(x + 123.0, type_, "const", lags).statistic, b, 1e-7)
    c = ers_lagged_test(x, det="trend")
    d = ers_lagged_test(5.0 - 0.7 * TREND + x, det="trend")
    assert close(c.pvalue, d.pvalue, 1e-6) and close(c.signed_root, d.signed_root, 1e-6)


def test_gls_detrend_parts():
    x = series("rw")
    g = gls_detrend(x, "const")
    assert close(g["a"], 1 - 7 / x.size) and close(g["ssr_1"], float(np.sum(np.diff(x) ** 2)))
    g = gls_detrend(x, "trend")
    d = np.diff(x)
    assert close(g["a"], 1 - 13.5 / x.size) and close(g["ssr_1"], float(np.sum((d - d.mean()) ** 2)))
    with pytest.raises(ValueError):
        gls_detrend(x, "none")


@pytest.mark.parametrize("k", [2, 3, 4])
def test_signed_root_is_a_function_of_the_adf_ratio_when_p_is_k_minus_1(k):
    for name in ("rw", "ar", "ex", "rwar"):
        s = signed_root(series(name), k, k - 1)
        t = s["adf_t"]
        assert s["adf_lags"] == 2 * k - 1
        assert close(s["root"], math.copysign(math.sqrt(s["nobs"] * math.log1p(t * t / s["df"])), t), 1e-8)


def test_signed_root_squares_to_the_statistic():
    for name in ("rw", "ar", "ex"):
        s = signed_root(series(name))
        assert close(s["root"] ** 2, lagged_series_test(series(name)).statistic, 1e-10)
    assert signed_root(series("ex"))["root"] > 0 > signed_root(series("ar"))["root"]
    for k, p in ((3, 1), (3, "max"), (5, 2), (1, 0)):       # same observations as the pair regression
        assert signed_root(series("rw"), k, p)["nobs"] == lagged_series_test(series("rw"), k, p).nobs
    assert ers_lagged_test(series("rw"), k=4, p="max").p == 3


def test_critical_values_against_published_ones():
    """Elliott, Rothenberg and Stock (1996), Table 1, and the Dickey-Fuller table without constant."""
    cv = ers_critical_values("dfgls", "trend", 100)
    assert abs(cv[0.05] + 3.03) < 0.03 and abs(cv[0.01] + 3.58) < 0.06 and abs(cv[0.10] + 2.74) < 0.03
    cv = ers_critical_values("dfgls", "const", 10 ** 6)
    assert abs(cv[0.05] + 1.95) < 0.03 and abs(cv[0.01] + 2.58) < 0.04
    cv = ers_critical_values("ptest", "const", 10 ** 6)
    assert abs(cv[0.05] - 3.26) < 0.08 and abs(cv[0.01] - 1.99) < 0.08
    cv = ers_critical_values("ptest", "trend", 10 ** 6)
    assert abs(cv[0.05] - 5.62) < 0.15 and abs(cv[0.10] - 6.89) < 0.15
    assert ers_critical_values("ptest", "trend", 30) == ers_critical_values("ptest", "trend", 50)
    a, b, c = (ers_critical_values("dfgls", "trend", n)[0.05] for n in (100, 141, 200))
    assert a < b < c


def test_decisions():
    for rule in ("calibrated", "thesis"):
        assert ers_lagged_test(series("rw"), rule=rule).unit_root
        r = ers_lagged_test(series("ar"), rule=rule)
        assert not r.unit_root and r.tail == "lower" and "lower tail" in r.decision
        r = ers_lagged_test(series("ex"), rule=rule)
        assert not r.unit_root and r.tail == "upper"
        assert "decision" in str(r)
    c = ers_lagged_test(series("ex"))
    assert c.pvalue == min(1.0, c.pvalue_left / 0.8, c.pvalue_right / 0.2) and c.cutoff == THESIS_CUTOFF
    t = ers_lagged_test(series("ex"), rule="thesis", cutoff=1e9)
    assert t.unit_root and math.isnan(t.pvalue)
    assert "P-test" in str(ers_test(series("ar")))


def test_simulated_pvalues():
    a = ers_lagged_test(series("rw")[:120], pvalue="simulate", nsim=150, seed=4)
    b = ers_lagged_test(series("rw")[:120], pvalue="simulate", nsim=150, seed=4)
    assert a.pvalue == b.pvalue and 0 < a.pvalue <= 1
    e = ers_test(series("ar")[:120], "dfgls", pvalue="simulate", nsim=150, seed=4)
    assert e.pvalue <= 0.05


def test_size_under_the_null():
    rng = np.random.default_rng(99)
    rej = np.mean([not ers_lagged_test(np.cumsum(rng.standard_normal(200))).unit_root for _ in range(600)])
    assert 0.02 < rej < 0.10


def test_bad_arguments():
    x = series("rw")
    for kw in ({"det": "none"}, {"rule": "other"}, {"level": 0}, {"right_share": 1}, {"ers": "pp"},
               {"lags": "aic"}, {"lags": -1}, {"pvalue": "exact"}, {"det_lagged": "quadratic"}):
        with pytest.raises(ValueError):
            ers_lagged_test(x, **kw)
    with pytest.raises(ValueError):
        ers_test(x[:15], lags=4)
