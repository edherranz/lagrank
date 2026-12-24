"""Check the ERS statistics of lagrank against two existing implementations.

1. urca (R): oracle/urca_ers.csv holds the statistics that urca::ur.ers() returns on the package's
   reference series (made by oracle/urca_oracle.R, which sources urca's own code).
   * DF-GLS: the same definition, so the numbers must agree.
   * P-test: urca makes three choices that lagrank does not copy, described in `urca_ptest` below.
     That function rebuilds urca's variant from lagrank's building blocks; it must agree with urca.
     The package's own P-test is then compared with urca's to show the size of the differences.
2. arch (Python), if installed: DF-GLS with a fixed number of lags.

Usage: python3 ers_oracle_check.py
"""
import csv
import pathlib
import sys

import numpy as np

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python/src"))
from lagrank.hybrid import _ers_stat, gls_detrend                                     # noqa: E402


def load_series():
    rows = list(csv.DictReader(open(root / "python/tests/data/series.csv")))
    S = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    t = np.arange(1.0, len(rows) + 1.0)
    S["trended"], S["rwdrift"] = S["ar"] + 0.2 * t, S["rw"] + 0.3 * t
    return S


def urca_ptest(x, det, lagmax):
    """urca's P-test. Differences from lagrank: (i) the long-run variance regression has a constant
    only, also in the trend case; (ii) the lag is chosen by BIC among 1..lagmax, each fitted on its
    own sample; (iii) in the trend case S(1) is the sum of squares of (0, dx_2, ..., dx_L) about
    its mean, the leading zero included."""
    g = gls_detrend(x, det)
    dx, L = np.diff(x), x.size

    def fit(q):
        y = dx[q:]
        X = np.column_stack([np.ones(y.size), x[q:-1]] + [dx[q - i:dx.size - i] for i in range(1, q + 1)])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ b
        n, rss = y.size, float(e @ e)
        bic = n * (np.log(2 * np.pi) + np.log(rss / n) + 1) + np.log(n) * (X.shape[1] + 1)
        return bic, rss / (n - X.shape[1]), float(np.sum(b[2:]))
    if lagmax >= 1:
        fits = [fit(q) for q in range(1, lagmax + 1)]
        q = int(np.argmin([f[0] for f in fits])) + 1
        _, s2, sumlc = fits[q - 1]
    else:
        q = 0
        _, s2, sumlc = fit(0)
        sumlc = 0.0
    v = np.concatenate([[0.0], dx])
    s1 = float(np.sum((v - v.mean()) ** 2)) if det == "trend" else float(np.sum(v ** 2))
    return (g["ssr_a"] - g["a"] * s1) / (s2 / (1 - sumlc) ** 2), q


def main():
    S = load_series()
    det_of = {"constant": "const", "trend": "trend"}
    worst_df = worst_var = 0.0
    rows = list(csv.DictReader(open(pathlib.Path(__file__).parent / "oracle/urca_ers.csv")))
    diffs = []
    for r in rows:
        x, det, lm, ref = S[r["series"]], det_of[r["model"]], int(r["lagmax"]), float(r["stat"])
        if r["type"] == "DF-GLS":
            worst_df = max(worst_df, abs(_ers_stat(x, "dfgls", det, lm, lm)[0] - ref) / max(1, abs(ref)))
        else:
            v, q = urca_ptest(x, det, lm)
            assert q == int(r["lag"]), (r, q)
            worst_var = max(worst_var, abs(v - ref) / max(1, abs(ref)))
            own, q_own, _, _ = _ers_stat(x, "ptest", det, None, lm)
            diffs.append((r["series"], det, lm, int(r["lag"]), q_own, ref, own))
    n_df = sum(r["type"] == "DF-GLS" for r in rows)
    print(f"DF-GLS, lagrank vs urca: {n_df} cases, max relative difference {worst_df:.2e}")
    print(f"P-test, urca's variant rebuilt from lagrank's parts vs urca: {len(rows) - n_df} cases, "
          f"max relative difference {worst_var:.2e}")
    print("\nP-test, lagrank's own definition against urca's (lag chosen by each in 0..lagmax / 1..lagmax):")
    print("series    det    lagmax  lag(urca) lag(lagrank)      urca   lagrank")
    for d in diffs:
        print(f"{d[0]:9s} {d[1]:6s} {d[2]:4d} {d[3]:9d} {d[4]:11d} {d[5]:12.4f} {d[6]:9.4f}")
    try:
        from arch.unitroot import DFGLS
    except ImportError:
        print("\narch not installed: comparison skipped")
        return
    worst = 0.0
    for nm, x in S.items():
        for det, tr in (("const", "c"), ("trend", "ct")):
            for q in (0, 1, 4):
                ref = DFGLS(x, lags=q, trend=tr).stat
                worst = max(worst, abs(_ers_stat(x, "dfgls", det, q, q)[0] - ref) / max(1, abs(ref)))
    print(f"\nDF-GLS, lagrank vs arch: {len(S) * 6} cases, max relative difference {worst:.2e}")


if __name__ == "__main__":
    main()
