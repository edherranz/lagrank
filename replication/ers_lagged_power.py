"""Size and power of the ERS-lagged-series test, and a reconstruction of thesis Table 2.12.

Part A. Series of length 200, x_t = rho x_{t-1} + u_t, x_0 = 0, rho = 1 + c/200, 5% level.
        Rejection rates of: the lagged-series test (two-sided), the ERS P-test (lower tail only,
        at 5%), the thesis rule (Algorithm 1), the calibrated rule with its two tails, and a
        benchmark that spends the same tail levels with standard tests: the ERS P-test at 4% in
        the lower tail and the right-tailed augmented Dickey-Fuller test (4 lagged differences,
        the regression that signs the lagged-series statistic) at 1% in the upper tail. The last
        column is the share of paths on which the calibrated rule and the benchmark decide alike.
        Extra null rows: serially correlated differences, and a random walk with drift tested
        with a trend.
Part B. Thesis Table 2.12 with other random numbers: length 1000, 5000 replications, 10% level, proportions
        of failures to reject, all ten rows, with the difference from the thesis in units of the
        standard error of a difference between two independent runs of 5000. The main table
        uses the routines and critical values the thesis text names: lagged-series statistic with
        lag 3 against 6.50; urca's P-test with a trend and up to 4 lags against 6.89; DF-GLS against
        -2.57; Algorithm 1 with the cutoff 20.09299. The Dickey-Fuller column uses a trend and nine
        lagged differences; thesis_exact.R, which uses the seed of the thesis, confirms these settings digit by digit. A
        second block shows one lagged difference and the package's own P-test for comparison.

Part A uses the package's own functions with tabulated p-values (no size adjustment).
Usage: python3 ers_lagged_power.py [A|B]     (output is also written to replication/output/)
"""
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python/src"))
sys.path.insert(0, str(root / "replication"))
from ers_oracle_check import urca_ptest                                               # noqa: E402
from lagrank import adf_tau, ers_lagged_test, ers_test, lagged_series_test                # noqa: E402
from lagrank.hybrid import _cdf                                                        # noqa: E402

SEED = 20261220


def ar1(rng, L, rho, phi=0.0, drift=0.0):
    e = rng.standard_normal(L)
    u = np.empty(L)
    prev = 0.0
    for t in range(L):
        prev = phi * prev + e[t]
        u[t] = prev
    x = np.empty(L)
    prev = 0.0
    for t in range(L):
        prev = rho * prev + u[t]
        x[t] = prev
    return x + drift * np.arange(1, L + 1)


def case_a(args):
    i, label, c, phi, drift, det, reps, L = args
    rng = np.random.default_rng([SEED, 1, i])
    out = np.zeros(9)
    for _ in range(reps):
        x = ar1(rng, L, 1 + c / L, phi, drift)
        cal = ers_lagged_test(x, det=det)
        th = ers_lagged_test(x, det=det, rule="thesis")
        p_adf = 1 - _cdf(adf_tau(x, 4, det)[0], f"tau_{det}", L)
        bench = cal.pvalue_left <= 0.04 or p_adf <= 0.01
        out += [lagged_series_test(x, det=det).pvalue <= 0.05, cal.pvalue_left <= 0.05, not th.unit_root,
                cal.tail == "lower", cal.tail == "upper", not cal.unit_root, p_adf <= 0.01, bench,
                bench == (not cal.unit_root)]
    return label, out / reps


def part_a(reps=4000, L=200):
    cases = [(f"c = {c:+d}  (rho = {1 + c / L:.3f})", c, 0.0, 0.0, "const") for c in (-20, -10, -5, 0, 1, 2, 4, 6)]
    cases += [("c = 0, differences AR(1) +0.5", 0, 0.5, 0.0, "const"),
              ("c = 0, differences AR(1) -0.5", 0, -0.5, 0.0, "const"),
              ("trend: c = -20, drift 0.3", -20, 0.0, 0.3, "trend"),
              ("trend: c = 0, drift 0.3", 0, 0.0, 0.3, "trend"),
              ("trend: c = +4, drift 0.3", 4, 0.0, 0.3, "trend"),
              ("const used, c = 0, drift 0.3", 0, 0.0, 0.3, "const")]
    with Pool(2) as pool:
        res = pool.map(case_a, [(i, *cs, reps, L) for i, cs in enumerate(cases)])
    say(f"Part A. Rejection rates, length {L}, {reps} replications, 5% level (standard error at most {0.5 / reps ** 0.5:.3f})")
    say(f"{'case':32s} lagged   ERS-P  thesis | calibrated: lower   upper   total | ADF right 1% | ERS 4% or ADF 1% | same decision")
    for label, r in res:
        say(f"{label:32s} {r[0]:6.3f}  {r[1]:6.3f}  {r[2]:6.3f} | {r[3]:17.3f}  {r[4]:6.3f}  {r[5]:6.3f} | {r[6]:12.3f} | {r[7]:16.3f} | {r[8]:8.3f}")


def case_b(args):
    """One row of thesis Table 2.12 with the routines and critical values the thesis names: lagged-series
    statistic against 6.50 (its Table 2.3); urca's P-test with a trend and lag.max = 4 against urca's 10%
    value 6.89; urca's DF-GLS with a trend against -2.57; Algorithm 1 with those and the cutoff 20.09299.
    The thesis does not print its ADF call; a trend and 9 lagged differences (the default of
    tseries::adf.test at this length) is the setting that matches its column, 1 lag is shown beside it."""
    i, phi, reps, L = args
    rng = np.random.default_rng([SEED, 2, i])
    out = np.zeros(9)
    for _ in range(reps):
        x = ar1(rng, L, phi)
        adf9 = _cdf(adf_tau(x, 9, "trend")[0], "tau_trend", L) <= 0.10
        adf1 = _cdf(adf_tau(x, 1, "trend")[0], "tau_trend", L) <= 0.10
        lr = lagged_series_test(x, k=3, p=1, det="const")
        pu = urca_ptest(x, "trend", 4)[0]
        dfg = ers_test(x, "dfgls", "trend", lags=4).statistic
        cal = ers_lagged_test(x, det="trend", ers="ptest", lags="bic", max_lags=4, level=0.10)
        out += [not adf9, lr.statistic <= 6.50, pu > 6.89, dfg > -2.57, pu > 6.89 and lr.statistic < 20.09299,
                cal.unit_root, not adf1, cal.pvalue_left > 0.10, lr.pvalue > 0.10]
    return phi, out / reps


THESIS_212 = {1.010: (1.0000, 0.0040, 1.0000, 0.0652, 0.0008), 1.005: (0.9974, 0.0466, 0.9968, 0.9968, 0.0728),
              1.000: (0.9022, 0.8894, 0.8970, 0.8968, 0.8968), 0.990: (0.6998, 0.5064, 0.5082, 0.5108, 0.5082),
              0.980: (0.2862, 0.0612, 0.0570, 0.0662, 0.0570), 0.970: (0.0636, 0.0030, 0.0020, 0.0036, 0.0020),
              0.960: (0.0078, 0.0000, 0.0000, 0.0000, 0.0000), 0.950: (0.0080, 0.0000, 0.0000, 0.0000, 0.0000),
              0.900: (0.0000, 0.0000, 0.0000, 0.0000, 0.0000), 0.000: (0.0000, 0.0000, 0.0000, 0.0000, 0.0000)}


def part_b(reps=5000, L=1000):
    with Pool(2) as pool:
        res = pool.map(case_b, [(i, phi, reps, L) for i, phi in enumerate(THESIS_212)])
    names = ("ADF", "lagged-series", "ERS P-test", "ERS DF-GLS", "thesis rule")
    say(f"\nPart B. Thesis Table 2.12, reconstructed: proportions of failures to reject, length {L}, {reps} replications, 10% level")
    say("Each cell: thesis value, value here, and z = (here - thesis) / standard error of the difference of two runs.")
    say("Here: ADF with a trend and 9 lagged differences; lagged-series statistic against 6.50; urca's P-test against 6.89;")
    say("urca's DF-GLS against -2.57; Algorithm 1 with urca's P-test and the cutoff 20.09299.")
    say("  phi    " + "".join(f"{nm:^26s}" for nm in names) + "| calibrated rule")
    say("         " + "  thesis   here      z    " * 5 + "| here")
    for phi, r in res:
        t = THESIS_212[phi]
        cells = []
        for j in range(5):
            se = ((t[j] * (1 - t[j]) + r[j] * (1 - r[j])) / reps) ** 0.5
            z = f"{(r[j] - t[j]) / se:6.1f}" if se > 0 else "   n/a"
            cells.append(f"  {t[j]:6.4f} {r[j]:6.4f} {z}  ")
        say(f"  {phi:5.3f}  " + "".join(cells) + f"| {r[5]:6.4f}")
    say("\nFor comparison, on the same series: ADF with a trend and 1 lagged difference; this package's own P-test and")
    say("lagged-series test with their tabulated p-values.")
    say("  phi     ADF, 1 lag   package P-test   package lagged-series")
    for phi, r in res:
        say(f"  {phi:5.3f}  {r[6]:10.4f}   {r[7]:14.4f}   {r[8]:21.4f}")


_LINES = []


def say(text=""):
    print(text, flush=True)
    _LINES.append(text)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "AB"
    for part, fn in (("A", part_a), ("B", part_b)):
        if part in which:
            _LINES.clear()
            fn()
            (root / "replication/output").mkdir(exist_ok=True)
            (root / f"replication/output/ers_lagged_power_{part}.txt").write_text("\n".join(_LINES) + "\n")
