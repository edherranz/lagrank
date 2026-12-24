"""Do the results stay the same when they must? Run from the project folder: python3 tools/invariance_sweep.py [seed]

The series are random walks with integer values, so that adding a level or a drift c t (integers too), changing the
sign or multiplying by a power of two is exact in floating point. Every statistic, date and p-value must then be the
same up to rounding: dates, lags and p-values that count paths exactly, the rest to 1e-8 plus 1e-14 times the size of the
drift in units of the steps.
A comparison of R with Python cannot find a fault that both share; this can. tools/invariance_sweep.R is the same in R."""
import pathlib, sys, warnings
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python/src"))
import lagrank as lr
warnings.simplefilter("ignore")


def nums(r, exact=()):
    """Statistics and tabulated p-values (compared with a tolerance); dates, lag counts and p-values that count paths (exactly)."""
    f = lambda v: np.array([np.nan if u is None else float(u) for u in v])
    return f(r), f(exact)


def tests(T, n=3, nsim=99, seed=0):
    """name -> (function of a matrix, allows a drift)"""
    S = np.where(np.random.default_rng(seed).random((nsim, T - 1)) < 0.5, -1.0, 1.0)
    F = {}
    for det in ("const", "trend"):
        tr = det == "trend"
        for p in (0, 1, "max"):
            F[f"lagged {det} {p}"] = lambda Y, det=det, p=p: nums([(r := lr.lagged_series_test(Y[:, 0], p=p, det=det)).statistic, r.pvalue]), tr
        F[f"signed_root {det}"] = lambda Y, det=det: nums([(r := lr.signed_root(Y[:, 0], det=det))["root"], r["adf_t"]]), tr
        F[f"partner {det}"] = lambda Y, det=det: nums([(r := lr.partner_test(Y[:, 0], lr.ma_weights(3), det=det)).statistic, r.pvalue]), tr
        F[f"first {det}"] = lambda Y, det=det: nums([(r := lr.first_eigenvalue_test(Y[:, 0], det=det, nsim=49, seed=1)).eigenvalue], [r.pvalue]), tr
        F[f"rolling {det}"] = lambda Y, det=det: nums(lr.rolling_lagged_test(Y[:, 0], window=60, step=20, det=det).sign_t), tr
        F[f"johansen {det}"] = lambda Y, det=det: nums(lr.johansen_eigen(Y, 1, det)[0]), tr
        F[f"alternating {det}"] = lambda Y, det=det: nums([(r := lr.alternating_root_test(Y[:, 0], det=det)).statistic, r.pvalue]), tr
        for lg in (0, 2):
            F[f"adf {det} {lg}"] = lambda Y, det=det, lg=lg: nums(lr.adf_tau(Y[:, 0], lg, det)[:1]), tr
        for ty in ("ptest", "dfgls"):
            for lg in (0, 2, "bic"):
                F[f"ers {ty} {det} {lg}"] = lambda Y, det=det, ty=ty, lg=lg: nums([(r := lr.ers_test(Y[:, 0], ty, det, lg)).statistic, r.pvalue], [r.lags]), tr
    F["stacked"] = lambda Y: nums([row[c] for row in lr.stacked_rank_test(Y).table for c in ("statistic", "pvalue")]), False
    for kw in ({}, {"null_lags": 1}, {"rank": 1}, {"rank": 1, "null_lags": 2}, {"vector": "stack"}, {"rank": 1, "vector": "stack"}):
        F[f"joint {kw}"] = lambda Y, kw=kw: nums([*(r := lr.joint_unit_root_test(Y, signs=S, **kw)).statistics.values(), *r.roots], [r.pvalue]), False
    for m in ("level", "both"):
        for d in ("null", "min", T // 2):
            for lg in (0, 1, "aic"):
                F[f"break {m} {d} {lg}"] = lambda Y, m=m, d=d, lg=lg: nums([(r := lr.break_test(Y[:, 0], m, lg, d, signs=S)).stat], [r.pvalue, r.break_date, r.lags]), True
        F[f"break {m} system"] = lambda Y, m=m: nums([(r := lr.break_test(Y, m, 1, signs=S)).stat], [r.pvalue, r.break_date]), True
    for m in ("level", "trend", "both"):
        for lg in (0, 1, 3):
            F[f"za {m} {lg}"] = lambda Y, m=m, lg=lg: nums([(r := lr.za_test(Y[:, 0], m, lg)).stat], r.breaks), True
    F["bai_perron"] = lambda Y: nums([], lr.bai_perron(Y[:, 0])), True
    F["za_lagged"] = lambda Y: nums([(r := lr.za_lagged_test(Y[:, 0])).stat, r.details["lagged-series statistic"]], [*r.breaks, r.reject]), False
    F["hbpza"] = lambda Y: nums([(r := lr.hbpza_test(Y[:, 0])).stat], r.breaks), True
    F["segment_adf"] = lambda Y: nums([v for s in lr.segment_adf_test(Y[:, 0]) for v in (s["stat"], s["pvalue"])],
                                       [s["start"] for s in lr.segment_adf_test(Y[:, 0])]), True
    F["threshold"] = lambda Y: nums([(r := lr.threshold_test(Y[:, 0], signs=S)).stat], [r.pvalue]), False
    return F


def changes(T):
    t = np.arange(T, dtype=float)[:, None]
    for c in (1e4, 1e8, 1e12):
        yield f"level {c:g}", lambda Y, c=c: Y + c, 1.0, False         # the first value is subtracted exactly
    for c in (1e2, 1e4, 25e3, 3e4, 1e5, 1e6, 1e8, 1e10):
        yield f"drift {c:g}", lambda Y, c=c: Y + c * t, c * T, True
    yield "sign", lambda Y: -Y, 1.0, False
    for s in (2.0 ** -400, 2.0 ** -30, 2.0 ** 30, 2.0 ** 400):
        yield f"scale {s:.0e}", lambda Y, s=s: Y * s, 1.0, False


def main(seed):
    rng, bad, done, refused = np.random.default_rng(seed), 0, 0, 0
    for T, unit in ((120, 1), (120, 64), (200, 64)):          # steps of +-1, and rounded normal steps
        E = np.where(rng.random((T, 3)) < 0.5, -1.0, 1.0) if unit == 1 else np.round(unit * rng.standard_normal((T, 3)))
        Y = np.cumsum(E, axis=0)
        for name, (f, trend) in tests(T, seed=seed).items():
            try:
                a = f(Y)
            except Exception as e:                            # e.g. ties: must stop on every version of the data
                a = type(e).__name__
                bad += 1
                print(f"T={T} step {unit} | {name} stops on the data as they are: {e}")
            for what, g, size, drift in changes(T):
                if drift and not trend:
                    continue
                done += 1
                try:
                    b = f(g(Y))
                except Exception as e:
                    b = type(e).__name__ + ": " + str(e)[:60]
                if isinstance(a, str) or isinstance(b, str):
                    same = isinstance(a, str) and isinstance(b, str) and b.startswith(a)
                else:
                    (u, d1), (v, d2) = a, b
                    tol = 1e-8 + 1e-14 * size / unit
                    same = (u.shape == v.shape and d1.shape == d2.shape and np.array_equal(d1, d2, equal_nan=True)
                            and np.all((np.abs(u - v) <= tol * np.maximum(1, np.abs(u))) | (np.isnan(u) & np.isnan(v))))
                if not same and drift and size >= 1e8 * T and isinstance(b, str) and b.startswith(("SingularRegressionError", "ValueError")):
                    refused += 1                              # allowed: too few digits are left, and the test says so
                elif not same:
                    bad += 1
                    print(f"T={T} step {unit} | {name} | {what} | {a} | {b}")
    print(f"{len(tests(120))} settings, {done} comparisons, {refused} refused at drifts of 1e8 and more, {bad} differences")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
