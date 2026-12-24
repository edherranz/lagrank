"""In which tail do rejections of the lagged-series test fall?

x_t = rho x_{t-1} + e_t from zero, Gaussian shocks, k = 3, p = 1, constant, asymptotic 5% level.
For each root: the rejection rate, and among rejections the share labelled "upper tail" by the
package (sign of the Dickey-Fuller t-ratio with k + p = 4 lagged differences) and the share with a
positive Dickey-Fuller slope without lagged differences. Lengths 200 and 800, 4000 series per row.
"Refused" counts series for which the package stops because the regressors are collinear to
seven digits, which happens when a root above one has made the series grow by many orders of
magnitude; rates are over the remaining series.

Usage: python3 direction_check.py
"""
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python/src"))
from lagrank import lagged_series_test                                               # noqa: E402

SEED, REPS = 20261225, 4000


def cell(args):
    i, L, rho = args
    rng = np.random.default_rng([SEED, i])
    rej = up = plain = refused = 0
    for _ in range(REPS):
        e = rng.standard_normal(L)
        x = np.empty(L)
        prev = 0.0
        for t in range(L):
            prev = rho * prev + e[t]
            x[t] = prev
        try:
            r = lagged_series_test(x)
        except ValueError:          # the package refuses series whose regressors are numerically collinear
            refused += 1
            continue
        if r.sign_t is None:        # pair regression estimable, sign regression not: treated as refused
            refused += 1
            continue
        if r.pvalue <= 0.05:
            rej += 1
            up += r.sign_t > 0
            plain += r.slope > 0
    done = REPS - refused
    return (L, rho, rej / done if done else float("nan"), (up / rej if rej else float("nan")),
            (plain / rej if rej else float("nan")), refused)


if __name__ == "__main__":
    jobs = [(i, L, rho) for i, (L, rho) in enumerate((L, rho) for L in (200, 800) for rho in (0.90, 0.95, 0.98, 1.0, 1.005, 1.01, 1.02, 1.03))]
    with Pool(2) as pool:
        res = pool.map(cell, jobs)
    print(f"Lagged-series test (k = 3, p = 1, constant), asymptotic 5% level, {REPS} series per row")
    print("length   root   rejected   upper tail among rejections: package label   plain Dickey-Fuller slope > 0   refused")
    for L, rho, r, a, b, n in res:
        print(f"{L:6d}  {rho:5.3f}   {r:8.3f}   {a:42.3f}   {b:29.3f}   {n:7d}")
