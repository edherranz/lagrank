"""The lagged-series test when the differences of a unit-root series are serially dependent.
Rejection rates at the 5% level with asymptotic p-values; every series below
has a unit root, so every rate is a size.

Designs for the differences u_t (e_t independent standard normal):
  iid          u_t = e_t
  AR(1) phi    u_t = phi u_{t-1} + e_t
  AR(4) 0.3    u_t = 0.3 u_{t-4} + e_t                 (needs four lagged differences)
  MA(1) theta  u_t = e_t + theta e_{t-1}               (no finite autoregression when theta != 0)
  seasonal s   x_t = x_{t-s} + e_t                     (unit roots at all s-th roots of one)
Settings: k = 3 with p = 1 (default) and p = 2 (= k - 1, an augmented Dickey-Fuller test with
5 lagged differences); k = 7 with p = 6 (13 lagged differences).

Usage: python3 serial_dependence.py
"""
import pathlib
import sys
import warnings
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python/src"))
from lagrank import lagged_series_test                                               # noqa: E402

SEED, REPS = 20261223, 2000
SETTINGS = ((3, 1), (3, 2), (7, 6))
DESIGNS = [("iid", "ar", 0.0), ("AR(1) +0.5", "ar", 0.5), ("AR(1) -0.5", "ar", -0.5), ("AR(4) 0.3", "ar4", 0.3),
           ("MA(1) -0.5", "ma", -0.5), ("MA(1) -0.8", "ma", -0.8), ("MA(1) +0.8", "ma", 0.8),
           ("seasonal 4", "seas", 4), ("seasonal 12", "seas", 12)]


def series(rng, kind, par, L):
    e = rng.standard_normal(L + 100)
    if kind == "seas":
        x = np.zeros(L + 100)
        for t in range(L + 100):
            x[t] = (x[t - par] if t >= par else 0.0) + e[t]
        return x[100:]
    u = e.copy()
    if kind == "ar":
        for t in range(1, len(u)):
            u[t] += par * u[t - 1]
    elif kind == "ar4":
        for t in range(4, len(u)):
            u[t] += par * u[t - 4]
    elif kind == "ma":
        u[1:] += par * e[:-1]
    return np.cumsum(u[100:])


def cell(args):
    i, (label, kind, par), L = args
    rng = np.random.default_rng([SEED, i])
    hits = np.zeros(len(SETTINGS))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(REPS):
            x = series(rng, kind, par, L)
            hits += [lagged_series_test(x, k, p).pvalue <= 0.05 for k, p in SETTINGS]
    return label, L, hits / REPS


if __name__ == "__main__":
    jobs = [(i, d, L) for i, (d, L) in enumerate((d, L) for L in (200, 1000) for d in DESIGNS)]
    with Pool(2) as pool:
        res = pool.map(cell, jobs)
    print(f"Lagged-series test, unit root in every design: rejection rates at 5%, {REPS} series per cell")
    print(f"(standard error about {np.sqrt(0.05 * 0.95 / REPS):.3f} near 5%)")
    print(f"{'differences':14s} length   " + "   ".join(f"k={k}, p={p}" for k, p in SETTINGS))
    for label, L, r in res:
        print(f"{label:14s} {L:6d}   " + "     ".join(f"{v:6.3f}" for v in r))
