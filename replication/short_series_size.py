"""Size of the lagged-series test with asymptotic p-values in short series:
Gaussian random walks, k = 3, p = 1, nominal 5% and 1%, by length and deterministic terms.
The package warns below length 100 and offers pvalue="simulate", which is exact for Gaussian
random walks whatever the length.

Usage: python3 short_series_size.py
"""
import pathlib
import sys
import warnings
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python/src"))
from lagrank import lagged_series_test                                               # noqa: E402

SEED, REPS = 20261224, 10000
LENGTHS = (25, 30, 40, 50, 75, 100, 200, 500)


def cell(args):
    i, det, L = args
    rng = np.random.default_rng([SEED, i])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pv = np.array([lagged_series_test(np.cumsum(rng.standard_normal(L)), det=det).pvalue for _ in range(REPS)])
    return det, L, np.mean(pv <= 0.05), np.mean(pv <= 0.01)


if __name__ == "__main__":
    jobs = [(i, det, L) for i, (det, L) in enumerate((d, L) for d in ("none", "const", "trend") for L in LENGTHS)]
    with Pool(2) as pool:
        res = pool.map(cell, jobs)
    print(f"Lagged-series test (k = 3, p = 1), asymptotic p-values, Gaussian random walks, {REPS} series per cell")
    print("det    length   rejected at 5%   at 1%")
    for det, L, a, b in res:
        print(f"{det:6s} {L:6d}   {a:14.3f}   {b:5.3f}")
