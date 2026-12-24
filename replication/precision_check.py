"""Accuracy of the statistics on strongly explosive paths, against 60-digit arithmetic.

A root above one makes a series grow geometrically, and its successive differences become nearly
proportional. The package solves its regressions by QR in double precision and refuses a
regression whose regressors are collinear beyond a ratio of 1e-9. This script compares the
lagged-series statistic and the t-ratio that signs it with the same quantities computed from the
normal equations in 60-digit arithmetic (mpmath), on paths x_t = rho x_{t-1} + e_t of increasing
growth, and reports where the package starts to refuse.

Usage: python3 precision_check.py        (needs mpmath)
"""
import pathlib
import sys
import warnings

import mpmath as mp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python/src"))
from lagrank import lagged_series_test                                               # noqa: E402

mp.mp.dps = 60


def reference(x, k=3, p=1):
    """(lagged-series statistic, Dickey-Fuller t-ratio with k + p lagged differences), constant fitted."""
    x = [mp.mpf(float(v)) for v in x]
    L = len(x)
    z = [(x[t], x[t - k]) for t in range(k, L)]
    dz = [(z[t][0] - z[t - 1][0], z[t][1] - z[t - 1][1]) for t in range(1, len(z))]
    rows = range(p, len(dz))
    Y0 = mp.matrix([[dz[t][0], dz[t][1]] for t in rows])
    Y1 = mp.matrix([[z[t][0], z[t][1]] for t in rows])
    W = mp.matrix([[1] + [dz[t - i][j] for i in range(1, p + 1) for j in range(2)] for t in rows])
    n = Y0.rows
    proj = mp.inverse(W.T * W)
    R0, R1 = Y0 - W * (proj * (W.T * Y0)), Y1 - W * (proj * (W.T * Y1))
    S00, S01, S11 = R0.T * R0, R0.T * R1, R1.T * R1
    M = mp.inverse(S11) * (S01.T * (mp.inverse(S00) * S01))
    tr, dt = M[0, 0] + M[1, 1], M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    stat = -n * mp.log(1 - (tr - mp.sqrt(tr * tr - 4 * dt)) / 2)
    q = k + p
    dx = [x[t] - x[t - 1] for t in range(1, L)]
    idx = list(range(q, len(dx)))[-n:]
    X = mp.matrix([[x[t], 1] + [dx[t - i] for i in range(1, q + 1)] for t in idx])
    y = mp.matrix([dx[t] for t in idx])
    inv = mp.inverse(X.T * X)
    b = inv * (X.T * y)
    e = y - X * b
    return float(stat), float(b[0] / mp.sqrt((e.T * e)[0] / (n - X.cols) * inv[0, 0]))


def path(rho, L, seed):
    e = np.random.default_rng(seed).standard_normal(L)
    x = np.empty(L)
    prev = 0.0
    for t in range(L):
        prev = rho * prev + e[t]
        x[t] = prev
    return x


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    print("root  length   |last value|   statistic (package)   statistic (60 digits)   rel. error   sign t: rel. error")
    for i, (rho, L) in enumerate(((1.0, 400), (0.9, 400), (1.02, 400), (1.03, 400), (1.02, 800), (1.03, 600), (1.03, 700), (1.03, 800),
                                  (1.03, 850), (1.03, 900), (1.03, 950), (1.03, 1000), (1.05, 500), (1.05, 600), (1.10, 280), (1.10, 330))):
        x = path(rho, L, [20261227, i])
        ref = reference(x)
        try:
            r = lagged_series_test(x)
            out = f"{r.statistic:20.10f}   {ref[0]:20.10f}   {abs(r.statistic - ref[0]) / abs(ref[0]):10.1e}   {abs(r.sign_t - ref[1]) / abs(ref[1]):10.1e}"
        except ValueError:
            out = f"{'refused':>20s}   {ref[0]:20.10f}"
        print(f"{rho:4.2f}  {L:6d}   {abs(x[-1]):12.2e}   {out}")
