"""Naming the series: the two kinds of single-series p-values of the joint test, and what a root
far above one does to tests calibrated by sign flips.

Four series, 205 observations, 5% level, Gaussian shocks with correlation 0.5 (Student t(3) in one
row); series 1 has the stated root, the others are random walks; designs as in joint_test_study.py.

Columns
  joint        the default joint test (system statistic and both signed roots, 199 sign flips)
  upper only   all the weight on the largest signed root
  flagged, paths / table   the affected series has an adjusted p-value at most 0.05, with
               series_pvalue = "paths" (min-p over the sign-flipped copies) and "table"
               (tabulated Dickey-Fuller law, Bonferroni over 8 statistics)
  random walk flagged, paths / table   some random-walk series has an adjusted p-value at most 0.05

Usage: python3 joint_series_study.py     (output is also written to replication/output/)
"""
import pathlib
import sys
import warnings
from multiprocessing import Pool

import numpy as np

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python/src"))
from lagrank import joint_unit_root_test                                             # noqa: E402
import joint_options_study as jo                                                     # noqa: E402

SEED = 20261229


def cell(args):
    i, label, spec, nulls, reps = args
    rng = np.random.default_rng([SEED, i])
    out = np.zeros(6)
    nulls = set(nulls)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(reps):
            Y = jo.make_ma(rng, spec)
            seed = int(rng.integers(1 << 31))
            a = joint_unit_root_test(Y, nsim=jo.NSIM, seed=seed)
            u = joint_unit_root_test(Y, nsim=jo.NSIM, seed=seed, weights={"vector": 0, "lower": 0})
            t = joint_unit_root_test(Y, nsim=19, seed=seed, series_pvalue="table")
            fa = {int(nm) - 1 for nm, _, _ in a.flagged}
            ft = {int(nm) - 1 for nm, _, _ in t.flagged}
            out += [a.reject, u.reject, len(fa - nulls) > 0, len(ft - nulls) > 0, len(fa & nulls) > 0, len(ft & nulls) > 0]
    return label, out / reps, reps, len(nulls) < jo.N


if __name__ == "__main__":
    g = "gauss"
    every, rest = (0, 1, 2, 3), (1, 2, 3)
    cells = [("four random walks", (g, 0.5, "null", 1.0, ""), every, 2000),
             ("four random walks, Student t(3)", ("t3", 0.5, "null", 1.0, ""), every, 1000),
             ("four random walks, std. dev. doubles", ("break", 0.5, "null", 1.0, ""), every, 1000),
             ("series 1 has root 0.80", (g, 0.5, "one", 0.80, ""), rest, 1000),
             ("series 1 has root 0.90", (g, 0.5, "one", 0.90, ""), rest, 1000),
             ("series 1 has root 1.01", (g, 0.5, "one", 1.01, ""), rest, 1000),
             ("series 1 has root 1.02", (g, 0.5, "one", 1.02, ""), rest, 1000),
             ("series 1 has root 1.03", (g, 0.5, "one", 1.03, ""), rest, 1000),
             ("series 1 has root 1.05", (g, 0.5, "one", 1.05, ""), rest, 1000),
             ("series 1 has root 1.10", (g, 0.5, "one", 1.10, ""), rest, 1000)]
    jobs = [(i, label, spec, nulls, reps) for i, (label, spec, nulls, reps) in enumerate(cells)]
    with Pool(2) as pool:
        res = pool.map(cell, jobs, chunksize=1)
    lines = [f"Single-series p-values of the joint test: {jo.N} series, {jo.L} observations, {jo.NSIM} sign flips, level 0.05",
             "Rejection and flagging rates; standard error at most 0.016 with 1000 samples, about 0.005 near 5% with 2000.", "",
             f"{'design':34s} {'joint':>7s} {'upper only':>11s} {'flagged, paths':>15s} {'flagged, table':>15s} "
             f"{'random walk flagged, paths':>27s} {'table':>7s} {'samples':>8s}"]
    for label, o, reps, has in res:
        aff = (f"{o[2]:15.3f} {o[3]:15.3f}" if has else f"{'--':>15s} {'--':>15s}")
        lines.append(f"{label:34s} {o[0]:7.3f} {o[1]:11.3f} {aff} {o[4]:27.3f} {o[5]:7.3f} {reps:8d}")
    text = "\n".join(lines)
    print(text)
    (root / "replication/output").mkdir(exist_ok=True)
    (root / "replication/output/joint_series_study.txt").write_text(text + "\n")
