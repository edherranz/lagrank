"""The joint test with lagged differences in the direct system statistic (lags = 0, 1, 2), and with
the lag stack, when the differences are serially dependent. Same design as joint_test_study.py:
four series, 205 observations, 199 common sign flips, 5% level, correlation 0.5.

Sign flips remove serial dependence from the reference paths, so with serially dependent
differences no version of the test is covered by the finite-sample argument. This study shows
which versions keep their size approximately, and what the extra lags cost in power.

Usage: python3 joint_test_lags.py     (output is also written to replication/output/)
"""
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python/src"))
from lagrank import joint_unit_root_test                                             # noqa: E402
from lagrank.joint import _bjoh, _bstandardize, _btrace, _components                 # noqa: E402
import joint_test_study as base                                                      # noqa: E402

SEED = 20261226
N, L, K, P, NSIM, LEVEL = base.N, base.L, base.K, base.P, base.NSIM, base.LEVEL


def make(rng, spec):
    kind, corr, mode, rho, extra = spec
    if extra.startswith("ma"):                       # moving-average differences
        theta = float(extra[2:])
        e = base.innovations(rng, kind, corr)
        e[1:] = e[1:] + theta * e[:-1].copy()
        return np.cumsum(e, axis=0)
    return base.make(rng, spec)


def cell(args):
    i, label, spec, reps = args
    rng = np.random.default_rng([SEED, i])
    hits = np.zeros(4)
    for rep in range(reps):
        Y = make(rng, spec)
        S = rng.choice(np.array([-1.0, 1.0]), size=(NSIM, L - 1))
        flips = np.vstack([np.ones((1, L - 1)), S])
        paths = np.concatenate([np.zeros((NSIM + 1, 1, N)), np.cumsum(flips[:, :, None] * np.diff(Y, axis=0)[None], axis=1)], axis=1)
        C = _components(paths, K, P, "direct", 0)
        Ys = _bstandardize(paths)
        tests = [C[:, :3]]
        for q in (1, 2):
            e, Tv = _bjoh(Ys, q)
            tests.append(np.column_stack([_btrace(Tv, e), C[:, 1:3]]))
        e, Tv = _bjoh(np.concatenate([Ys[:, K:], Ys[:, :-K]], axis=2), P)
        tests.append(np.column_stack([_btrace(Tv, e[:, N:]), C[:, 1:3]]))
        ps = [base.pmax(t) for t in tests]
        if rep == 0:
            assert abs(joint_unit_root_test(Y, K, P, vector="direct", lags=2, signs=S).pvalue - ps[2]) < 1e-12
            assert abs(joint_unit_root_test(Y, K, P, vector="direct", signs=S).pvalue - ps[1]) < 1e-12      # the default is lags = p
        hits += np.array(ps) <= LEVEL
    return label, hits / reps


if __name__ == "__main__":
    g = "gauss"
    cells = [("null: independent differences", (g, 0.5, "null", 1.0, ""), 2000),
             ("null: differences AR(1) +0.5", (g, 0.5, "null", 1.0, "ar0.5"), 1000),
             ("null: differences AR(1) -0.5", (g, 0.5, "null", 1.0, "ar-0.5"), 1000),
             ("null: differences MA(1) -0.5", (g, 0.5, "null", 1.0, "ma-0.5"), 1000),
             ("null: differences MA(1) -0.8", (g, 0.5, "null", 1.0, "ma-0.8"), 1000),
             ("one root 0.90", (g, 0.5, "one", 0.90, ""), 1000),
             ("one root 1.01", (g, 0.5, "one", 1.01, ""), 1000),
             ("all roots 0.95", (g, 0.5, "all", 0.95, ""), 1000),
             ("spread with root 0.80", (g, 0.5, "spread", 0.80, ""), 1000)]
    with Pool(2) as pool:
        res = pool.map(cell, [(i, lab, spec, reps) for i, (lab, spec, reps) in enumerate(cells)], chunksize=1)
    lines = [f"Joint two-sided test, system statistic with lagged differences: {N} series, {L} observations, {NSIM} sign flips, level {LEVEL:g}",
             "Rejection rates; 2000 paths in the first row, 1000 in the others (standard error at most 0.016).",
             f"{'design':34s} direct, lags 0   direct, lags 1   direct, lags 2   lag stack (k=3, p=1)"]
    for label, r in res:
        lines.append(f"{label:34s} " + "   ".join(f"{v:14.3f}" for v in r))
    text = "\n".join(lines)
    print(text)
    (root / "replication/output").mkdir(exist_ok=True)
    (root / "replication/output/joint_test_lags.txt").write_text(text + "\n")
