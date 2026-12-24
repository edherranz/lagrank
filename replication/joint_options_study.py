"""The options of joint_unit_root_test: a null with lagged differences, a null of positive rank,
single-series attribution, and weights. Four series, 205 observations, 199 reference paths, 5%
level, Gaussian shocks with correlation 0.5 unless stated; designs as in joint_test_study.py.

Part 1. Null: random walks without cointegration. The sign-flip test (finite-sample valid under
        independent symmetric differences) against the same test with reference paths from a
        model with one lagged difference fitted under the null (null_lags = 1).
Part 2. Null: one stationary combination and three random-walk trends (rank = 1).
Part 3. Which series? Chance of flagging at least one series that is a random walk (family-wise
        error), and chance of flagging the series whose root differs from one.
Part 4. Weights: all of the level on one departure, against equal weights.

"no ref." is the share of samples in which the model fitted under the null had a root outside
the unit circle, so that the test was inconclusive. These samples are not counted as rejections.

Usage: python3 joint_options_study.py     (output is also written to replication/output/)
"""
import pathlib
import sys
import warnings
from multiprocessing import Pool

import numpy as np

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python/src"))
from lagrank import joint_unit_root_test                                             # noqa: E402
import joint_test_study as base                                                      # noqa: E402
from joint_test_lags import make as make_ma                                          # noqa: E402

SEED, N, L, NSIM = 20261228, base.N, base.L, base.NSIM
A_SPREAD = np.array([1.0, 1.0, -1.0, -1.0]) / 2
A_SECOND = np.array([1.0, -1.0, 1.0, -1.0]) / 2
B_DIR = np.array([1.0, -1.0, 0.0, 0.0]) / np.sqrt(2)


def system(rng, design):
    """Designs with a stationary spread (root 0.8) and something else."""
    kind, extra = design
    e = base.innovations(rng, "gauss", 0.5)
    if extra.startswith("ar"):
        phi = float(extra[2:])
        for t in range(1, L):
            e[t] += phi * e[t - 1]
    rho = {"spread90": 0.9, "spread95": 0.95}.get(kind, 0.8)
    A = np.eye(N) + (rho - 1) * np.outer(A_SPREAD, A_SPREAD)
    if kind == "rank2":
        A += (0.8 - 1) * np.outer(A_SECOND, A_SECOND)
    elif kind == "spread+explosive":
        A += (1.02 - 1) * np.outer(B_DIR, B_DIR)
    elif kind == "spread+root90":
        A += (0.9 - 1) * np.outer(B_DIR, B_DIR)
    Y = np.zeros((L, N))
    for t in range(1, L):
        Y[t] = A @ Y[t - 1] + e[t]
    return Y


def cell(args):
    i, part, label, gen, calls, reps = args
    rng = np.random.default_rng([SEED, i])
    out = np.zeros(len(calls) * 2)
    extra = np.zeros(2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(reps):
            Y = make_ma(rng, gen[1]) if gen[0] == "base" else system(rng, gen[1])
            seed = int(rng.integers(1 << 31))
            for j, kw in enumerate(calls):
                r = joint_unit_root_test(Y, nsim=NSIM, seed=seed, **kw)
                out[2 * j] += bool(r.reject)
                out[2 * j + 1] += r.pvalue is None
                if part == 3 and j == 0:
                    nulls = gen[2]                                   # indices of the series that are random walks
                    flagged = {int(nm) - 1 for nm, _, _ in r.flagged}
                    extra += [len(flagged & set(nulls)) > 0, len(flagged - set(nulls)) > 0]
    return part, label, out / reps, extra / reps, reps


if __name__ == "__main__":
    g = "gauss"
    flip, boot1 = {}, {"null_lags": 1}
    r1 = {"rank": 1}
    P1 = [("independent differences", ("base", (g, 0.5, "null", 1.0, "")), 2000),
          ("differences AR(1) +0.5", ("base", (g, 0.5, "null", 1.0, "ar0.5")), 1000),
          ("differences AR(1) -0.5", ("base", (g, 0.5, "null", 1.0, "ar-0.5")), 1000),
          ("differences MA(1) -0.5", ("base", (g, 0.5, "null", 1.0, "ma-0.5")), 1000),
          ("differences MA(1) -0.8", ("base", (g, 0.5, "null", 1.0, "ma-0.8")), 1000),
          ("alternative: one root 0.90", ("base", (g, 0.5, "one", 0.90, "")), 1000),
          ("alternative: one root 1.01", ("base", (g, 0.5, "one", 1.01, "")), 1000),
          ("alternative: one root 1.02", ("base", (g, 0.5, "one", 1.02, "")), 1000),
          ("alternative: spread with root 0.80", ("base", (g, 0.5, "spread", 0.80, "")), 1000)]
    P2 = [("null: spread with root 0.80", ("sys", ("spread80", "")), 2000),
          ("null: spread with root 0.90", ("sys", ("spread90", "")), 1000),
          ("null: spread 0.80, shocks AR(1) +0.5", ("sys", ("spread80", "ar0.5")), 1000),
          ("alternative: second combination, root 0.80", ("sys", ("rank2", "")), 1000),
          ("alternative: a direction with root 0.90", ("sys", ("spread+root90", "")), 1000),
          ("alternative: a direction with root 1.02", ("sys", ("spread+explosive", "")), 1000),
          ("no stationary combination at all", ("base", (g, 0.5, "null", 1.0, "")), 1000)]
    P3 = [("four random walks", ("base", (g, 0.5, "null", 1.0, ""), (0, 1, 2, 3)), 2000),
          ("four random walks, Student t(3)", ("base", ("t3", 0.5, "null", 1.0, ""), (0, 1, 2, 3)), 1000),
          ("series 1 has root 1.01", ("base", (g, 0.5, "one", 1.01, ""), (1, 2, 3)), 1000),
          ("series 1 has root 1.02", ("base", (g, 0.5, "one", 1.02, ""), (1, 2, 3)), 1000),
          ("series 1 has root 0.90", ("base", (g, 0.5, "one", 0.90, ""), (1, 2, 3)), 1000),
          ("series 1 has root 0.80", ("base", (g, 0.5, "one", 0.80, ""), (1, 2, 3)), 1000),
          ("spread with root 0.80", ("base", (g, 0.5, "spread", 0.80, ""), (0, 1, 2, 3)), 1000)]
    W = [{}, {"weights": (1, 0, 0)}, {"weights": (0, 1, 0)}, {"weights": (0, 0, 1)}]
    P4 = [("four random walks", ("base", (g, 0.5, "null", 1.0, "")), 2000),
          ("one root 1.01", ("base", (g, 0.5, "one", 1.01, "")), 1000),
          ("one root 0.90", ("base", (g, 0.5, "one", 0.90, "")), 1000),
          ("spread with root 0.80", ("base", (g, 0.5, "spread", 0.80, "")), 1000)]
    # rows added later; they come last so that the random numbers of the cells above do not change
    P2X = [("null: spread with root 0.95", ("sys", ("spread95", "")), 1000)]
    P3X = [("series 1 has root 1.03", ("base", (g, 0.5, "one", 1.03, ""), (1, 2, 3)), 1000),
           ("series 1 has root 1.05", ("base", (g, 0.5, "one", 1.05, ""), (1, 2, 3)), 1000)]
    jobs = []
    for part, cells, calls in ((1, P1, [flip, boot1]), (2, P2, [r1]), (3, P3, [flip]), (4, P4, W), (2, P2X, [r1]), (3, P3X, [flip])):
        for label, gen, reps in cells:
            jobs.append((len(jobs), part, label, gen, calls, reps))
    with Pool(2) as pool:
        res = pool.map(cell, jobs, chunksize=1)
    lines = [f"Options of the joint test: {N} series, {L} observations, {NSIM} reference paths, level 0.05",
             "Rejection rates; standard error at most 0.016 with 1000 samples, about 0.005 near 5% with 2000.", "",
             "1. Null: random walks without cointegration",
             f"{'design':38s} sign flips   model with one lagged difference   (inconcl.)   samples"]
    for part, label, o, x, reps in res:
        if part == 1:
            lines.append(f"{label:38s} {o[0]:10.3f}   {o[2]:32.3f}   {o[3]:9.3f}   {reps:7d}")
    lines += ["", "2. Null: one stationary combination, three random-walk trends (rank = 1, one lagged difference)",
              f"{'design':44s} rejected   (inconcl.)   samples"]
    for part, label, o, x, reps in res:
        if part == 2:
            lines.append(f"{label:44s} {o[0]:8.3f}   {o[1]:9.3f}   {reps:7d}")
    lines += ["", "3. Single series (sign flips): adjusted p-value at most 0.05",
              f"{'design':34s} joint test rejects   a random-walk series flagged   the affected series flagged   samples"]
    for part, label, o, x, reps in res:
        if part == 3:
            lines.append(f"{label:34s} {o[0]:18.3f}   {x[0]:28.3f}   {x[1]:27.3f}   {reps:7d}")
    lines += ["", "4. Weights (sign flips): all of the level on one departure",
              f"{'design':26s} equal weights   system only   upper tail only   lower tail only   samples"]
    for part, label, o, x, reps in res:
        if part == 4:
            lines.append(f"{label:26s} {o[0]:13.3f}   {o[2]:11.3f}   {o[4]:15.3f}   {o[6]:15.3f}   {reps:7d}")
    text = "\n".join(lines)
    print(text)
    (root / "replication/output").mkdir(exist_ok=True)
    (root / "replication/output/joint_options_study.txt").write_text(text + "\n")
