"""Serially dependent differences in the joint test: what `null_lags` and more lagged differences
in the statistics do. Four series, 205 observations, 199 reference paths, 5% level, Gaussian
shocks with correlation 0.5; designs as in joint_test_lags.py. Null: random walks without
cointegration (rank = 0).

Columns
  flips         sign flips, statistics with one lagged difference (the default)
  null 4        reference paths from a model with 4 lagged differences fitted under the null
  null 8        the same with 8
  stat 4, flips statistics with k = 5 and 4 lagged differences, sign flips
  stat 4, null 4  statistics with k = 5 and 4 lagged differences, null model with 4

"no ref." is the largest share, over the columns with a fitted null model, of samples in which
that model had a root outside the unit circle, so that the test was inconclusive (not counted
as a rejection).

Usage: python3 joint_null_lags_study.py     (output is also written to replication/output/)
"""
import pathlib
import sys
from multiprocessing import Pool

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python/src"))
import joint_options_study as jo                                                     # noqa: E402

CALLS = [{}, {"null_lags": 4}, {"null_lags": 8}, {"k": 5, "p": 4, "lags": 4}, {"k": 5, "p": 4, "lags": 4, "null_lags": 4}]
HEAD = ["flips", "null 4", "null 8", "stat 4, flips", "stat 4, null 4"]

if __name__ == "__main__":
    g = "gauss"
    cells = [("independent differences", (g, 0.5, "null", 1.0, ""), 1000),
             ("differences AR(1) +0.5", (g, 0.5, "null", 1.0, "ar0.5"), 1000),
             ("differences MA(1) -0.5", (g, 0.5, "null", 1.0, "ma-0.5"), 1000),
             ("differences MA(1) -0.8", (g, 0.5, "null", 1.0, "ma-0.8"), 1000),
             ("alternative: one root 0.90", (g, 0.5, "one", 0.90, ""), 500),
             ("alternative: one root 1.01", (g, 0.5, "one", 1.01, ""), 500),
             ("alternative: spread with root 0.80", (g, 0.5, "spread", 0.80, ""), 500)]
    jobs = [(100 + i, 5, label, ("base", spec), CALLS, reps) for i, (label, spec, reps) in enumerate(cells)]
    with Pool(2) as pool:
        res = pool.map(jo.cell, jobs, chunksize=1)
    lines = [f"Joint test under serially dependent differences: {jo.N} series, {jo.L} observations, {jo.NSIM} reference paths, level 0.05",
             "Rejection rates; standard error at most 0.016 with 1000 samples and 0.022 with 500.", "",
             f"{'design':36s} " + "   ".join(f"{h:>14s}" for h in HEAD) + "   (inconcl.)   samples"]
    for part, label, o, x, reps in res:
        lines.append(f"{label:36s} " + "   ".join(f"{o[2 * j]:14.3f}" for j in range(len(CALLS)))
                     + f"   {max(o[2 * j + 1] for j in (1, 2, 4)):9.3f}   {reps:7d}")
    text = "\n".join(lines)
    print(text)
    (root / "replication/output").mkdir(exist_ok=True)
    (root / "replication/output/joint_null_lags_study.txt").write_text(text + "\n")
