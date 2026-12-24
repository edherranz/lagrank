"""Size of alternating_root_test: series with a root at -1, a level, a trend and a starting value.

python3 alternating_size.py > output/alternating_size.txt      (about ten minutes on two cores)"""
import pathlib, sys, warnings
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python/src"))
import lagrank as lr
warnings.simplefilter("ignore")

CASES = [(L, det, level, start) for L in (205, 400) for det in ("const", "trend") for level, start in ((0, 0), (10, 0), (10, 1000))]
SHORT = [(L, det) for L in (25, 26, 50) for det in ("const", "trend")]


def series(rng, L, det, level, start, rho=-1.0):
    e, u = rng.standard_normal(L), np.zeros(L)
    u[0] = start + e[0]
    for t in range(1, L):
        u[t] = rho * u[t - 1] + e[t]
    return u + level + (0.5 * np.arange(L) if det == "trend" else 0)


def block(b):
    rng = np.random.default_rng([20261224, b])
    a = np.array([[lr.alternating_root_test(series(rng, *c), det=c[1]).pvalue <= 0.05 for c in CASES] for _ in range(250)])
    s = np.array([[(lr.alternating_root_test((x := series(rng, L, det, 10, 100)), det=det).pvalue <= 0.05,
                    lr.alternating_root_test(x, det=det, pvalue="simulate", nsim=199, seed=int(rng.integers(2**31))).pvalue <= 0.05)
                   for L, det in SHORT] for _ in range(125)])
    return a.mean(axis=0), s.mean(axis=0)


if __name__ == "__main__":
    with Pool(2) as pool:
        out = pool.map(block, range(32), 1)
    a, s = (np.mean([o[i] for o in out], axis=0) for i in (0, 1))
    print("alternating_root_test, k = 3, p = 1, nominal 5%, Gaussian shocks, root -1")
    print("\nasymptotic p-values, 8000 series per row (standard error 0.0024)\nlength  terms  level  start  rejection rate")
    for c, v in zip(CASES, a):
        print(f"{c[0]:5d}   {c[1]:5s}  {c[2]:5d}  {c[3]:5d}  {v:.3f}")
    print("\nshort series, level 10, start 100, 4000 series per row (standard error 0.0034)\nlength  terms  asymptotic  simulated (199 draws)")
    for c, v in zip(SHORT, s):
        print(f"{c[0]:5d}   {c[1]:5s}  {v[0]:.3f}       {v[1]:.3f}")
