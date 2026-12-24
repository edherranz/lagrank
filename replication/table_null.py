"""Finite-sample null behaviour of the lagged-series test, computed with the package itself.
Reproduces the table 'Null distribution in finite samples' of the theory note [T1]."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python/src"))
import numpy as np
from lagrank import simulate_null, critical_values

cv = critical_values(1, "const")[0.05]
print(f"asymptotic 5% critical value: {cv:.2f}")
print(" k  p  length    q90    q95    q99   P(LR > cv)   mean lambda1   1/(k-p)")
for k, p in ((3, 0), (3, 1), (3, 2), (5, 1)):
    for L in (100, 250, 1000):
        s = simulate_null(L, k, p, "const", nsim=20000, seed=1000 * k + 10 * p + L)
        q = np.quantile(s["statistic"], [0.90, 0.95, 0.99])
        print(f" {k}  {p}  {L:5d}   {q[0]:5.2f}  {q[1]:5.2f}  {q[2]:5.2f}     {np.mean(s['statistic'] > cv):.3f}        "
              f"{s['first_eigenvalue'].mean():.4f}       {1 / (k - p):.4f}")
