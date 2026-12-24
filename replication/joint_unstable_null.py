"""True nulls whose fitted null model is often unstable.
Such samples are inconclusive: no p-value and no decision.
A: one series of length 100 with AR(1) differences, rank = 0, null_lags = 1.
B: a random walk and the same walk plus an AR(1) spread, length 100, rank = 1, lags = 0.
Usage: python3 joint_unstable_null.py > output/joint_unstable_null.txt"""
import pathlib, sys, warnings
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python/src"))
from lagrank import joint_unit_root_test
warnings.simplefilter("ignore")


def ar(rng, phi, n):
    v = np.empty(n)
    v[0] = rng.standard_normal() / np.sqrt(1 - phi ** 2)
    e = rng.standard_normal(n)
    for t in range(1, n):
        v[t] = phi * v[t - 1] + e[t]
    return v


print("Length 100, 199 paths, level 0.05, 2000 samples a row\ndesign  coefficient  rejected  inconclusive")
for d, (kind, phi) in enumerate([("A", .5), ("A", .9), ("A", .95), ("A", .99), ("A", .995), ("B", .5), ("B", -.95), ("B", -.99), ("B", -.995)]):
    rng, r, z = np.random.default_rng([20261223, d]), 0, 0
    for i in range(2000):
        if kind == "A":
            q = joint_unit_root_test(np.r_[0, np.cumsum(ar(rng, phi, 99))], null_lags=1, nsim=199, seed=i)
        else:
            w = np.cumsum(rng.standard_normal(100))
            q = joint_unit_root_test(np.column_stack([w, w + ar(rng, phi, 100)]), rank=1, lags=0, nsim=199, seed=i)
        r, z = r + bool(q.reject), z + (q.pvalue is None)
    print(f"{kind:6s}  {phi:11g}  {r / 2000:8.4f}  {z / 2000:12.4f}", flush=True)
