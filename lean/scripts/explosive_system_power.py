"""Power with a system of n = 4 series, k = 3, T = 200: stacked test at rank n (p = 0, 1, 2) versus
ordinary Johansen at rank 0 (q = 0 and q = 5 lagged differences) and one-sided Dickey-Fuller on each
series (reject if the smallest of the four t-ratios is below its 5% null quantile).
rho = 1 + c/T for every series unless stated. All critical values are size-exact (simulated null)."""
import numpy as np
from idea_tests import johansen, trace, df_tau
rng = np.random.default_rng(11)
n, k, T = 4, 3, 200
L = T + 2 * k + 2

def gen(N, rhos, start):
    e = rng.standard_normal((N, L + start, n))
    Y = np.zeros_like(e)
    for t in range(1, L + start):
        Y[:, t] = Y[:, t - 1] * rhos + e[:, t]
    return Y[:, start:]

def stats(Y):
    out = {}
    Z = np.concatenate([Y[:, k:], Y[:, :-k]], axis=2)
    for p in (0, 1, 2):
        lam, ns = johansen(Z, p, T=T)
        out[f"stack p={p}"] = trace(lam, ns, n)
    for q in (0, 5):
        lam, no = johansen(Y, q, T=T)
        out[f"Johansen q={q}"] = trace(lam, no, 0)
    out["DF left (min of 4)"] = -np.min(np.stack([df_tau(Y[:, :, j], L - T)[0] for j in range(n)], 1), 1)
    return out

for start, label in ((0, "start at zero"), (50, "series already running for 50 periods")):
    null = stats(gen(8000, np.ones(n), start))
    cv = {key: np.quantile(v, 0.95) for key, v in null.items()}
    keys = list(cv)
    print(f"\n--- {label} ---")
    print("5% critical values: " + ", ".join(f"{kk}: {cv[kk]:.2f}" for kk in keys))
    print(f"{'scenario':34s}" + "".join(f"{kk:>20s}" for kk in keys))
    scen = [("null (4 random walks)", np.ones(n))]
    scen += [(f"all four explosive, c={c}", np.full(n, 1 + c / T)) for c in (1, 2, 4, 6)]
    scen += [(f"one explosive (c={c}), three RW", np.array([1 + c / T, 1, 1, 1])) for c in (4, 6)]
    scen += [(f"all four stationary, c={c}", np.full(n, 1 + c / T)) for c in (-5, -10, -20)]
    for name, rhos in scen:
        s = stats(gen(3000, rhos, start))
        print(f"{name:34s}" + "".join(f"{np.mean(s[kk] > cv[kk]):20.3f}" for kk in keys))
    s = stats(gen(3000, np.full(n, 1 + 4 / T), start))
    print("same-sample agreement at c=4: P(stack p=2 and Johansen q=5 decide alike) =",
          f"{np.mean((s['stack p=2'] > cv['stack p=2']) == (s['Johansen q=5'] > cv['Johansen q=5'])):.3f}",
          " max |difference of the two statistics| =", f"{np.abs(s['stack p=2'] - s['Johansen q=5']).max():.1e}")
