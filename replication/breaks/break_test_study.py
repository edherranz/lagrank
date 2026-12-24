"""Size and power of break_test (lags by BIC, then by AIC, the default) and threshold_test. 199 paths per sample, 5% level.
Usage: python3 break_test_study.py    (output also in output/break_test_study.txt)"""
import pathlib, sys, warnings
from multiprocessing import Pool
import numpy as np
root = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "python/src"))
import lagrank as lr
warnings.simplefilter("ignore")

def shocks(rng, T, kind, n=1):
    m = T + 50
    e = rng.standard_normal((m, n))
    if kind == "t3": e = rng.standard_t(3, (m, n)) / 3 ** .5
    if kind == "skew": e = rng.exponential(size=(m, n)) - 1
    if kind == "pm1": e = rng.choice([-1., 1.], (m, n))
    if kind == "zeros": e = rng.choice([-1., 0., 1.], (m, n), p=[.1, .8, .1])
    if kind == "corr": e = e + .8 * rng.standard_normal((m, 1))
    if kind == "garch":
        h = np.ones(n)
        for t in range(1, m):
            h = .05 + .1 * e[t - 1] ** 2 + .85 * h
            e[t] *= h ** .5
    e = e[50 - 1:] if kind[:2] not in ("ar", "ma") else e
    if kind[:2] == "ma": e = (e[1:] + float(kind[2:]) * e[:-1])[48:]
    if kind[:2] == "ar":
        for t in range(1, m): e[t] += float(kind[2:]) * e[t - 1]
        e = e[49:]
    e = e[-T:]
    if kind == "var3": e[int(.3 * T):] *= 3
    return e

def cell(a):
    i, (T, kind, phi, lev, sl, lam, kw, reps, what) = a
    rng = np.random.default_rng([20261223, i]); r = 0; rr = 0
    for _ in range(reps):
        n = 1 if what == "one" else 3
        if what == "band":
            e = shocks(rng, T, kind)[:, 0] + kw.get("drift", 0); x = np.zeros(T); th = kw.get("th", 1e9)
            for t in range(1, T):
                v = x[t - 1]; x[t] = (v if abs(v) <= th else np.sign(v) * (th + phi * (abs(v) - th))) + e[t]
            q = lr.threshold_test(x, nsim=199, seed=int(rng.integers(1 << 31))); r += q.reject
            rr += lr.adf_tau(x, 0, "const")[0] < -2.87
            continue
        e = shocks(rng, T, kind, n); x = np.zeros((T, n)); ph = np.array([phi] + [1.] * (n - 1)) if what != "coint" else np.ones(n)
        for t in range(1, T): x[t] = ph * x[t - 1] + e[t]
        if what == "coint":
            u = np.zeros(T)
            for t in range(1, T): u[t] = phi * u[t - 1] + e[t, 2]
            x[:, 2] = x[:, 0] + x[:, 1] + u
        t = np.arange(T); tb = int(lam * T); D = lev * (t >= tb) + sl * np.maximum(t - tb + 1, 0)
        if "second" in kw: D = D + kw["second"] * np.maximum(t - int(.75 * T) + 1, 0)
        x = x + D[:, None] * np.array([1, -.5, .5])[:n]
        q = lr.break_test(x, nsim=199, seed=int(rng.integers(1 << 31)), **{k: v for k, v in kw.items() if k != "second"})
        r += bool(q.reject); rr += q.pvalue is None            # inconclusive results count as no rejection
    return r / reps, rr / reps

N = {}
rows = []
def add(sec, T, kind, phi, lev, sl, lam=.5, reps=1000, what="one", **kw): rows.append((sec, (T, kind, phi, lev, sl, lam, kw, reps, what)))
for T in (100, 200, 500):
    for lev, sl, lam in ((0, 0, .5), (0, .2, .5), (0, 1, .5), (0, 3, .5), (10, 0, .5), (20, -20, .5), (0, 1, .25), (0, 1, .8)):
        add("A. size, independent shocks", T, "iid", 1, lev, sl, lam, reps=1000 if T < 500 else 500)
for kind in ("ar0.5", "ar-0.5", "ma0.5", "ma-0.5", "ma-0.8", "garch", "var3", "t3", "skew"):
    for sl in (0, 1): add("B. size, other shocks", 200, kind, 1, 0, sl)
add("B. size, other shocks", 200, "ar0.5", 1, 0, 1, lags=0); add("B. size, other shocks", 500, "ma-0.8", 1, 0, 1, reps=500)
add("C. size, two breaks (not allowed for)", 200, "iid", 1, 0, 1, .3, second=-1); add("C. size, two breaks (not allowed for)", 200, "iid", 1, 0, .3, .3, second=-.3)
for T, phi in ((100, .8), (200, .9), (500, .95)):
    for lev, sl in ((0, 0), (0, .2), (0, 1), (0, 3), (10, 0)): add("D. power", T, "iid", phi, lev, sl, reps=600)
add("D. power", 200, "ar0.5", .9, 0, 1, reps=600); add("D. power", 200, "iid", .9, 0, 1, reps=600, date=100); add("D. power", 200, "iid", .9, 0, 1, reps=600, date="min"); add("D. power", 200, "iid", .9, 10, 0, reps=600, model="level")
for sl in (0, 1): add("E. three series, one date: size", 200, "corr", 1, 0, sl, what="three"); add("E. three series, one date: size", 200, "var3", 1, 0, sl, what="three")
add("E. three series, one date: size", 200, "ar0.5", 1, 0, 1, what="three")
for sl in (0, 1): add("F. three series: power, one stationary", 200, "corr", .8, 0, sl, reps=600, what="three"); add("G. three series: power, one stationary combination", 200, "corr", .8, 0, sl, reps=600, what="coint")
for kind in ("iid", "t3", "garch", "var3", "ar0.5"): add("H. threshold test: size (second rate: Dickey-Fuller)", 200, kind, 1, 0, 0, what="band")
add("H. threshold test: size (second rate: Dickey-Fuller)", 200, "iid", 1, 0, 0, what="band", drift=.1)
for phi, th in ((.9, 3), (.7, 6), (.5, 6), (.3, 10)): add("I. threshold test: power (second rate: Dickey-Fuller)", 200, "iid", phi, 0, 0, what="band", th=th)

# every break_test row twice: lags by BIC and by AIC, unless the row fixes them
rows = [(s, (*a[:6], ({"lags": rule, **a[6]} if a[8] != "band" else a[6]), *a[7:])) for rule in ("bic", "aic") for s, a in rows
        if rule == "bic" or not (a[8] == "band" or "lags" in a[6])]

for kind in ("pm1", "zeros"):
    for T in (50, 200): add("K. threshold test: size with tied levels (second rate: Dickey-Fuller)", T, kind, 1, 0, 0, what="band")

if __name__ == "__main__":
    (root / "replication/breaks/output").mkdir(parents=True, exist_ok=True)
    out = open(root / "replication/breaks/output/break_test_study.txt", "w"); sec = ""
    with Pool(2) as pool:
        for (s, a), (r, rr) in zip(rows, pool.imap(cell, [(i, x[1]) for i, x in enumerate(rows)])):
            if s != sec: sec = s; print(s, file=out); print(s)
            ln = f"  T={a[0]:4d} {a[1]:7s} root {a[2]:4g} level {a[3]:3g} slope {a[4]:4g} at {a[5]:4g} {str(a[6]) if a[6] else '':22s} | {r:.3f}" + (f"  {rr:.3f}" if a[8] == "band" else f"  inconclusive {rr:.3f}" if rr else "") + f"  ({a[7]})"
            print(ln, file=out, flush=True); print(ln, flush=True)
