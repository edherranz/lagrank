"""Size and power of the joint two-sided test (joint_unit_root_test): four series, 205
observations, 199 common sign flips per path, 5% level.

Five tests are formed from the same sign flips on every path:
  J+S  direct Johansen trace statistic (rank 0, one lagged difference) with the largest and the
       smallest signed lagged-series root   -- the package default, vector="direct", lags = p
  V+S  the lag-stack trace statistic (rank at most n) with the same two roots -- vector="stack"
  S    the two signed roots only -- vector="none"
  J, V each system statistic alone, calibrated by the same sign flips
Part 1 reports size under nulls that satisfy the sign-flip assumption, part 2 rejection rates
when the assumption fails although every series has a unit root, part 3 power.

Designs. Innovations have unit variance and common correlation `corr` unless stated. "one": the
first series has autoregressive root rho; "all": every series; "mixed": roots 1.01 and 0.95 in
the first two; "spread": the combination (1, 1, -1, -1)/2 has root rho, a cointegrated system in
which no single series is stationary. "rotated": a system with independent innovations and root
rho in its first series is multiplied by a fixed orthogonal matrix, so every observed series
contains the affected component. All paths start at zero unless stated.

Usage: python3 joint_test_study.py     (output is also written to replication/output/)
"""
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python/src"))
from lagrank import joint_unit_root_test                                             # noqa: E402
from lagrank.joint import _bjoh, _bstandardize, _btrace, _components                 # noqa: E402

SEED, N, L, K, P, NSIM, LEVEL = 20261222, 4, 205, 3, 1, 199, 0.05
ROT = np.linalg.qr(np.random.default_rng(99).standard_normal((N, N)))[0]


def innovations(rng, kind, corr):
    C = np.linalg.cholesky((1 - corr) * np.eye(N) + corr * np.ones((N, N))).T
    if kind == "t3":            # elliptical Student t with 3 degrees of freedom: one scale per date
        e = rng.standard_normal((L, N)) @ C * np.sqrt(1.0 / rng.chisquare(3, size=(L, 1)))
    elif kind == "break":       # standard deviation doubles half way through
        e = rng.standard_normal((L, N)) @ C * np.where(np.arange(L)[:, None] < L // 2, 1.0, 2.0)
    elif kind == "garch":       # GARCH(1,1) in each series, correlated symmetric shocks
        z = rng.standard_normal((L + 200, N)) @ C
        e = np.empty_like(z)
        h = np.ones(N)
        for t in range(L + 200):
            e[t] = np.sqrt(h) * z[t]
            h = 0.05 + 0.10 * e[t] ** 2 + 0.85 * h
        e = e[200:]
    elif kind == "skew":        # centred exponential shocks: not symmetric
        e = (rng.exponential(size=(L, N)) - 1.0) @ C
    else:
        e = rng.standard_normal((L, N)) @ C
    return e


def make(rng, spec):
    kind, corr, mode, rho, extra = spec
    e = innovations(rng, kind, 0.0 if mode == "rotated" else corr)
    if extra.startswith("ar"):                      # serially dependent differences
        phi = float(extra[2:])
        for t in range(1, L):
            e[t] += phi * e[t - 1]
    A = np.eye(N)
    if mode in ("one", "rotated"):
        A[0, 0] = rho
    elif mode == "all":
        A *= rho
    elif mode == "mixed":
        A[0, 0], A[1, 1] = rho, 0.95
    elif mode == "spread":
        a = np.array([1.0, 1.0, -1.0, -1.0]) / 2
        A += (rho - 1) * np.outer(a, a)
    Y = np.zeros((L, N))
    if extra == "stationary start":
        Y[0, 0] = rng.standard_normal() / np.sqrt(1 - rho ** 2)
    for t in range(1, L):
        Y[t] = A @ Y[t - 1] + e[t]
    if extra.startswith("drift"):
        Y += float(extra[5:]) * np.arange(L)[:, None]
    return Y @ ROT.T if mode == "rotated" else Y


def pmax(comp):
    pct = np.column_stack([np.searchsorted(np.sort(c), c, side="right") for c in comp.T]) / comp.shape[0]
    M = pct.max(axis=1)
    return np.mean(M >= M[0] - 1e-12)


def cell(args):
    i, label, spec, reps = args
    rng = np.random.default_rng([SEED, i])
    hits = np.zeros(5)
    for rep in range(reps):
        Y = make(rng, spec)
        S = rng.choice(np.array([-1.0, 1.0]), size=(NSIM, L - 1))
        flips = np.vstack([np.ones((1, L - 1)), S])
        paths = np.concatenate([np.zeros((NSIM + 1, 1, N)), np.cumsum(flips[:, :, None] * np.diff(Y, axis=0)[None], axis=1)], axis=1)
        C = _components(paths, K, P, "direct", P)
        Ys = _bstandardize(paths)
        e, Tv = _bjoh(np.concatenate([Ys[:, K:], Ys[:, :-K]], axis=2), P)
        V = _btrace(Tv, e[:, N:])
        ps = [pmax(C[:, :3]), pmax(np.column_stack([V, C[:, 1:3]])), pmax(C[:, 1:3]), pmax(C[:, :1]), pmax(V[:, None])]
        if rep == 0:      # the study and the package function must agree
            for vec, pv in (("direct", ps[0]), ("stack", ps[1]), ("none", ps[2])):
                assert abs(joint_unit_root_test(Y, K, P, vector=vec, signs=S).pvalue - pv) < 1e-12
        hits += np.array(ps) <= LEVEL
    return label, hits / reps, reps


if __name__ == "__main__":
    g = "gauss"
    parts = [
        ("1. Nulls that satisfy the sign-flip assumption (size; nominal 5%)", 2000, [
            ("Gaussian, independent series", (g, 0.0, "null", 1.0, "")),
            ("Gaussian, correlation 0.5", (g, 0.5, "null", 1.0, "")),
            ("Gaussian, correlation 0.9", (g, 0.9, "null", 1.0, "")),
            ("Student t(3), correlation 0.5", ("t3", 0.5, "null", 1.0, "")),
            ("std. dev. doubles midway, corr 0.5", ("break", 0.5, "null", 1.0, "")),
            ("GARCH(1,1), correlation 0.5", ("garch", 0.5, "null", 1.0, ""))]),
        ("2. Unit roots in every series, assumption violated (rejection rate; not controlled)", 1000, [
            ("drift 0.1 per period", (g, 0.5, "null", 1.0, "drift0.1")),
            ("drift 0.3 per period", (g, 0.5, "null", 1.0, "drift0.3")),
            ("differences AR(1) +0.5", (g, 0.5, "null", 1.0, "ar0.5")),
            ("differences AR(1) -0.5", (g, 0.5, "null", 1.0, "ar-0.5")),
            ("skewed shocks (centred exponential)", ("skew", 0.5, "null", 1.0, ""))]),
        ("3. Alternatives, Gaussian, correlation 0.5 (power)", 1000, [
            ("one root 0.90", (g, 0.5, "one", 0.90, "")),
            ("one root 0.90, stationary start", (g, 0.5, "one", 0.90, "stationary start")),
            ("one root 1.01", (g, 0.5, "one", 1.01, "")),
            ("one root 1.02", (g, 0.5, "one", 1.02, "")),
            ("all roots 0.95", (g, 0.5, "all", 0.95, "")),
            ("all roots 1.01", (g, 0.5, "all", 1.01, "")),
            ("mixed: roots 1.01 and 0.95", (g, 0.5, "mixed", 1.01, "")),
            ("spread with root 0.80", (g, 0.5, "spread", 0.80, "")),
            ("spread with root 0.90", (g, 0.5, "spread", 0.90, "")),
            ("rotated: one root 0.90", (g, 0.0, "rotated", 0.90, "")),
            ("rotated: one root 1.01", (g, 0.0, "rotated", 1.01, ""))])]
    jobs, i = [], 0
    for _, reps, cells in parts:
        for label, spec in cells:
            jobs.append((i, label, spec, reps))
            i += 1
    with Pool(2) as pool:
        res = pool.map(cell, jobs, chunksize=1)
    lines = [f"Joint two-sided test: {N} series, {L} observations, k = {K}, p = {P}, {NSIM} sign flips, level {LEVEL:g}",
             "Rejection rates. Standard errors: at most 0.011 with 2000 paths, 0.016 with 1000; about 0.005 near 5% with 2000."]
    j = 0
    for title, reps, cells in parts:
        lines += ["", f"{title}  [{reps} paths per row]", f"{'design':40s}   J+S     V+S      S       J       V"]
        for _ in cells:
            label, r, _n = res[j]
            lines.append(f"{label:40s} " + "  ".join(f"{v:6.3f}" for v in r))
            j += 1
    text = "\n".join(lines)
    print(text)
    (root / "replication/output").mkdir(exist_ok=True)
    (root / "replication/output/joint_test_study.txt").write_text(text + "\n")
