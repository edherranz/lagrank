"""Size of the calibrated ERS-lagged-series rule under Gaussian random walks, by length,
deterministic terms and lag choice.

For each cell, 6000 random walks are tested at the 5% level with right_share = 0.2, in two ways.
  tabulated : the package's tabulated p-values (pvalue="table"). The package refuses these below
              length 50; the row for length 25 is computed here from the same tables only to show
              why.
  simulated : both tail p-values taken from the null law of the two statistics at the same length
              and with the same settings (pvalue="simulate"), here estimated from 20000 further
              random walks rather than the default 2000.
Columns: rejection rate in the lower tail (ERS P-test), in the upper tail (signed lagged-series
root), and in total. The Bonferroni bound for the total is 5%; with simulated p-values each tail
has its nominal level (4% and 1%) up to simulation error.

Usage: python3 split_rule_size.py      (output is also written to replication/output/)
"""
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python/src"))
from lagrank.core import _standardize                                               # noqa: E402
from lagrank.hybrid import _cdf, _clip, _ers_stat, _signed, _upper_pvalue           # noqa: E402

SEED, LEVEL, W, K, P = 20261221, 0.05, 0.2, 3, 1
N_TEST, N_REF = 6000, 20000


def stats(rng, L, det, lags, n):
    out = np.empty((n, 3))
    for i in range(n):
        x = np.cumsum(rng.standard_normal(L))
        fixed, mx = (None, 4) if lags == "bic" else (lags, lags)
        e = _ers_stat(_standardize(x, det), "ptest", det, fixed, mx)[0]
        s = _signed(_standardize(x, det), K, P, det)
        out[i] = e, s["root"], s["nobs"]
    return out


def cell(args):
    i, L, det, lags = args
    test = stats(np.random.default_rng([SEED, i, 0]), L, det, lags, N_TEST)
    ref = stats(np.random.default_rng([SEED, i, 1]), L, det, lags, N_REF)
    pl_t = np.array([_clip(_cdf(v, f"ptest_{det}", L)) for v in test[:, 0]])
    pr_t = np.array([_upper_pvalue(v, det, int(n)) for v, n in test[:, 1:]])
    e, r = np.sort(ref[:, 0]), np.sort(ref[:, 1])
    pl_s = (1 + np.searchsorted(e, test[:, 0], side="right")) / (N_REF + 1)
    pr_s = (1 + N_REF - np.searchsorted(r, test[:, 1], side="left")) / (N_REF + 1)
    row = []
    for pl, pr in ((pl_t, pr_t), (pl_s, pr_s)):
        lo, up = pl <= (1 - W) * LEVEL, pr <= W * LEVEL
        row += [lo.mean(), up.mean(), (lo | up).mean()]
    return L, det, lags, row


if __name__ == "__main__":
    cells = [(L, det, lags) for det in ("const", "trend") for lags in (0, "bic") for L in (25, 50, 100, 200)]
    with Pool(2) as pool:
        res = pool.map(cell, [(i, *c) for i, c in enumerate(cells)])
    lines = [f"Calibrated split rule under Gaussian random walks: rejection rates at the 5% level, right_share = {W}",
             f"{N_TEST} series per cell (standard error about {np.sqrt(0.05 * 0.95 / N_TEST):.3f} for the total), k = {K}, p = {P}",
             "                          tabulated p-values          simulated p-values",
             "det    lags  length     lower   upper   total       lower   upper   total"]
    for L, det, lags, r in res:
        note = "   (tabulated: refused by the package)" if L < 50 else ("   (tabulated: warning)" if L < 100 else "")
        lines.append(f"{det:6s} {str(lags):4s} {L:6d}     {r[0]:.3f}   {r[1]:.3f}   {r[2]:.3f}       {r[3]:.3f}   {r[4]:.3f}   {r[5]:.3f}{note}")
    text = "\n".join(lines)
    print(text)
    (root / "replication/output").mkdir(exist_ok=True)
    (root / "replication/output/split_rule_size.txt").write_text(text + "\n")
