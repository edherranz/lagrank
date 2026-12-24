"""Zivot-Andrews and fixed-date tests with a break under the null; run from a directory with the binary `s`
(existing_tests.c). 4000 samples a row; prints the table saved as output/existing_tests.txt."""
import subprocess
from multiprocessing.pool import ThreadPool

import numpy as np

D = ["1 0 0", "1 0 0.2", "1 0 1", "1 0 3", "1 10 0", "1 20 -20", "0.9 0 0", "0.9 0 1", "0.9 0 3", "0.9 20 -20"]


def run(a):
    T, d, seed = a
    out = subprocess.run(["./s", str(T), "4000", *d.split(), ".5", str(seed), "0"], capture_output=True, text=True, check=True).stdout
    return np.array(out.split(), dtype=float).reshape(-1, 6)


for t, T in enumerate((200, 1000)):
    res = ThreadPool(2).map(run, [(T, d, 101 + t * len(D) + i) for i, d in enumerate(D)])
    cv = np.quantile(res[0][:, :4], .05, axis=0)
    print("T", T)
    print("design(phi,level,slope) | ZAt(-4.42) ZAc(-5.08) known-date est-date[cv known] est-date[cv own]   (HBPZA: see hbpza.txt)")
    for d, a in zip(D, res):
        v = [(a[:, 0] < -4.42).mean(), (a[:, 1] < -5.08).mean(), (a[:, 2] < cv[2]).mean(), (a[:, 3] < cv[2]).mean(), (a[:, 3] < cv[3]).mean()]
        print(f"{d:12s}", *(f"{x:.3f}" for x in v), flush=True)
