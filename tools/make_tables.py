"""Simulate the limit laws used for asymptotic critical values and p-values, and write them for
both packages.

Law for m common trends: tr{ (int F dW')' (int F F')^{-1} (int F dW') }, W an m-dimensional
Brownian motion and F = W corrected for the deterministic terms (none: F = W; const: demeaned;
trend: demeaned and detrended). For m = 1 this is the law of the squared Dickey-Fuller t-ratio.

The simulation is tools/limit_tables.c (plain C; needs gcc). Every path is drawn on a grid of
4000 steps and the statistic is also computed on every fourth point of the same path (1000
steps). A grid of N steps gives quantiles that differ from the limit by a term proportional to
1/N, so the tabulated quantile is  q(4000) + [q(4000) - q(1000)] / 3  (Richardson extrapolation).
The script prints the size of that correction, and for m = 1 a comparison with the squares of
the asymptotic one-sided Dickey-Fuller critical values of MacKinnon (2010); those squares are
lower bounds for the quantiles of the squared law, with near equality when a constant or trend
is fitted.

Usage: python3 make_tables.py   (seeded; rewrites python/src/lagrank/_tables.py and r/lagrank/R/tables.R)
"""
import json
import pathlib
import subprocess
import tempfile
from multiprocessing.pool import ThreadPool

import numpy as np

SEED = 20261220
REPS = {1: 2_000_000, 2: 500_000, 3: 500_000, 4: 500_000, 5: 500_000, 6: 500_000}
ORDER = [f"const_{m}" for m in range(1, 7)] + ["none_1", "trend_1"]
# MacKinnon (2010, Queen's Economics Department Working Paper 1227), Table 1, N = 1, asymptotic
# coefficients for the 1%, 5% and 10% points of the Dickey-Fuller t-ratio.
MACKINNON = {"none_1": (-2.56574, -1.94100, -1.61682), "const_1": (-3.43035, -2.86154, -2.56677),
             "trend_1": (-3.95877, -3.41049, -3.12705)}


def main():
    here = pathlib.Path(__file__).resolve().parent
    root = here.parent
    with tempfile.TemporaryDirectory() as tmp:
        exe = pathlib.Path(tmp) / "limit_tables"
        subprocess.run(["gcc", "-O3", "-march=native", "-o", str(exe), str(here / "limit_tables.c"), "-lm"], check=True)
        run = lambda m: json.loads(subprocess.run([str(exe), str(m), str(REPS[m]), str(SEED + m)], check=True,
                                                  capture_output=True, text=True).stdout)
        with ThreadPool(2) as pool:
            outs = pool.map(run, sorted(REPS, reverse=True))
    probs, raw = None, {}
    for o in outs:
        probs = np.array(o["probs"])
        raw.update({k: np.array(v) for k, v in o["tables"].items()})
    tables, shift = {}, {}
    for key in ORDER:
        coarse, fine = raw[f"{key}@1000"], raw[f"{key}@4000"]
        tables[key] = fine + (fine - coarse) / 3.0
        shift[key] = fine - coarse
    note = ("Limit laws simulated by tools/limit_tables.c (tools/make_tables.py): "
            f"{REPS[1]} replications for one common trend, {REPS[2]} for two to six, grids of 1000 and 4000 steps "
            f"extrapolated to the limit, seeds {SEED}+m. Keys are <deterministic terms>_<number of common trends>.")
    fmt = lambda v: ", ".join(f"{x:.4f}" for x in v)
    py = [f'"""{note}"""', "import numpy as np", "", f"PROBS = np.array([{fmt(probs)}])", "TABLES = {"]
    py += [f'    "{k}": [{fmt(tables[k])}],' for k in ORDER] + ["}", ""]
    (root / "python/src/lagrank/_tables.py").write_text("\n".join(py))
    r = [f"# {note}", ".lagrank_tables <- list(", f"  probs = c({fmt(probs)}),"]
    r += [f"  {k} = c({fmt(tables[k])})" + ("," if i < len(ORDER) - 1 else "") for i, k in enumerate(ORDER)]
    r += [")", ""]
    (root / "r/lagrank/R/tables.R").write_text("\n".join(r))
    q = lambda v, a: float(np.interp(a, probs, v))
    lines = ["law        90% / 95% / 99% (tabulated)      4000 steps minus 1000 steps at the same points"]
    for k in ORDER:
        lines.append(f"{k:9s}  " + " / ".join(f"{q(tables[k], a):7.3f}" for a in (0.90, 0.95, 0.99))
                     + "        " + " / ".join(f"{q(shift[k], a):+6.3f}" for a in (0.90, 0.95, 0.99)))
    lines.append("")
    lines.append("one common trend: tabulated quantile of the squared law, and square of MacKinnon's one-sided value")
    for k, mk in MACKINNON.items():
        lines.append(f"{k:9s}  " + "   ".join(f"{round(100 * (1 - a))}%: {q(tables[k], a):6.3f} vs {c * c:6.3f}"
                                             for a, c in zip((0.99, 0.95, 0.90), mk)))
    text = "\n".join(lines)
    print(text)
    (root / "tools/make_tables_output.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
