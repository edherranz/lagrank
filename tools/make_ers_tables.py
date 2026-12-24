"""Build the null tables of the ERS and Dickey-Fuller statistics and write them for both packages.

Compiles tools/ers_tables.c (a plain C simulation; needs gcc), runs it, and rewrites
python/src/lagrank/_tables_ers.py and r/lagrank/R/tables_ers.R. It also writes a few simulated
paths with the statistics computed by the C program to python/tests/data/ers_paths.csv and
r/lagrank/inst/extdata/ers_paths.csv, so that the package tests can check that the Python and R
functions compute the same statistics as the program that made the tables.

Usage: python3 make_ers_tables.py
"""
import json
import pathlib
import subprocess
import tempfile

REPS, SEED = 200_000, 20261219
STATS = ["tau_none", "tau_const", "tau_trend", "dfgls_const", "dfgls_trend", "ptest_const", "ptest_trend"]


def main():
    here = pathlib.Path(__file__).resolve().parent
    root = here.parent
    with tempfile.TemporaryDirectory() as tmp:
        exe = pathlib.Path(tmp) / "ers_tables"
        subprocess.run(["gcc", "-O3", "-march=native", "-o", str(exe), str(here / "ers_tables.c"), "-lm"], check=True)
        out = json.loads(subprocess.run([str(exe), str(REPS), str(SEED)], check=True, capture_output=True, text=True).stdout)
        dump = subprocess.run([str(exe), "dump", "60", "6", "7"], check=True, capture_output=True, text=True).stdout
    probs, sizes, tabs = out["probs"], out["sizes"], out["tables"]
    note = (f"Null laws for Gaussian random walks without lagged differences: {REPS} replications per length, "
            f"seed {SEED} (tools/make_ers_tables.py, tools/ers_tables.c). Rows: series lengths; columns: probabilities.")
    fmt = lambda v: ", ".join(f"{x:.4f}" for x in v)
    py = [f'"""{note}"""', "import numpy as np", "", f"ERS_PROBS = np.array([{fmt(probs)}])",
          f"ERS_SIZES = ({', '.join(str(s) for s in sizes)})", "ERS_TABLES = {"]
    for st in STATS:
        py.append(f'    "{st}": [')
        py += [f"        [{fmt(tabs[f'{st}@{L}'])}]," for L in sizes]
        py.append("    ],")
    py += ["}", ""]
    (root / "python/src/lagrank/_tables_ers.py").write_text("\n".join(py))
    r = [f"# {note}", ".lagrank_ers_tables <- list(", f"  probs = c({fmt(probs)}),",
         f"  sizes = c({', '.join(str(s) for s in sizes)}),"]
    for i, st in enumerate(STATS):
        rows = ",\n    ".join(f"c({fmt(tabs[f'{st}@{L}'])})" for L in sizes)
        r.append(f"  {st} = rbind(\n    {rows})" + ("," if i < len(STATS) - 1 else ""))
    r += [")", ""]
    (root / "r/lagrank/R/tables_ers.R").write_text("\n".join(r))
    for target in ("python/tests/data/ers_paths.csv", "r/lagrank/inst/extdata/ers_paths.csv"):
        (root / target).write_text(dump)
    j = {p: i for i, p in enumerate(probs)}
    print("left-tail 1% / 5% / 10% and right-tail 5% / 1% points")
    for st in STATS:
        for L in sizes:
            v = tabs[f"{st}@{L}"]
            print(f"{st:12s} L={L:5d}: {v[j[0.01]]:7.2f} {v[j[0.05]]:7.2f} {v[j[0.1]]:7.2f}   |  {v[j[0.95]]:7.2f} {v[j[0.99]]:7.2f}")


if __name__ == "__main__":
    main()
