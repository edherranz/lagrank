"""Write the LaTeX tables of the guide and the two theory notes from saved simulation output.

Reads replication/output/*.txt (written by replication/run_all.sh) and the package tables, and
writes docs/tables/*.tex, which the documents \\input. No number in those tables is typed by hand.

Usage: python3 tools/guide_tables.py
"""
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/src"))
from lagrank import critical_values                                  # noqa: E402
from lagrank.hybrid import _cdf, _row                                # noqa: E402
from lagrank import _tables_ers as E                                 # noqa: E402

OUT = ROOT / "replication/output"
TAB = ROOT / "docs/tables"
NUM = r"[-+]?\d+\.\d+(?:e[-+]?\d+)?"
# MacKinnon (2010), asymptotic 5% points of the Dickey-Fuller t-ratio (one common trend)
MACKINNON_5 = {"none": -1.94100, "const": -2.86154, "trend": -3.41049}


def lines(name):
    path = OUT / name
    if not path.exists():
        print(f"  missing {name}: table skipped")
        return None
    return path.read_text().splitlines()


def table(spec, head, rows, name, pre=""):
    body = "\n".join(rows)
    text = ("\\begin{center}\\small" + pre + "\n\\begin{tabular}{" + spec + "}\n\\toprule\n" + head + "\n\\midrule\n" + body
            + "\n\\bottomrule\n\\end{tabular}\n\\end{center}\n")
    TAB.mkdir(exist_ok=True)
    (TAB / name).write_text(text)
    print(f"  wrote {name} ({len(rows)} rows)")


def signs(label):
    """Typeset the signs of coefficients in a row label."""
    return re.sub(r" ([-+])(\d+\.\d+)", r" $\1\2$", label)


def f2(x):
    return f"{float(x):.2f}"


def f3(x):
    return f"{float(x):.3f}"


def critical():
    rows = []
    names = {"none": "none", "const": "constant", "trend": "constant and trend"}
    for det in ("none", "const", "trend"):
        cv = critical_values(1, det)
        c = MACKINNON_5[det]
        up = 1.0 - _cdf(-c, f"tau_{det}", 2000)
        up_txt = f"{up:.3f}" if up >= 0.0015 else "$<0.001$"
        rows.append(f"{names[det]} & {cv[0.10]:.2f} & {cv[0.05]:.2f} & {cv[0.01]:.2f} & ${-c:.2f}^2\\approx{c * c:.2f}$ & {up_txt}\\\\")
    table("lccccc", " & \\multicolumn{3}{c}{quantiles of $\\tau^2$ (package)} & squared one-sided & $\\mathrm{P}(\\tau>c)$\\\\\n"
          "Deterministic terms & 10\\% & 5\\% & 1\\% & 5\\% value $c^2$ & at that $c$\\\\", rows, "critical_values.tex")


def null_table():
    L = lines("table_null.txt")
    if L is None:
        return
    cv = re.search(NUM, L[0]).group()
    rows = []
    for ln in L[2:]:
        v = ln.split()
        if len(v) == 9:
            rows.append(f"{v[0]} & {v[1]} & {v[2]} & {v[3]} & {v[4]} & {v[5]} & {v[6]} & {float(v[7]):.3f}\\\\")
    table("rrrccccc", f"$k$ & $p$ & length & 90\\% & 95\\% & 99\\% & $\\mathrm{{P}}(\\mathrm{{LR}}>{cv})$ & mean $\\lambda_1$\\\\",
          rows, "null_table.tex")


def vector_equiv():
    L = lines("idea_tests_1.txt")
    if L is None:
        return
    rows, label = [], {"r=0": "Two random walks ($r=0$)", "r=1": "Cointegrated pair ($r=1$)"}
    for ln in L:
        m = re.match(rf"(r=\d)\s+1\s+(\d+)\s+{NUM}, {NUM}\s+({NUM})/({NUM})/({NUM})\s+({NUM})/({NUM})/({NUM})\s+({NUM})\s+({NUM})", ln)
        if m:
            g = m.groups()
            first = label[g[0]] if g[1] == "200" else ""
            rows.append(f"{first} & {g[1]} & {g[3]} & {g[6]} & {g[8]} & {f2(g[9])}\\\\")
    table("lrcccc", "System & $T$ & stacked 5\\% & original 5\\% & correlation & median $|\\text{gap}|$\\\\", rows, "vector_equiv.tex")


def ers_power():
    L = lines("ers_lagged_power_A.txt")
    if L is None:
        return
    lab = {"c = -20": "$c=-20$ ($\\rho=0.90$)", "c = -10": "$c=-10$ ($\\rho=0.95$)", "c = -5": "$c=-5$ ($\\rho=0.975$)",
           "c = +0": "$c=0$ (unit root)", "c = +1": "$c=1$ ($\\rho=1.005$)", "c = +2": "$c=2$ ($\\rho=1.01$)",
           "c = +4": "$c=4$ ($\\rho=1.02$)", "c = +6": "$c=6$ ($\\rho=1.03$)",
           "c = 0, differences AR(1) +0.5": "$c=0$, differences AR(1) $+0.5$",
           "c = 0, differences AR(1) -0.5": "$c=0$, differences AR(1) $-0.5$",
           "trend: c = -20, drift 0.3": "$c=-20$", "trend: c = 0, drift 0.3": "$c=0$", "trend: c = +4, drift 0.3": "$c=4$",
           "const used, c = 0, drift 0.3": "$c=0$"}
    rows = []
    for ln in L[2:]:
        name = ln[:32].strip()
        v = re.findall(r"\d\.\d{3}", ln[32:])
        if len(v) != 9:
            continue
        key = next((k for k in sorted(lab, key=len, reverse=True) if name.startswith(k)), None)
        if name.startswith("c = 0, diff") and not rows[-1].startswith("\\midrule") and "AR(1)" not in rows[-1]:
            rows.append("\\midrule")
        if name.startswith("trend: c = -20"):
            rows.append("\\midrule\n\\multicolumn{9}{l}{\\emph{Random walk with drift 0.3, tested with} \\texttt{det = \"trend\"}}\\\\")
        if name.startswith("const used"):
            rows.append("\\midrule\n\\multicolumn{9}{l}{\\emph{The same drift tested with} \\texttt{det = \"const\"} \\emph{(not valid)}}\\\\")
        rows.append(f"{lab[key]} & " + " & ".join(f3(x) for x in v[:8]) + "\\\\")
    table("lcccccccc", " & lagged- & ERS & thesis & \\multicolumn{3}{c}{calibrated rule} & ADF, & ERS 4\\% or\\\\\n"
          "Case & series & P-test & rule & lower & upper & total & right 1\\% & ADF 1\\%\\\\", rows, "ers_power.tex",
          pre="\\setlength{\\tabcolsep}{4.5pt}")
    same = [float(re.findall(r"\d\.\d{3}", ln[32:])[8]) for ln in L[2:] if len(re.findall(r"\d\.\d{3}", ln[32:])) == 9]
    (TAB / "ers_power_agreement.tex").write_text(f"{min(same):.3f}%\n")


def thesis_212():
    L = lines("thesis_exact.txt")
    if L is None:
        return
    printed = {("1.010", 1): "0.0040", ("0.950", 0): "0.0080"}
    rows = []
    for ln in L:
        if "ROW212" not in ln:
            continue
        phi, *v = ln.split()[1:]
        rows.append(phi + " & " + " & ".join(x + ("$^{\\ast}$" if (phi, c) in printed else "") for c, x in enumerate(v)) + "\\\\")
    text = ("\\begin{center}\\small\n\\begin{tabular}{rlllll}\n\\toprule\n"
            "$\\phi_1$ & ADF & lagged-series & ERS P-test & ERS DF-GLS & Algorithm 1\\\\\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n\\end{center}\n\\noindent ($^{\\ast}$ printed in the thesis as "
            + " and ".join(printed.values()) + ".)\\par\\smallskip\n")
    (TAB / "thesis_212.tex").write_text(text)
    print(f"  wrote thesis_212.tex ({len(rows)} rows)")


def split_size():
    L = lines("split_rule_size.txt")
    if L is None:
        return
    rows, prev = [], None
    for ln in L[4:]:
        v = ln.split()
        if len(v) < 9:
            continue
        key = (v[0], v[1])
        if prev is not None and key != prev:
            rows.append("\\midrule")
        first = f"{'constant' if v[0] == 'const' else 'trend'}, {'no lags' if v[1] == '0' else 'lags by BIC'}" if key != prev else ""
        prev = key
        note = "$^{\\ast}$" if int(v[2]) < 50 else ("$^{\\dagger}$" if int(v[2]) < 100 or (v[0] == "trend" and int(v[2]) < 200) else "")
        rows.append(f"{first} & {v[2]}{note} & " + " & ".join(v[3:9]) + "\\\\")
    table("llcccccc", " & & \\multicolumn{3}{c}{tabulated p-values} & \\multicolumn{3}{c}{simulated p-values}\\\\\n"
          "Setting & length & lower & upper & total & lower & upper & total\\\\", rows, "split_size.tex")


def partners():
    L = lines("idea_tests_4.txt")
    if L is None:
        return
    names = {"lag 3": "lag 3", "MA3": "moving average 3", "MA10": "moving average 10"}
    got = {}
    for ln in L:
        m = re.match(rf"(lag 3|MA3|MA10)\s+(\d)\s+(\d+)\s+{NUM}\s+{NUM}/({NUM})/{NUM}\s+{NUM}/({NUM})/{NUM}\s+({NUM})", ln)
        if m:
            got[(m.group(1), m.group(2), m.group(3))] = m.groups()[3:]
    rows = []
    for nm in names:
        for p in ("0", "1"):
            if (nm, p, "200") in got and (nm, p, "800") in got:
                a, b = got[(nm, p, "200")], got[(nm, p, "800")]
                rows.append(f"{names[nm]} & {p} & {a[0]} & {a[1]} & {f2(a[2])} & {b[0]} & {b[1]} & {f2(b[2])}\\\\")
    table("lrcccccc", " & & \\multicolumn{3}{c}{$T=200$} & \\multicolumn{3}{c}{$T=800$}\\\\\n"
          "Partner & $p$ & 5\\% point & $\\tau^2$ 5\\% point & gap & 5\\% point & $\\tau^2$ 5\\% point & gap\\\\", rows, "partners.tex")


def first_eig():
    L = lines("idea_tests_2.txt")
    if L is None:
        return
    names = {"gauss": "i.i.d.\\ Gaussian", "t5": "i.i.d.\\ Student $t_5$", "exp": "i.i.d.\\ exponential", "garch": "GARCH(1,1)",
             "ar-0.3": "autoregressive, $-0.3$", "ar-0.1": "autoregressive, $-0.1$", "ar0.1": "autoregressive, $+0.1$",
             "ar0.3": "autoregressive, $+0.3$"}
    got, T = {}, None
    for ln in L:
        m = re.match(r"T = (\d+)", ln)
        if m:
            T = m.group(1)
        v = ln.split()
        if T and v and v[0] in names and len(v) >= 11:
            got[(v[0], T)] = v      # name, lam p0, lam p1, LB, VR, |, LR p0, LR p1, |, mean p0, mean p1
    rows = []
    for nm in names:
        if (nm, "200") in got and (nm, "800") in got:
            a, b = got[(nm, "200")], got[(nm, "800")]
            rows.append(f"{names[nm]} & {f2(a[2])} & {f2(a[3])} & {f2(a[4])} & {a[7]} & {f2(b[2])} & {f2(b[3])} & {f2(b[4])} & {b[7]}\\\\")
    table("lcccccccc", " & \\multicolumn{4}{c}{$T=200$} & \\multicolumn{4}{c}{$T=800$}\\\\\n"
          "Increments & $\\lambda_1$ & Ljung--Box & var.\\ ratio & LR & $\\lambda_1$ & Ljung--Box & var.\\ ratio & LR\\\\", rows, "first_eig.tex")


def rolling():
    L = lines("idea_tests_3.txt")
    if L is None:
        return
    got = {}
    for ln in L:
        m = re.match(r"(explosive|stationary)\s+rho=(\d\.\d+) len=\s*(\d+)\s+(lagged LR|DF)\S*.*?\s(\d\.\d{3})\s+(\d+)\s+(\d\.\d{3})\s*$", ln)
        if m:
            got.setdefault((m.group(1), m.group(2), m.group(3)), {})[m.group(4)] = m.groups()[4:]
    rows = []
    for (kind, rho, ln_), d in got.items():
        if "lagged LR" in d and "DF" in d:
            a, b = d["lagged LR"], d["DF"]
            rows.append(f"root {rho}, {ln_} periods & {f2(a[0])} & {a[1]} & {f2(a[2])} & {f2(b[0])} & {b[1]} & {f2(b[2])}\\\\")
    table("lcccccc", " & \\multicolumn{3}{c}{lagged-series, by tail} & \\multicolumn{3}{c}{one-sided Dickey--Fuller}\\\\\n"
          "Episode from $t=200$ & detected & delay & early flag & detected & delay & early flag\\\\", rows, "rolling.tex")


def serial():
    L = lines("serial_dependence.txt")
    if L is None:
        return
    names = {"iid": "independent", "AR(1) +0.5": "AR(1), $+0.5$", "AR(1) -0.5": "AR(1), $-0.5$", "AR(4) 0.3": "AR(4), $0.3$ at lag 4",
             "MA(1) -0.5": "MA(1), $-0.5$", "MA(1) -0.8": "MA(1), $-0.8$", "MA(1) +0.8": "MA(1), $+0.8$",
             "seasonal 4": "seasonal walk, period 4", "seasonal 12": "seasonal walk, period 12"}
    got = {}
    for ln in L[3:]:
        name = ln[:14].strip()
        v = ln[14:].split()
        if name in names and len(v) == 4:
            got[(name, v[0])] = v[1:]
    rows = []
    for nm in names:
        if (nm, "200") in got and (nm, "1000") in got:
            rows.append(f"{names[nm]} & " + " & ".join(got[(nm, "200")]) + " & " + " & ".join(got[(nm, "1000")]) + "\\\\")
    table("lcccccc", " & \\multicolumn{3}{c}{length 200, $(k,p)=$} & \\multicolumn{3}{c}{length 1000, $(k,p)=$}\\\\\n"
          "Differences of the series & $(3,1)$ & $(3,2)$ & $(7,6)$ & $(3,1)$ & $(3,2)$ & $(7,6)$\\\\",
          rows, "serial.tex")


def short_size():
    L = lines("short_series_size.txt")
    if L is None:
        return
    got, lens = {}, []
    for ln in L[2:]:
        v = ln.split()
        if len(v) == 4:
            got[(v[0], v[1])] = v[2:]
            if v[1] not in lens:
                lens.append(v[1])
    rows = [f"{n} & " + " & ".join(got[(d, n)][0] for d in ("none", "const", "trend")) + " & "
            + " & ".join(got[(d, n)][1] for d in ("none", "const", "trend")) + "\\\\" for n in lens]
    table("rcccccc", " & \\multicolumn{3}{c}{nominal 5\\%} & \\multicolumn{3}{c}{nominal 1\\%}\\\\\n"
          "Length & none & constant & trend & none & constant & trend\\\\", rows, "short_size.tex")


def joint():
    L = lines("joint_test_study.txt")
    if L is None:
        return
    rows = []
    for ln in L[2:]:
        if re.match(r"\d\. ", ln):
            if rows:
                rows.append("\\midrule")
            title = re.sub(r"\s+\[.*\]$", "", ln)
            rows.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title[3:].replace('%', chr(92) + '%')}}}}}\\\\")
            continue
        v = re.findall(r"\d\.\d{3}", ln[40:])
        if len(v) == 5:
            rows.append(f"{signs(ln[:40].strip().replace('%', chr(92) + '%'))} & " + " & ".join(v) + "\\\\")
    table("lccccc", "Design & J+S & V+S & S & J & V\\\\", rows, "joint.tex")


def joint_lags():
    L = lines("joint_test_lags.txt")
    if L is None:
        return
    rows = []
    for ln in L[3:]:
        v = re.findall(r"\d\.\d{3}", ln[34:])
        if len(v) == 4:
            if ln.startswith("one root 0.90"):
                rows.append("\\midrule")
            rows.append(f"{signs(ln[:34].strip().replace('null: ', 'unit roots, '))} & " + " & ".join(v) + "\\\\")
    table("lcccc", " & \\multicolumn{3}{c}{direct statistic, lagged differences} & lag stack\\\\\n"
          "Design & 0 & 1 (default) & 2 & ($k=3$, $p=1$)\\\\", rows, "joint_lags.tex")


def _part(L, number):
    """Lines of one numbered part of joint_options_study.txt, header line excluded."""
    out, inside = [], False
    for ln in L:
        if re.match(r"\d\. ", ln):
            inside = ln.startswith(f"{number}. ")
            continue
        if inside and ln.strip() and not ln.startswith("design"):
            out.append(ln)
    return out


def _label(text):
    return signs(text.strip().replace("%", chr(92) + "%"))


def joint_options():
    L = lines("joint_options_study.txt")
    if L is None:
        return
    rows, last = [], ""
    key = lambda ln: (0 if ln.startswith("null:") else 1 if ln.startswith("alternative:") else 2)
    for ln in sorted(_part(L, 2), key=lambda ln: (key(ln), ln[:44]) if key(ln) == 0 else (key(ln), "")):
        v = ln[44:].split()
        if len(v) == 3:
            if rows and key(ln) != last:
                rows.append("\\midrule")
            last = key(ln)
            rows.append(f"{_label(ln[:44])} & {v[0]} & {v[1]} & {float(v[0]) / (1 - float(v[1])):.3f} & {v[2]}\\\\")
    table("lcccr", "Design & rejected & inconclusive & rejected if decided & samples\\\\", rows, "joint_rank.tex")
    rows = []
    for ln in _part(L, 4):
        v = ln[26:].split()
        if len(v) == 5:
            rows.append(f"{_label(ln[:26])} & " + " & ".join(v[:4]) + "\\\\")
    table("lcccc", " & equal & system & upper tail & lower tail\\\\\nDesign & weights & statistic only & only & only\\\\", rows,
          "joint_weights.tex")
    one = []
    for ln in _part(L, 1):
        v = ln[38:].split()
        if len(v) == 4:
            one.append(abs(float(v[0]) - float(v[1])))
    (TAB / "joint_null1_maxdiff.tex").write_text(f"{max(one):.3f}%\n")


def joint_series():
    L = lines("joint_series_study.txt")
    if L is None:
        return
    rows = []
    for ln in L[4:]:
        tok = ln.split()
        if len(tok) > 7:
            v, label = tok[-7:], " ".join(tok[:-7])
            if label.startswith("series 1 has root 0.80"):
                rows.append("\\midrule")
            rows.append(f"{_label(label)} & " + " & ".join(v[:6]) + "\\\\")
    table("lcccccc", " & \\multicolumn{2}{c}{test rejects} & \\multicolumn{2}{c}{affected series flagged}"
          " & \\multicolumn{2}{c}{a random walk flagged}\\\\\n"
          "Design & joint & upper only & paths & table & paths & table\\\\", rows, "joint_series.tex", pre="\\setlength{\\tabcolsep}{4pt}")


def joint_null_lags():
    L = lines("joint_null_lags_study.txt")
    if L is None:
        return
    rows = []
    for ln in L[4:]:
        v = ln[36:].split()
        if len(v) == 7:
            if ln.startswith("alternative: one root 0.90"):
                rows.append("\\midrule")
            rows.append(f"{_label(ln[:36])} & " + " & ".join(v[:5]) + "\\\\")
    table("lccccc", " & \\multicolumn{3}{c}{statistics with 1 lagged difference} & \\multicolumn{2}{c}{with 4 ($k=5$)}\\\\\n"
          "Design & sign flips & null model, 4 & null model, 8 & sign flips & null model, 4\\\\", rows, "joint_null_lags.tex")


def _breaks_file(name):
    f = pathlib.Path(__file__).resolve().parents[1] / "replication/breaks/output" / name
    return f.read_text().splitlines()


def break_tables():
    study = {}
    for ln in _breaks_file("break_test_study.txt"):
        m = re.match(r"  T=\s*(\d+) (\S+)\s+root\s+(\S+) level\s+(\S+) slope\s+(\S+) at\s+(\S+) (.*)\| (\S+)", ln)
        if m:
            T, kind, phi, lev, sl, lam, kw, r = m.groups()
            # the first row with a key is the single series; the three-series rows come later
            study.setdefault((int(T), kind, float(phi), float(lev), float(sl), float(lam), kw.strip()), float(r))
    get = lambda rule, *k, extra="": study[(*k, "{'lags': '" + rule + "'" + extra + "}")]
    hb = {}
    for ln in _breaks_file("hbpza.txt")[1:]:
        k, r, _ = ln.split("|")
        T, _, phi, lev, sl, lam = (float(v) for v in k.split())
        hb[(int(T), phi, lev, sl, lam)] = float(r)
    za, ls, T = {}, {}, 0
    for ln in _breaks_file("existing_tests.txt"):
        v = ln.split()
        if ln.startswith("T "): T = int(v[1])
        elif v and v[0] in ("1", "0.9"): za[(T, float(v[0]), float(v[1]), float(v[2]))] = float(v[4])
    for ln in _breaks_file("lee_strazicich.txt"):
        m = re.match(r"\((\S+), (\S+), (\S+)\) \[\s*(\S+)\s+([\d.]+)\s*\]", ln)
        if ln.startswith("T="): T = int(re.match(r"T=(\d+)", ln).group(1))
        elif m: ls[(T, *(float(m.group(i)) for i in (1, 2, 3)))] = float(m.group(5))
    f, rows = (lambda v: f"{v:.3f}"), []
    for phi in (1.0, 0.9):
        if rows: rows.append("\\midrule")
        for lev, sl, name in ((0, 0, "none"), (0, .2, "slope 0.2"), (0, 1, "slope 1"), (0, 3, "slope 3"), (10, 0, "level 10")):
            z = za.get((200, phi, lev, sl))
            rows.append(" & ".join([f"{phi:g}", name, f(z) if z is not None and phi == 1 else "--", f(hb[(200, phi, lev, sl, .5)]) if (200, phi, lev, sl, .5) in hb else "--",
                                    f(ls[(200, phi, lev, sl)]) if (200, phi, lev, sl) in ls else "--", f(get("aic", 200, "iid", phi, lev, sl, .5)),
                                    f(get("bic", 200, "iid", phi, lev, sl, .5))]) + "\\\\")
    table("clccccc", "Root & Break & ZA & HBPZA & LS & \\texttt{break\\_test} & with BIC\\\\", rows, "breaks_main.tex")
    rows = []
    for kind, name in (("ar0.5", "AR(1), $0.5$"), ("ar-0.5", "AR(1), $-0.5$"), ("ma0.5", "MA(1), $0.5$"), ("ma-0.5", "MA(1), $-0.5$"), ("ma-0.8", "MA(1), $-0.8$"),
                       ("garch", "GARCH(1,1)"), ("var3", "std.\\ deviation $\\times3$ at $0.3T$"), ("t3", "Student $t(3)$"), ("skew", "centred exponential")):
        rows.append(name + " & " + " & ".join(f(get(q, 200, kind, 1., 0., sl, .5)) for q in ("aic", "bic") for sl in (0., 1.)) + "\\\\")
    table("lcccc", " & \\multicolumn{2}{c}{AIC (default)} & \\multicolumn{2}{c}{BIC}\\\\\nShocks & no break & slope 1 & no break & slope 1\\\\", rows, "breaks_shocks.tex")
    size = [v for k, v in study.items() if k[1] == "iid" and k[2] == 1 and k[6] == "{'lags': 'aic'}" and len(k[6]) < 20]
    print("  aic size range, independent shocks:", min(size), max(size), len(size))


if __name__ == "__main__":
    for fn in (break_tables, critical, null_table, vector_equiv, ers_power, thesis_212, split_size, partners, first_eig, rolling, serial,
               short_size, joint, joint_lags, joint_options, joint_null_lags, joint_series):
        fn()
