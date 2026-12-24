"""Write the fixed series and reference results shared by the Python and R test suites."""
import pathlib, sys
import numpy as np
root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python/src"))
import warnings
from lagrank import (alternating_root_test, ers_lagged_test, ers_test, joint_unit_root_test, lagged_series_test,
                     ma_weights, partner_test, rolling_lagged_test, signed_root, stacked_rank_test)
warnings.simplefilter("ignore")

rng = np.random.default_rng(424242)
L = 240
e = rng.standard_normal((L, 4))
rw = np.cumsum(e[:, 0])
ar = np.zeros(L); ex = np.zeros(L)
for t in range(1, L):
    ar[t] = 0.8 * ar[t - 1] + e[t, 1]
    ex[t] = 1.03 * ex[t - 1] + e[t, 2]
rw2 = rw + 0.5 * np.cumsum(e[:, 3]) + np.sin(np.arange(L) / 7.0)
e2 = rng.standard_normal((L, 2))
alt = np.zeros(L); u = np.zeros(L)
for t in range(1, L):
    alt[t] = -alt[t - 1] + e2[t, 0]
    u[t] = 0.5 * u[t - 1] + e2[t, 1]
rwar = np.cumsum(u)
S = np.column_stack([rw, ar, ex, rw2, alt, rwar])
names = ["rw", "ar", "ex", "rw2", "alt", "rwar"]
hdr = ",".join(names)
rows = ["series,k,p,det,statistic,lambda1,lambda2,tau,pvalue"]
for j, nm in enumerate(names[:4]):
    for k, p, det in ((3, 1, "const"), (3, 0, "const"), (3, 2, "const"), (2, 1, "const"), (5, 2, "const"),
                      (3, 1, "none"), (3, 1, "trend"), (1, 0, "const")):
        r = lagged_series_test(S[:, j], k=k, p=p, det=det)
        rows.append(f"{nm},{k},{p},{det},{r.statistic:.12g},{r.eigenvalues[0]:.12g},{r.eigenvalues[1]:.12g},{r.tau:.12g},{r.pvalue:.6g}")
st = ["k,p,r,statistic"]
for k, p in ((3, 1), (3, 2), (2, 0)):
    res = stacked_rank_test(S[:, [0, 3]], k=k, p=p)
    st += [f"{k},{p},{row['r']},{row['statistic']:.12g}" for row in res.table]
xt = ["what,series,arg,p,value"]
for nm in ("rw", "ar", "ex"):
    x = S[:, names.index(nm)]
    for m, p in ((3, 0), (3, 1), (10, 1)):
        xt.append(f"ma,{nm},{m},{p},{partner_test(x, ma_weights(m), p=p).statistic:.12g}")
    xt.append(f"custom,{nm},0,1,{partner_test(x, [0.5, 0.2, 0.3], p=1).statistic:.12g}")
xt.append(f"alternating,alt,0,1,{alternating_root_test(S[:, 4]).statistic:.12g}")
rr = rolling_lagged_test(S[:, 2], window=80, step=20)
xt += [f"roll_sup_upper,ex,80,1,{rr.sup_upper:.12g}", f"roll_sup_lower,ex,80,1,{rr.sup_lower:.12g}",
       f"roll_nwin,ex,80,1,{rr.end.size}"]
hy = ["what,series,a,b,c,d,v1,v2,v3,v4"]
for nm in ("rw", "ar", "ex", "rw2", "rwar"):
    x = S[:, names.index(nm)]
    for ty in ("ptest", "dfgls"):
        for det in ("const", "trend"):
            for lags, mx in (("bic", 4), (0, 4), (2, 4)):
                r = ers_test(x, ty, det, lags, mx)
                hy.append(f"ers,{nm},{ty},{det},{lags},{mx},{r.statistic:.12g},{r.lags},{r.pvalue:.8g},0")
    for k, p, det in ((3, 1, "const"), (3, 2, "const"), (2, 0, "trend"), (5, 2, "const"), (3, 1, "none")):
        r = signed_root(x, k, p, det)
        hy.append(f"root,{nm},{k},{p},{det},0,{r['statistic']:.12g},{r['adf_t']:.12g},{r['root']:.12g},{r['nobs']}")
    for rule, det, dl, ers in (("calibrated", "const", "const", "ptest"), ("calibrated", "trend", "trend", "dfgls"),
                               ("thesis", "trend", "const", "ptest"), ("thesis", "const", "const", "dfgls")):
        r = ers_lagged_test(x, det=det, det_lagged=dl, ers=ers, rule=rule)
        pv = "NA" if rule == "thesis" else f"{r.pvalue:.8g}"
        hy.append(f"combined,{nm},{rule},{det},{dl},{ers},{pv},{r.pvalue_left:.8g},{r.pvalue_right:.8g},{int(r.unit_root)}")
# joint test: three unit-root series, fixed sign flips so that R and Python use the same replicates
YJ = S[:, [names.index(v) for v in ("rw", "rw2", "rwar")]]
SG = np.random.default_rng(777).choice(np.array([-1, 1]), size=(39, L - 1))
jt = ["vector,pvalue,stat_vector,stat_upper,stat_lower,p_vector,p_upper,p_lower,series_upper,series_lower"]
for vec in ("direct", "stack", "none"):
    r = joint_unit_root_test(YJ, vector=vec, signs=SG)
    jt.append(f"{vec},{r.pvalue:.12g},{r.statistics['vector']:.12g},{r.statistics['upper']:.12g},{r.statistics['lower']:.12g},"
              f"{r.component_pvalues['vector']:.12g},{r.component_pvalues['upper']:.12g},{r.component_pvalues['lower']:.12g},"
              f"{r.series_upper + 1},{r.series_lower + 1}")
# options of the joint test: weights, a null model with lagged differences, a null of positive rank.
# YC is cointegrated: its second series is the random walk plus the stationary series.
YC = np.column_stack([S[:, names.index("rw")], S[:, names.index("rw")] + S[:, names.index("ar")], S[:, names.index("rw2")]])
jo = ["case,pvalue,null_root,stat_vector,p_upper_1,p_upper_2,p_upper_3,p_lower_1,p_lower_2,p_lower_3"]
for case, data, kw in (("weights", YJ, {"weights": (1, 2, 0.5)}), ("upper_only", YJ, {"weights": {"vector": 0, "lower": 0}}),
                       ("null_lags_1", YJ, {"null_lags": 1}), ("rank_1", YC, {"rank": 1}),
                       ("rank_1_stack", YC, {"rank": 1, "vector": "stack", "null_lags": 2}), ("rank_0_on_cointegrated", YC, {}),
                       ("series_table", YJ, {"series_pvalue": "table"}),
                       ("series_table_upper_rank_1", YC, {"series_pvalue": "table", "rank": 1, "weights": {"lower": 0}})):
    r = joint_unit_root_test(data, signs=SG, **kw)
    jo.append(f"{case},{r.pvalue:.12g},{r.null_root:.10g},{r.statistics['vector']:.12g},"
              + ",".join(f"{v:.12g}" for v in list(r.series_pvalues["upper"]) + list(r.series_pvalues["lower"])))
for d in (root / "python/tests/data", root / "r/lagrank/inst/extdata"):
    (d / "expected_joint_options.csv").write_text("\n".join(jo).replace("nan", "NA") + "\n")
    np.savetxt(d / "joint_signs.csv", SG, delimiter=",", fmt="%d")
    (d / "expected_joint.csv").write_text("\n".join(jt).replace("nan", "NA") + "\n")
    (d / "expected_hybrid.csv").write_text("\n".join(hy) + "\n")
    np.savetxt(d / "series.csv", S, delimiter=",", header=hdr, comments="", fmt="%.17g")
    (d / "expected.csv").write_text("\n".join(rows) + "\n")
    (d / "expected_stacked.csv").write_text("\n".join(st) + "\n")
    (d / "expected_extras.csv").write_text("\n".join(xt) + "\n")
print(len(rows) - 1, "scalar cases,", len(st) - 1, "stacked rows")

# ---- break and threshold tests (breaks.py)
import lagrank as _lr
_rng = np.random.default_rng(20261223)
_e = _rng.standard_normal((200, 3)); _t = np.arange(200)
_b = (_t >= 120) * (4 + 0.8 * (_t - 119.0))
_ar = np.zeros(200)
for _i in range(1, 200): _ar[_i] = 0.7 * _ar[_i - 1] + _e[_i, 0]
_BK = np.column_stack([np.cumsum(_e[:, 1]) + _b, _ar + _b, np.cumsum(_e[:, 2]) - 0.5 * _b])
_SB = np.random.default_rng(7).choice([-1, 1], size=(99, 199))
_rows = ["case,stat,pvalue,date,lags,extra"]
def _add(name, r): _rows.append(f"{name},{r.stat:.12g},{r.pvalue:.12g},{r.break_date + 1},{r.lags},{r.lr:.12g}")
for _j in range(3):
    for _nm, _kw in (("default", {}), ("bic", {"lags": "bic"}), ("lags3", {"lags": 3}), ("level", {"model": "level", "lags": 0}), ("known", {"date": 120, "lags": 1})):
        _add(f"{_nm}_{_j + 1}", _lr.break_test(_BK[:, _j], signs=_SB, **_kw))
_add("min_2", _lr.break_test(_BK[:, 1], signs=_SB, date="min", lags=1))
for _nm, _kw in (("default", {}), ("lags2", {"lags": 2}), ("level", {"model": "level"})): _add(f"{_nm}_all", _lr.break_test(_BK, signs=_SB, **_kw))
for _j in range(3):
    for _m in ("level", "trend", "both"):
        for _l in (0, 2):
            _r = _lr.za_test(_BK[:, _j], _m, _l); _rows.append(f"za_{_m}_{_l}_{_j + 1},{_r.stat:.12g},NA,{_r.breaks[0] + 1},{_l},NA")
    _r = _lr.hbpza_test(_BK[:, _j]); _rows.append(f"hbpza_{_j + 1},{_r.stat:.12g},NA,{_r.breaks[0] + 1 if _r.breaks else 0},0,{len(_r.breaks)}")
    _s = _lr.segment_adf_test(_BK[:, _j]); _rows.append(f"seg_{_j + 1},{_s[-1]['stat']:.12g},{_s[-1]['pvalue']:.12g},{_s[-1]['start'] + 1},0,{len(_s)}")
    _r = _lr.threshold_test(_BK[:, _j], signs=_SB); _rows.append(f"band_{_j + 1},{_r.stat:.12g},{_r.pvalue:.12g},0,0,{_r.band[1]:.12g}")
for d in (root / "python/tests/data", root / "r/lagrank/inst/extdata"):
    (d / "expected_breaks.csv").write_text("\n".join(_rows) + "\n")
    np.savetxt(d / "break_series.csv", _BK, delimiter=",", fmt="%.17g", header="b1,b2,b3", comments="")
    np.savetxt(d / "break_signs.csv", _SB, delimiter=",", fmt="%d")
