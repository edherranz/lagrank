"""Replication of the lagged-series tables in Herranz (2016), Chapter 2, with the lagrank package.

Thesis design: AR(1) series x_t = phi x_{t-1} + e_t with standard normal shocks, series length l,
m replications, lag k = 3, Johansen with one lagged difference (urca ca.jo, K = 2) and a constant.
The thesis used R with seed 12345; random streams differ, so agreement is up to Monte Carlo error.
Usage: python3 thesis_tables.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python/src"))
import numpy as np
from lagrank import adf_tau, critical_values, lagged_series_test

rng = np.random.default_rng(12345)


def ar1(phi, L):
    e = rng.standard_normal(L)
    x = np.empty(L)
    x[0] = e[0]
    for t in range(1, L):
        x[t] = phi * x[t - 1] + e[t]
    return x


def stats(phi, L, m):
    out = np.empty((m, 4))
    for i in range(m):
        r = lagged_series_test(ar1(phi, L), k=3, p=1)
        out[i] = (r.eigenvalues[0], r.eigenvalues[1], -r.nobs * np.log(1 - r.eigenvalues[0]), r.statistic)
    return out


T21 = {0.0: (0.343, 0.326, 0.018, 0.016), 0.25: (0.343, 0.233, 0.014, 0.017), 0.5: (0.377, 0.153, 0.016, 0.013),
       0.75: (0.436, 0.090, 0.018, 0.010), 1.0: (0.501, 0.003, 0.016, 0.002), 1.01: (0.696, 0.183, 0.008, 0.012)}
print("Table 2.1  mean and sd of the eigenvalues, l = 1000, m = 100")
print("   phi   thesis lam1  lam2   sd1    sd2   |  lagrank lam1  lam2   sd1    sd2")
for phi, th in T21.items():
    s = stats(phi, 1000, 100)
    print(f"  {phi:5.2f}    {th[0]:.3f}  {th[1]:.3f}  {th[2]:.3f}  {th[3]:.3f}  |    "
          f"{s[:, 0].mean():.3f}  {s[:, 1].mean():.3f}  {s[:, 0].std(ddof=1):.3f}  {s[:, 1].std(ddof=1):.3f}")

cv = critical_values(1, "const")
print("\nTable 2.3 / 2.4  critical values for r <= 1:  thesis 6.50 / 8.18 / 11.65 (table), 6.51 / 8.11 / 11.55 (its simulation);"
      f"  lagrank {cv[0.10]:.2f} / {cv[0.05]:.2f} / {cv[0.01]:.2f}")

T25 = {1.009: (1199.76, 1203.59, 1213.79, 222.54, 227.87, 240.45), 1.008: (1198.59, 1202.45, 1211.22, 222.20, 227.59, 239.97),
       1.005: (1160.58, 1170.60, 1181.11, 206.13, 215.38, 229.24), 1.004: (1033.03, 1063.55, 1103.57, 170.28, 181.39, 202.71),
       1.003: (780.70, 812.66, 874.07, 66.58, 86.60, 112.84), 1.002: (734.70, 744.67, 767.12, 7.28, 10.02, 16.68),
       1.001: (732.50, 743.67, 766.19, 5.72, 7.14, 10.24), 1.000: (732.68, 743.40, 766.53, 6.55, 8.24, 12.08),
       0.990: (729.39, 739.11, 762.40, 11.58, 13.06, 16.29), 0.970: (719.11, 729.60, 753.43, 22.34, 24.23, 28.65),
       0.950: (708.21, 718.77, 744.23, 32.53, 34.41, 39.67), 0.900: (682.48, 693.15, 719.65, 54.85, 58.46, 63.91),
       0.500: (502.79, 511.58, 529.99, 186.71, 193.20, 208.26), 0.000: (460.19, 475.81, 496.30, 422.25, 432.01, 446.87)}
T27 = {1.009: (79.71, 84.78, 95.35, 6.08, 7.71, 11.50), 1.005: (79.88, 84.74, 95.52, 6.45, 8.59, 11.66),
       1.000: (79.90, 84.80, 95.58, 7.00, 8.64, 12.04), 0.990: (79.76, 84.72, 95.31, 7.09, 8.65, 12.39),
       0.950: (78.53, 83.28, 93.43, 8.29, 9.92, 13.22), 0.900: (76.18, 80.63, 91.30, 10.41, 12.14, 15.64),
       0.500: (57.57, 61.98, 72.54, 25.27, 27.73, 34.52), 0.000: (58.85, 64.15, 78.75, 45.52, 48.19, 55.34)}
for name, tab, L in (("Table 2.5", T25, 1000), ("Table 2.7", T27, 100)):
    print(f"\n{name}  quantiles 0.90 / 0.95 / 0.99 of the statistics, l = {L}, m = 1000")
    print("    phi      r = 0: thesis               lagrank                 |  r <= 1: thesis            lagrank")
    for phi, th in tab.items():
        s = stats(phi, L, 1000)
        q0, q1 = np.quantile(s[:, 2], [0.9, 0.95, 0.99]), np.quantile(s[:, 3], [0.9, 0.95, 0.99])
        print(f"  {phi:6.3f}   {th[0]:8.2f} {th[1]:8.2f} {th[2]:8.2f}  {q0[0]:8.2f} {q0[1]:8.2f} {q0[2]:8.2f}  |  "
              f"{th[3]:7.2f} {th[4]:7.2f} {th[5]:7.2f}   {q1[0]:7.2f} {q1[1]:7.2f} {q1[2]:7.2f}")

T29 = {1.010: (1.000, 0.000), 1.005: (0.999, 0.042), 1.000: (0.946, 0.948), 0.990: (0.262, 0.670), 0.980: (0.004, 0.195),
       0.970: (0.000, 0.014), 0.960: (0.000, 0.000), 0.950: (0.000, 0.000), 0.900: (0.000, 0.000), 0.000: (0.000, 0.000)}
print("\nTable 2.9  proportion of failures to reject at 5%, l = 1000, m = 1000 (lagged-series: critical value 8.18)")
print("    phi    thesis ADF  lagged  |  lagrank lagged   DF none   DF const   ADF(1) none   ADF(1) const")
for phi, th in T29.items():
    fl = np.zeros(5)
    for _ in range(1000):
        x = ar1(phi, 1000)
        r = lagged_series_test(x, k=3, p=1)
        fl += (r.statistic <= 8.18, adf_tau(x, 0, "none")[0] >= -1.95, adf_tau(x, 0, "const")[0] >= -2.86,
               adf_tau(x, 1, "none")[0] >= -1.95, adf_tau(x, 1, "const")[0] >= -2.86)
    fl /= 1000
    print(f"  {phi:6.3f}     {th[0]:.3f}    {th[1]:.3f}  |      {fl[0]:.3f}        {fl[1]:.3f}     {fl[2]:.3f}       {fl[3]:.3f}         {fl[4]:.3f}")
