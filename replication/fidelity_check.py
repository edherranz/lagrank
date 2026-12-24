"""Numerical check that the Lean definitions are the statistics they are meant to be.

Implements `momP0`, `lrLagged` and `dfTau` literally as defined in the Lean files and compares
them with (a) a textbook Johansen eigen-solution (max-eigenvalue statistic for r <= 1) on the raw
lagged pair (X_t, X_{t-k}) with a constant and no lagged differences, and (b) the OLS t-ratio of the
Dickey-Fuller regression with a constant on the same sample.  Also simulates the limit claim.
"""
import numpy as np

def avg(f): return f.mean()
def dm(f, g): return avg(f * g) - avg(f) * avg(g)

def lean_stats(eps, k, T):
    walk = np.concatenate([[0.0], np.cumsum(eps)])        # walk[n] = eps_0 + ... + eps_{n-1}
    t = np.arange(T)
    e1, e2 = eps[t + k], eps[t]
    Dl, Xl = walk[t + k] - walk[t], walk[t + k]
    a, b, c = dm(e1, e1), dm(e1, e2), dm(e2, e2)
    g = np.array([dm(e1, Dl), dm(e2, Dl)]); h = np.array([dm(e1, Xl), dm(e2, Xl)])
    Sdd, Sxd, Sxx = dm(Dl, Dl), dm(Xl, Dl), dm(Xl, Xl)
    det = a * c - b ** 2
    Q = lambda u, v: (c*u[0]*v[0] - b*(u[0]*v[1] + u[1]*v[0]) + a*u[1]*v[1]) / det
    Ngg, Ngh, Nhh = Q(g, g), Q(g, h), Q(h, h)
    beta = Sxd / Sdd; Sxxd = Sxx - Sxd ** 2 / Sdd
    Qsg = Ngh - beta * Ngg; Qss = Nhh - 2 * beta * Ngh + beta ** 2 * Ngg
    mu, eta, csq = Ngg / Sdd, Qss / Sxxd, Qsg ** 2 / (Sdd * Sxxd)
    disc = (mu - eta) ** 2 + 4 * csq
    lam2 = (mu + eta - np.sqrt(disc)) / 2
    lr = -T * np.log(1 - lam2)
    kappa = (Qss - Qsg ** 2 / Ngg) / Sxxd
    s2 = T / (T - 2) * (a - h[0] ** 2 / Sxx)
    tau = h[0] / (np.sqrt(s2) * np.sqrt(Sxx / T))
    return lr, tau, T * kappa, walk

def reference(eps, k, T, walk):
    """Textbook Johansen for the VAR(1) with an unrestricted constant, on the raw (unrotated)
    pair Z_s = (X_s, X_{s-k}): regress dZ_s and Z_{s-1} on a constant, form S00, S01, S11 and
    solve |lam*S11 - S10 S00^{-1} S01| = 0 with a generic eigen-solver."""
    s = np.arange(k, T + k + 1)                             # T+1 levels -> T differences
    Z = np.column_stack([walk[s], walk[s - k]])
    dZ, Z1 = np.diff(Z, axis=0), Z[:-1]
    R0, R1 = dZ - dZ.mean(0), Z1 - Z1.mean(0)
    S00, S01, S11 = R0.T @ R0 / T, R0.T @ R1 / T, R1.T @ R1 / T
    lam = np.sort(np.linalg.eigvals(np.linalg.solve(S11, S01.T @ np.linalg.solve(S00, S01))).real)
    lr_ref = -T * np.log(1 - lam[0])                        # max-eig statistic for r <= 1
    t = np.arange(T); y = eps[t + k]; x = walk[t + k]
    X = np.column_stack([np.ones(T), x])
    bhat, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    rss = ((y - X @ bhat) ** 2).sum(); s2 = rss / (T - 2)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return lr_ref, bhat[1] / se, lam[1]

rng = np.random.default_rng(20261218)
print("== definitions vs reference implementations (max abs difference over 200 paths) ==")
for k in (2, 3, 5):
    for T in (50, 400):
        d_lr = d_tau = 0.0; l1 = []
        for _ in range(200):
            eps = rng.standard_normal(T + k + 5) * 1.7
            lr, tau, nk, walk = lean_stats(eps, k, T)
            lr_ref, tau_ref, lam1 = reference(eps, k, T, walk)
            d_lr = max(d_lr, abs(lr - lr_ref)); d_tau = max(d_tau, abs(tau - tau_ref)); l1.append(lam1)
        print(f"k={k} T={T}:  |LR - Johansen eigen-solution| <= {d_lr:.2e}   |tau - OLS t| <= {d_tau:.2e}"
              f"   mean first eigenvalue = {np.mean(l1):.3f} (1/k = {1/k:.3f})")

print("\n== LR_T - tau_T^2 -> 0 in probability, and quantiles (k=3, 4000 paths, non-normal shocks) ==")
k = 3
for T in (100, 400, 1600, 6400):
    lrs, taus = [], []
    for _ in range(4000):
        eps = (rng.exponential(1.0, T + k + 5) - 1.0) * 0.8          # skewed, mean 0
        lr, tau, nk, _ = lean_stats(eps, k, T)
        lrs.append(lr); taus.append(tau)
    lrs, taus = np.array(lrs), np.array(taus)
    gap = np.abs(lrs - taus ** 2)
    q = np.quantile(lrs, [0.90, 0.95, 0.99]); q2 = np.quantile(taus ** 2, [0.90, 0.95, 0.99])
    print(f"T={T:5d}: median|LR-tau^2|={np.median(gap):.4f}  P(|gap|>0.5)={np.mean(gap>0.5):.3f}  "
          f"LR q90/95/99={q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}  tau^2 q={q2[0]:.2f}/{q2[1]:.2f}/{q2[2]:.2f}")


# ---------------------------------------------------------------------------------------------
# One lagged difference (p = 1): `momP1` as defined in LaggedJohansen/LaggedDiff.lean
# ---------------------------------------------------------------------------------------------
def lean_stats_p1(eps, k, T):
    """momP1: sample t < T; shifted shocks eps+_i = eps_{i+1}.
    y = (eps_{t+k+1}, eps_{t+1}) (current differences), w = (eps_{t+k}, eps_t) (lagged
    differences), D = X_{t+k+1} - X_{t+1}, X = X_{t+k+1}.  pm = dm - Q_w (Frisch-Waugh)."""
    walk = np.concatenate([[0.0], np.cumsum(eps)])
    t = np.arange(T)
    y1, y2 = eps[t + k + 1], eps[t + 1]
    w1, w2 = eps[t + k], eps[t]
    D, X = walk[t + k + 1] - walk[t + 1], walk[t + k + 1]
    aw, bw, cw = dm(w1, w1), dm(w1, w2), dm(w2, w2)
    def Q(a, b, c, u, v): return (c*u[0]*v[0] - b*(u[0]*v[1] + u[1]*v[0]) + a*u[1]*v[1]) / (a*c - b**2)
    def pm(f, g): return dm(f, g) - Q(aw, bw, cw, (dm(f, w1), dm(f, w2)), (dm(g, w1), dm(g, w2)))
    a, b, c = pm(y1, y1), pm(y1, y2), pm(y2, y2)
    g = (pm(y1, D), pm(y2, D)); h = (pm(y1, X), pm(y2, X))
    Sdd, Sxd, Sxx = pm(D, D), pm(X, D), pm(X, X)
    Ngg, Ngh, Nhh = Q(a, b, c, g, g), Q(a, b, c, g, h), Q(a, b, c, h, h)
    beta = Sxd / Sdd; Sxxd = Sxx - Sxd ** 2 / Sdd
    Qsg = Ngh - beta * Ngg; Qss = Nhh - 2 * beta * Ngh + beta ** 2 * Ngg
    mu, eta, csq = Ngg / Sdd, Qss / Sxxd, Qsg ** 2 / (Sdd * Sxxd)
    lam2 = (mu + eta - np.sqrt((mu - eta) ** 2 + 4 * csq)) / 2
    lam1 = (mu + eta + np.sqrt((mu - eta) ** 2 + 4 * csq)) / 2
    # Dickey-Fuller t-ratio (constant, no augmentation) on the shifted sample: dfTau (shiftE eps) k
    yy, xx = eps[t + k + 1], walk[t + k + 1]
    Sxy, Sx, Sy = dm(yy, xx), dm(xx, xx), dm(yy, yy)
    tau = Sxy / (np.sqrt(T / (T - 2) * (Sy - Sxy ** 2 / Sx)) * np.sqrt(Sx / T))
    return -T * np.log(1 - lam2), lam1, tau, walk

def reference_p1(eps, k, T, walk):
    """Textbook Johansen with one lagged difference and an unrestricted constant on the raw pair
    Z_s = (X_s, X_{s-k}): residuals of dZ_s and Z_{s-1} on (1, dZ_{s-1}), then the eigenproblem."""
    s = np.arange(k + 2, T + k + 2)                         # T observations
    Zf = lambda r: np.column_stack([walk[r], walk[r - k]])
    dZ, dZ1, Z1 = Zf(s) - Zf(s - 1), Zf(s - 1) - Zf(s - 2), Zf(s - 1)
    W = np.column_stack([np.ones(T), dZ1])
    res = lambda A: A - W @ np.linalg.lstsq(W, A, rcond=None)[0]
    R0, R1 = res(dZ), res(Z1)
    S00, S01, S11 = R0.T @ R0 / T, R0.T @ R1 / T, R1.T @ R1 / T
    lam = np.sort(np.linalg.eigvals(np.linalg.solve(S11, S01.T @ np.linalg.solve(S00, S01))).real)
    return -T * np.log(1 - lam[0]), lam[1]

print("\n== one lagged difference (p = 1): definitions vs textbook Johansen, 200 paths each ==")
from statsmodels.tsa.vector_ar.vecm import coint_johansen
for k in (2, 3, 5):
    for T in (60, 400):
        d_lr = d_sm = 0.0; l1 = []
        for _ in range(200):
            eps = rng.standard_normal(T + k + 6) * 1.7
            lr, lam1, tau, walk = lean_stats_p1(eps, k, T)
            lr_ref, lam1_ref = reference_p1(eps, k, T, walk)
            s = np.arange(k, T + k + 2)                     # T+2 levels -> T usable observations
            jo = coint_johansen(np.column_stack([walk[s], walk[s - k]]), det_order=0, k_ar_diff=1)
            d_lr = max(d_lr, abs(lr - lr_ref)); d_sm = max(d_sm, abs(lr - jo.lr2[1])); l1.append(lam1)
        print(f"k={k} T={T}:  |LR1 - Johansen eigen-solution| <= {d_lr:.2e}   |LR1 - statsmodels(k_ar_diff=1)| <= {d_sm:.2e}"
              f"   mean first eigenvalue = {np.mean(l1):.3f} (1/(k-1) = {1/(k-1):.3f})")

print("\n== p = 1: LR1_T - tau_T^2 -> 0 in probability, and quantiles (k=3, 4000 paths, skewed shocks) ==")
k = 3
for T in (100, 400, 1600, 6400):
    lrs, taus = [], []
    for _ in range(4000):
        eps = (rng.exponential(1.0, T + k + 6) - 1.0) * 0.8
        lr, lam1, tau, _ = lean_stats_p1(eps, k, T)
        lrs.append(lr); taus.append(tau)
    lrs, taus = np.array(lrs), np.array(taus)
    gap = np.abs(lrs - taus ** 2)
    q = np.quantile(lrs, [0.90, 0.95, 0.99])
    print(f"T={T:5d}: median|LR1-tau^2|={np.median(gap):.4f}  P(|gap|>0.5)={np.mean(gap>0.5):.3f}  "
          f"LR1 q90/95/99={q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}")
