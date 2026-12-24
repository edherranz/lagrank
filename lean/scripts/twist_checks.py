"""Two quick checks of ideas that follow from 'a series is cointegrated with its own lag'.

(1) Direction from the eigenvector. For an AR(1) with root rho, X_t - rho^k X_{t-k} is an exact
    moving average of k shocks, so the first Johansen eigenvector of the lagged pair, normalised
    to (1, -b), should give b ~ rho^k: b < 1 stationary, b = 1 unit root, b > 1 explosive.
(2) The first eigenvalue as a variance-ratio-type statistic. With i.i.d. increments it tends to
    1/(k - p). With serially correlated increments it should move with the variance ratio VR(k).
"""
import numpy as np

rng = np.random.default_rng(7)


def johansen_pair(X, T, k, p):
    """Eigenvalues (ascending) and first eigenvector for Z_s = (X_s, X_{s-k}), constant, p in {0,1}."""
    N = X.shape[0]
    s = np.arange(k + 2, T + k + 2)
    Zf = lambda r: np.stack([X[:, r], X[:, r - k]], axis=2)
    dZ, Z1 = Zf(s) - Zf(s - 1), Zf(s - 1)
    cols = [np.ones((N, T, 1))] + ([Zf(s - 1) - Zf(s - 2)] if p == 1 else [])
    W = np.concatenate(cols, axis=2)
    WtW = np.einsum('nti,ntj->nij', W, W)

    def res(A):
        B = np.linalg.solve(WtW, np.einsum('nti,ntj->nij', W, A))
        return A - np.einsum('nti,nij->ntj', W, B)

    R0, R1 = res(dZ), res(Z1)
    S00 = np.einsum('nti,ntj->nij', R0, R0) / T
    S01 = np.einsum('nti,ntj->nij', R0, R1) / T
    S11 = np.einsum('nti,ntj->nij', R1, R1) / T
    M = np.linalg.solve(S11, np.swapaxes(S01, 1, 2) @ np.linalg.solve(S00, S01))
    w, v = np.linalg.eig(M)
    w, v = w.real, v.real
    i1 = np.argmax(w, axis=1)
    v1 = v[np.arange(N), :, i1]
    b = -v1[:, 1] / v1[:, 0]
    return np.sort(w, axis=1), b


def ar1_levels(N, T, k, rho):
    L = T + k + 1
    eps = rng.standard_normal((N, L + 1))
    X = np.zeros((N, L + 1))
    for j in range(1, L + 1):
        X[:, j] = rho * X[:, j - 1] + eps[:, j]
    return X


def df_slope(X, T, k):
    s = np.arange(k + 2, T + k + 2)
    y, x = X[:, s] - X[:, s - 1], X[:, s - 1]
    xd, yd = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    return (xd * yd).sum(1) / (xd ** 2).sum(1)


print("(1) what the eigenvectors say, k = 3, one lagged difference, 4000 paths")
print("    (first eigenvector normalised to (1, -b); 5% critical values 8.35 / 8.15 from power_explosive.py)")
print("     T    rho   rho^k   median b   reject   P(DF slope > 0 | reject)")
k = 3
for T, cv in ((200, 8.35), (800, 8.15)):
    for rho in (0.90, 0.95, 0.98, 1.00, 1.01, 1.02, 1.05):
        if rho ** T > 1e9:
            continue
        X = ar1_levels(4000, T, k, rho)
        lam, b = johansen_pair(X, T, k, 1)
        rej = -T * np.log(1 - lam[:, 0]) > cv
        sl = df_slope(X, T, k)
        print(f"  {T:4d}  {rho:.2f}  {rho ** k:.4f}   {np.median(b):.4f}    {rej.mean():.3f}        {np.mean(sl[rej] > 0):.3f}")

print("\n(2) first eigenvalue with serially correlated increments u_t = phi u_{t-1} + e_t, T = 2000, 1000 paths")
print("    phi   k   VR(k)   1/(k VR)   mean lambda1 (p=0)   mean lambda1 (p=1)")
T = 2000
for phi in (-0.3, 0.0, 0.3):
    for k in (3, 5):
        L = T + k + 1
        e = rng.standard_normal((1000, L + 200))
        u = np.zeros_like(e)
        for j in range(1, e.shape[1]):
            u[:, j] = phi * u[:, j - 1] + e[:, j]
        X = np.concatenate([np.zeros((1000, 1)), np.cumsum(u[:, 199:199 + L], axis=1)], axis=1)
        vr = 1 + 2 * sum((1 - j / k) * phi ** j for j in range(1, k))
        l0, _ = johansen_pair(X, T, k, 0)
        l1, _ = johansen_pair(X, T, k, 1)
        print(f"   {phi:+.1f}   {k}   {vr:.3f}   {1 / (k * vr):.3f}        {l0[:, 1].mean():.3f}                {l1[:, 1].mean():.3f}")
