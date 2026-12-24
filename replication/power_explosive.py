"""Power of the lagged-series Johansen r<=1 test (k = 3, one lagged difference) against
stationary and explosive local alternatives, compared with Dickey-Fuller tests on the same sample.

DGP: X_0 = 0, X_j = rho X_{j-1} + eps_j, rho = 1 + c/T, eps i.i.d. N(0,1).
All tests use size-exact 5% critical values simulated under c = 0 at the same T.
"""
import sys
import numpy as np

rng = np.random.default_rng(20261219)


def gen(N, T, k, c):
    L = T + k + 1
    rho = 1.0 + c / T
    eps = rng.standard_normal((N, L + 1))
    X = np.zeros((N, L + 1))
    for j in range(1, L + 1):
        X[:, j] = rho * X[:, j - 1] + eps[:, j]
    return X


def stats(X, T, k):
    """Textbook Johansen (unrestricted constant, one lagged difference) on Z_s = (X_s, X_{s-k}),
    and the Dickey-Fuller t-ratio with a constant on the same T observations."""
    N = X.shape[0]
    s = np.arange(k + 2, T + k + 2)
    Zf = lambda r: np.stack([X[:, r], X[:, r - k]], axis=2)
    dZ, dZ1, Z1 = Zf(s) - Zf(s - 1), Zf(s - 1) - Zf(s - 2), Zf(s - 1)
    W = np.concatenate([np.ones((N, T, 1)), dZ1], axis=2)
    WtW = np.einsum('nti,ntj->nij', W, W)

    def res(A):
        B = np.linalg.solve(WtW, np.einsum('nti,ntj->nij', W, A))
        return A - np.einsum('nti,nij->ntj', W, B)

    R0, R1 = res(dZ), res(Z1)
    S00 = np.einsum('nti,ntj->nij', R0, R0) / T
    S01 = np.einsum('nti,ntj->nij', R0, R1) / T
    S11 = np.einsum('nti,ntj->nij', R1, R1) / T
    M = np.linalg.solve(S11, np.swapaxes(S01, 1, 2) @ np.linalg.solve(S00, S01))
    lam = np.sort(np.linalg.eigvals(M).real, axis=1)
    LR = -T * np.log(1 - lam[:, 0])
    y = X[:, s] - X[:, s - 1]
    x = X[:, s - 1]
    xd = x - x.mean(1, keepdims=True)
    yd = y - y.mean(1, keepdims=True)
    Sxy, Sxx, Syy = (xd * yd).sum(1), (xd ** 2).sum(1), (yd ** 2).sum(1)
    b = Sxy / Sxx
    tau = b / np.sqrt((Syy - b * Sxy) / (T - 2) / Sxx)
    return LR, tau


def run(T, k=3, N0=20000, N1=10000, cs=(-20, -10, -5, 0, 1, 2, 4, 6, 10)):
    LR0, tau0 = stats(gen(N0, T, k, 0.0), T, k)
    cLR = np.quantile(LR0, 0.95)
    cL, cR = np.quantile(tau0, 0.05), np.quantile(tau0, 0.95)
    c2 = np.quantile(tau0 ** 2, 0.95)
    print(f"\nT = {T}, k = {k}, one lagged difference; 5% critical values from {N0} null paths:")
    print(f"  lagged-series LR {cLR:.2f} | DF left tail {cL:.2f} | DF right tail {cR:.2f} | tau^2 {c2:.2f}")
    print(f"  null: P(tau > 0 | LR rejects) = {np.mean(tau0[LR0 > cLR] > 0):.4f}")
    print("     c     rho   lagged LR  DF left  DF right  DF tau^2  median|LR-tau^2|")
    for c in cs:
        LR, tau = stats(gen(N1, T, k, float(c)), T, k)
        print(f"  {c:4d}  {1 + c / T:.4f}   {np.mean(LR > cLR):6.3f}   {np.mean(tau < cL):6.3f}   "
              f"{np.mean(tau > cR):6.3f}   {np.mean(tau ** 2 > c2):6.3f}     {np.median(np.abs(LR - tau ** 2)):.3f}")


if __name__ == "__main__":
    for T in (200, 800):
        run(T, N0=20000 if T == 200 else 8000, N1=10000 if T == 200 else 4000)
    sys.stdout.flush()
