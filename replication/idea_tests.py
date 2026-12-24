"""Simulation tests of four ideas that follow from 'a unit root is a cointegration rank'.

  1. Vector version: Johansen at rank n + r on the stacked system (Y_t, Y_{t-k}) versus Johansen at
     rank r on Y_t itself.
  2. The first eigenvalue of the lagged pair as a test of independent increments.
  3. Rolling lagged-series statistic with a direction flag, for dating episodes.
  4. Other partners than a lag: moving averages, EWMA; roots at -1; seasonal random walks.

All systems use an unrestricted constant. Usage: python3 idea_tests.py [1 2 3 4]
"""
import sys
import numpy as np

rng = np.random.default_rng(20261219)
Q = (0.90, 0.95, 0.99)


# ------------------------------------------------------------------------------------------------
# tools
# ------------------------------------------------------------------------------------------------
def johansen(Z, p, T=None, vectors=False):
    """Z: (N, L, m) levels. Eigenvalues sorted descending, (N, m); optionally eigenvectors."""
    N, L, m = Z.shape
    nobs = (L - 1 - p) if T is None else T
    lam = np.empty((N, m))
    vec = np.empty((N, m, m)) if vectors else None
    chunk = max(1, int(4e5 // max(nobs, 1)))
    for a in range(0, N, chunk):
        z = Z[a:a + chunk]
        dZ = np.diff(z, axis=1)
        Y0, Y1 = dZ[:, p:], z[:, p:-1]
        cols = [np.ones((z.shape[0], Y0.shape[1], 1))]
        cols += [dZ[:, p - i:dZ.shape[1] - i] for i in range(1, p + 1)]
        W = np.concatenate(cols, axis=2)
        if T is not None:
            Y0, Y1, W = Y0[:, -T:], Y1[:, -T:], W[:, -T:]
        n = Y0.shape[1]
        Wt = W.transpose(0, 2, 1)
        WtW = Wt @ W
        res = lambda A: A - W @ np.linalg.solve(WtW, Wt @ A)
        R0, R1 = res(Y0), res(Y1)
        S00 = R0.transpose(0, 2, 1) @ R0 / n
        S01 = R0.transpose(0, 2, 1) @ R1 / n
        S11 = R1.transpose(0, 2, 1) @ R1 / n
        M = np.linalg.solve(S11, S01.transpose(0, 2, 1) @ np.linalg.solve(S00, S01))
        w, v = np.linalg.eig(M)
        w, v = w.real, v.real
        idx = np.argsort(-w, axis=1)
        lam[a:a + chunk] = np.take_along_axis(w, idx, axis=1)
        if vectors:
            vec[a:a + chunk] = np.take_along_axis(v, idx[:, None, :], axis=2)
    return (lam, vec, nobs) if vectors else (lam, nobs)


def trace(lam, nobs, q):
    """Johansen trace statistic for rank <= q."""
    return -nobs * np.log(1 - np.clip(lam[:, q:], None, 1 - 1e-15)).sum(1)


def lagpair(X, k):
    return np.stack([X[:, k:], X[:, :-k]], axis=2)


def df_tau(X, s0, const=True):
    """Dickey-Fuller t-ratio and slope from dX_s on X_{s-1}, s = s0..L-1."""
    y, x = X[:, s0:] - X[:, s0 - 1:-1], X[:, s0 - 1:-1]
    if const:
        x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    n = y.shape[1]
    Sxy, Sxx, Syy = (x * y).sum(1), (x * x).sum(1), (y * y).sum(1)
    b = Sxy / Sxx
    return b / np.sqrt((Syy - b * Sxy) / (n - (2 if const else 1)) / Sxx), b


def ar1(e, phi, x0=None):
    x = np.zeros_like(e)
    x[:, 0] = e[:, 0] if x0 is None else x0
    for j in range(1, e.shape[1]):
        x[:, j] = phi * x[:, j - 1] + e[:, j]
    return x


def qs(a):
    return "/".join(f"{v:.2f}" for v in np.quantile(a, Q))


# ------------------------------------------------------------------------------------------------
# 1. vector version
# ------------------------------------------------------------------------------------------------
def exp1():
    global rng
    rng = np.random.default_rng([20261219, 1])      # each section has its own stream
    print("\n=== 1. VECTOR VERSION: stacked (Y_t, Y_{t-k}) at rank n+r  vs  Y_t at rank r   (n = 2, k = 3) ===")
    print("case   p     T    top-2 eig (stacked)   stacked q90/95/99      original q90/95/99     corr   median|gap|")
    k = 3
    for case, r in (("r=0", 0), ("r=1", 1)):
        for p in (0, 1):
            for T, N in ((200, 4000), (800, 2000), (3200, 800)):
                L = T + k + p + 1
                if r == 0:
                    e = rng.standard_normal((N, L, 2))
                    e[:, :, 1] = 0.5 * e[:, :, 0] + np.sqrt(0.75) * e[:, :, 1]
                    Y = np.cumsum(e, axis=1)
                else:
                    w = np.cumsum(rng.standard_normal((N, L)), axis=1)
                    u = ar1(rng.standard_normal((N, L)), 0.5)
                    Y = np.stack([w, w + u], axis=2)
                Zs = np.concatenate([Y[:, k:], Y[:, :-k]], axis=2)
                ls, ns = johansen(Zs, p)
                lo, no = johansen(Y, 0, T=ns)
                st, so = trace(ls, ns, 2 + r), trace(lo, no, r)
                print(f"{case}    {p}  {T:5d}     {ls[:, 0].mean():.3f}, {ls[:, 1].mean():.3f}        "
                      f"{qs(st):>19s}    {qs(so):>19s}    {np.corrcoef(st, so)[0, 1]:.3f}    {np.median(np.abs(st - so)):.3f}")


# ------------------------------------------------------------------------------------------------
# 2. first eigenvalue as a test of independent increments
# ------------------------------------------------------------------------------------------------
def increments(kind, N, L):
    B = 200
    if kind == "gauss":
        return rng.standard_normal((N, L))
    if kind == "t5":
        return rng.standard_t(5, (N, L)) / np.sqrt(5 / 3)
    if kind == "exp":
        return rng.exponential(1.0, (N, L)) - 1.0
    if kind == "garch":
        z = rng.standard_normal((N, L + B))
        u, h = np.zeros((N, L + B)), np.ones(N)
        for j in range(1, L + B):
            h = 0.05 + 0.10 * u[:, j - 1] ** 2 + 0.85 * h
            u[:, j] = np.sqrt(h) * z[:, j]
        return u[:, B:]
    if kind.startswith("ar"):
        return ar1(rng.standard_normal((N, L + B)), float(kind[2:]))[:, B:]
    raise ValueError(kind)


def ljung_box(dx, h):
    d = dx - dx.mean(1, keepdims=True)
    n, g0, q = d.shape[1], (d * d).sum(1), 0.0
    for j in range(1, h + 1):
        q = q + ((d[:, j:] * d[:, :-j]).sum(1) / g0) ** 2 / (n - j)
    return n * (n + 2) * q


def var_ratio(X, k):
    return (X[:, k:] - X[:, :-k]).var(axis=1) / (k * np.diff(X, axis=1).var(axis=1))


def exp2():
    global rng
    rng = np.random.default_rng([20261219, 2])      # each section has its own stream
    k = 3
    print("\n=== 2. FIRST EIGENVALUE: null behaviour under i.i.d. increments (k = 3) ===")
    print("shocks   p     T    mean lam1   target   sqrt(T)*sd    skew   ex.kurt")
    for kind in ("gauss", "t5", "exp"):
        for p in (0, 1):
            for T, N in ((200, 4000), (800, 4000), (3200, 1500)):
                X = np.cumsum(increments(kind, N, T + k + p + 1), axis=1)
                l1 = johansen(lagpair(X, k), p)[0][:, 0]
                z = (l1 - l1.mean()) / l1.std()
                print(f"{kind:6s}   {p}  {T:5d}    {l1.mean():.4f}     {1 / (k - p):.4f}     {np.sqrt(T) * l1.std():.3f}      "
                      f"{(z ** 3).mean():+.2f}    {(z ** 4).mean() - 3:+.2f}")

    print("\n=== 2b. lam1 as a test: reject when |lam1 - 1/(k-p)| is large (5% critical values from Gaussian null) ===")
    print("        compared with Ljung-Box Q(3) and the variance ratio VR(3) on the same paths, and the size of the")
    print("        lagged-series LR test (critical value from the same Gaussian null)")
    for T in (200, 800):
        L = T + k + 2
        X0 = np.cumsum(increments("gauss", 20000, L), axis=1)
        cv = {}
        for p in (0, 1):
            lam, n = johansen(lagpair(X0, k), p)
            cv["l1", p] = np.quantile(np.abs(lam[:, 0] - 1 / (k - p)), 0.95)
            cv["lr", p] = np.quantile(trace(lam, n, 1), 0.95)
        cv["lb"] = np.quantile(ljung_box(np.diff(X0, axis=1), k), 0.95)
        cv["vr"] = np.quantile(np.abs(np.log(var_ratio(X0, k))), 0.95)
        print(f"\nT = {T}")
        print("increments    lam1 test p=0   p=1    Ljung-Box   VarRatio   | LR rejects p=0   p=1   | mean lam1 p=0   p=1")
        for kind in ("gauss", "t5", "exp", "garch", "ar-0.3", "ar-0.1", "ar0.1", "ar0.3"):
            X = np.cumsum(increments(kind, 5000, L), axis=1)
            out, means = {}, {}
            for p in (0, 1):
                lam, n = johansen(lagpair(X, k), p)
                out["l1", p] = np.mean(np.abs(lam[:, 0] - 1 / (k - p)) > cv["l1", p])
                out["lr", p] = np.mean(trace(lam, n, 1) > cv["lr", p])
                means[p] = lam[:, 0].mean()
            lb = np.mean(ljung_box(np.diff(X, axis=1), k) > cv["lb"])
            vr = np.mean(np.abs(np.log(var_ratio(X, k))) > cv["vr"])
            print(f"{kind:10s}        {out['l1', 0]:.3f}      {out['l1', 1]:.3f}     {lb:.3f}      {vr:.3f}     |     "
                  f"{out['lr', 0]:.3f}      {out['lr', 1]:.3f}  |     {means[0]:.3f}      {means[1]:.3f}")


# ------------------------------------------------------------------------------------------------
# 3. rolling statistic with direction
# ------------------------------------------------------------------------------------------------
def exp3():
    global rng
    rng = np.random.default_rng([20261219, 3])      # each section has its own stream
    k, p, w, stride, L = 3, 1, 100, 5, 400
    ends = np.arange(w, L + 1, stride)

    def rolling(X):
        N = X.shape[0]
        win = np.stack([X[:, e - w:e] for e in ends], axis=1).reshape(-1, w)
        lam, n = johansen(lagpair(win, k), p)
        lr = trace(lam, n, 1).reshape(N, -1)
        tau, b = df_tau(win, k + p + 1)
        tau, b = tau.reshape(N, -1), b.reshape(N, -1)
        return np.where(b > 0, lr, 0.0), np.where(b < 0, lr, 0.0), tau, -tau

    names = ("lagged LR, slope>0", "lagged LR, slope<0", "DF right tail", "DF left tail")
    X0 = 50 + np.cumsum(rng.standard_normal((3000, L)), axis=1)
    S0 = rolling(X0)
    # per-window 5% critical values, and sup critical values giving a 5% family-wise false alarm rate
    lr_all = np.maximum(S0[0], S0[1])
    cv_win = (np.quantile(lr_all, 0.95), np.quantile(lr_all, 0.95), np.quantile(S0[2], 0.95), np.quantile(S0[3], 0.95))
    cv_sup = tuple(np.quantile(s.max(1), 0.95) for s in S0)
    print("\n=== 3. ROLLING WINDOW WITH DIRECTION (window 100, step 5, series length 400, k = 3, p = 1) ===")
    print("Under a pure random walk: chance of at least one flag somewhere in the series, per-window 5% tests")
    for nm, s, c in zip(names, S0, cv_win):
        print(f"   {nm:20s}  per-window cv {c:6.2f}   P(any flag) = {np.mean((s > c).any(1)):.3f}   share of windows flagged = {np.mean(s > c):.4f}")
    print("Sup critical values (5% family-wise false alarm): " + ", ".join(f"{nm}: {c:.2f}" for nm, c in zip(names, cv_sup)))

    def episode(kind, rho, length):
        N = 2000
        e = rng.standard_normal((N, L))
        X = np.empty((N, L))
        X[:, 0] = 50 + e[:, 0]
        for t in range(1, L):
            if 200 <= t < 200 + length:
                if kind == "explosive":
                    X[:, t] = rho * X[:, t - 1] + e[:, t]
                else:
                    X[:, t] = X[:, 199] + rho * (X[:, t - 1] - X[:, 199]) + e[:, t]
            elif t == 200 + length and kind == "explosive":
                X[:, t] = X[:, 199] + e[:, t]
            else:
                X[:, t] = X[:, t - 1] + e[:, t]
        return X

    print("\nDetection at a 5% family-wise false-alarm rate (sup critical values). Episode starts at t = 200.")
    print("episode                          statistic              detected in episode   median delay   flagged before t=200")
    for kind, rho, length in (("explosive", 1.02, 50), ("explosive", 1.04, 50), ("stationary", 0.80, 100), ("stationary", 0.90, 100)):
        S = rolling(episode(kind, rho, length))
        inside = (ends > 200) & (ends <= 200 + length)
        before = ends <= 200
        for i in ((0, 2) if kind == "explosive" else (1, 3)):
            hit = S[i] > cv_sup[i]
            det = hit[:, inside].any(1)
            first = np.where(det, ends[inside][np.argmax(hit[:, inside], axis=1)] - 200, np.nan)
            print(f"{kind:10s} rho={rho:.2f} len={length:3d}   {names[i]:20s}        {det.mean():.3f}            "
                  f"{np.nanmedian(first):5.0f}            {hit[:, before].any(1).mean():.3f}")


# ------------------------------------------------------------------------------------------------
# 4. other partners
# ------------------------------------------------------------------------------------------------
def exp4():
    global rng
    rng = np.random.default_rng([20261219, 4])      # each section has its own stream
    print("\n=== 4a. OTHER PARTNERS under a random walk: is the rank<=1 statistic still squared Dickey-Fuller? ===")
    print("partner     p     T    mean lam1   LR q90/95/99         tau^2 q90/95/99      median|LR - tau^2|")

    def pair(X, kind):
        if kind == "lag 3":
            return lagpair(X, 3), 3
        if kind.startswith("MA"):
            m = int(kind[2:])
            c = np.concatenate([np.zeros((X.shape[0], 1)), np.cumsum(X, axis=1)], axis=1)
            M = (c[:, m:-1] - c[:, :-m - 1]) / m          # M_t = mean(X_{t-1..t-m}), t = m..L-1
            return np.stack([X[:, m:], M], axis=2), m
        if kind == "EWMA.3":
            a, M = 0.3, np.empty_like(X)
            M[:, 0] = X[:, 0]
            for t in range(1, X.shape[1]):
                M[:, t] = a * X[:, t - 1] + (1 - a) * M[:, t - 1]
            return np.stack([X[:, 30:], M[:, 30:]], axis=2), 30

    for kind in ("lag 3", "MA3", "MA10", "EWMA.3"):
        for p in (0, 1):
            for T in (200, 800):
                X = np.cumsum(rng.standard_normal((4000, T + 40)), axis=1)
                Z, off = pair(X, kind)
                try:
                    lam, n = johansen(Z, p)
                    lr = trace(lam, n, 1)
                    tau, _ = df_tau(X, off + p + 1)
                    print(f"{kind:8s}    {p}  {T:5d}    {lam[:, 0].mean():.4f}    {qs(lr):>17s}    {qs(tau ** 2):>17s}        {np.median(np.abs(lr - tau ** 2)):.3f}")
                except np.linalg.LinAlgError:
                    print(f"{kind:8s}    {p}  {T:5d}    singular moment matrix")

    print("\n=== 4b. ROOT AT -1:  X_t = -X_{t-1} + e_t  (T = 400, p = 0, 4000 paths) ===")
    print("raw lagged pair:   k   mean lam1   mean lam2   P(LR > 8.18)   median b (first vector = (1, -b))")
    T = 400
    for k in (1, 2, 3, 4):
        X = ar1(rng.standard_normal((4000, T + k + 2)), -1.0)
        lam, vec, n = johansen(lagpair(X, k), 0, vectors=True)
        b = -vec[:, 1, 0] / vec[:, 0, 0]
        print(f"                   {k}    {lam[:, 0].mean():.4f}      {lam[:, 1].mean():.4f}       {np.mean(trace(lam, n, 1) > 8.18):.3f}          {np.median(b):+.3f}")
    print("demodulated series y_t = (-1)^t (X_t - mean), lagged pair with k = 3, p = 1; last column: X + 3 without subtracting the mean:")
    sign = (-1.0) ** np.arange(T + 6)
    for rho in (-1.0, -0.95, -0.90, -1.02):
        X = ar1(rng.standard_normal((4000, T + 6)), rho)
        lam, n = johansen(lagpair((X - X.mean(axis=1, keepdims=True)) * sign, 3), 1)
        lr = trace(lam, n, 1)
        lam, n = johansen(lagpair((X + 3) * sign, 3), 1)
        print(f"   root {rho:+.2f}:  LR q90/95/99 = {qs(lr)}   P(LR > 8.18) = {np.mean(lr > 8.18):.3f}   {np.mean(trace(lam, n, 1) > 8.18):.3f}")

    print("\n=== 4c. SEASONAL RANDOM WALK  X_t = X_{t-4} + e_t  (T = 400, 4000 paths) ===")
    print(" k   p   mean lam1   mean lam2   P(LR > 8.18)")
    for k in (1, 2, 3, 4, 8):
        for p in (0, 1):
            if p >= k:
                continue
            e = rng.standard_normal((4000, T + k + 4))
            X = np.zeros_like(e)
            X[:, :4] = e[:, :4]
            for t in range(4, e.shape[1]):
                X[:, t] = X[:, t - 4] + e[:, t]
            try:
                lam, n = johansen(lagpair(X, k), p)
                print(f" {k}   {p}    {lam[:, 0].mean():.4f}      {lam[:, 1].mean():.4f}       {np.mean(trace(lam, n, 1) > 8.18):.3f}")
            except np.linalg.LinAlgError:
                print(f" {k}   {p}    singular moment matrix")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4"]
    for wname, fn in (("1", exp1), ("2", exp2), ("3", exp3), ("4", exp4)):
        if wname in which:
            fn()
            sys.stdout.flush()
