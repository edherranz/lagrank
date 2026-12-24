"""Exact identity check (no asymptotics): with p = k-1 lagged differences, the stacked system
(Y_t, Y_{t-k}) has n eigenvalues equal to 1 and its other n eigenvalues are exactly the Johansen
eigenvalues of Y_t itself with 2k-1 lagged differences, on the same observations."""
import numpy as np
from idea_tests import johansen, ar1, df_tau
rng = np.random.default_rng(3)
print("data                         n  k   T    max|top eig - 1|   max|stacked - original|   max|trace gap|")
for name in ("random walks", "cointegrated", "stationary VAR", "explosive", "arbitrary noise"):
    for n, k, T in ((1, 2, 80), (1, 3, 200), (2, 2, 80), (2, 3, 200), (3, 4, 300)):
        N, L = 200, T + 2 * k
        e = rng.standard_normal((N, L, n))
        if name == "random walks": Y = np.cumsum(e, axis=1)
        elif name == "cointegrated":
            w = np.cumsum(e[:, :, :1], axis=1); Y = w + np.concatenate([np.zeros((N, L, 1))] + [ar1(e[:, :, j], 0.5)[:, :, None] for j in range(1, n)], axis=2) if n > 1 else w
        elif name == "stationary VAR": Y = np.stack([ar1(e[:, :, j], 0.6) for j in range(n)], axis=2)
        elif name == "explosive": Y = np.stack([ar1(e[:, :, j], 1.02) for j in range(n)], axis=2)
        else: Y = e ** 3 + np.arange(L)[None, :, None] * 0.01
        ls, ns = johansen(np.concatenate([Y[:, k:], Y[:, :-k]], axis=2), k - 1)
        lo, no = johansen(Y, 2 * k - 1)
        assert ns == no
        tg = np.abs(-ns * np.log(1 - ls[:, n:]).sum(1) + no * np.log(1 - lo).sum(1)).max()
        print(f"{name:26s}   {n}  {k}  {T:4d}      {np.abs(ls[:, :n] - 1).max():.1e}            {np.abs(ls[:, n:] - lo).max():.1e}              {tg:.1e}")
