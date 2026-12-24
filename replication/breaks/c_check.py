"""The C comparison programs against the Python package, path by path (needs gcc). Zivot-Andrews (two models) and
HBPZA on 60 series: random walks, stationary series, breaks. Prints the largest difference; run from anywhere."""
import ctypes, pathlib, subprocess, sys, tempfile
import numpy as np
here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "python/src"))
import lagrank as lr

with tempfile.TemporaryDirectory() as t:
    w = pathlib.Path(t) / "w.c"
    w.write_text(f'#define main unused_main\n#include "{here / "hbpza.c"}"\n'
                 "double c_za(double*y,int n,int both){return za(y,n,both);}\n"
                 "double c_hb(double*y,int n,int*k){R=malloc(sizeof(double)*n*n);double z=hb(y,n,k);free(R);return z;}\n")
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", f"{t}/w.so", str(w), "-lm"], check=True)
    c = ctypes.CDLL(f"{t}/w.so")
    P = ctypes.POINTER(ctypes.c_double)
    c.c_za.restype = c.c_hb.restype = ctypes.c_double
    worst, same, rng = [0.0, 0.0, 0.0], 0, np.random.default_rng(1)
    for i in range(60):
        n, phi, slope = (100, 200, 400)[i % 3], (1, 0.9)[i % 2], (0, 1, 3)[(i // 6) % 3]
        x = np.zeros(n)
        for s in range(1, n):
            x[s] = phi * x[s - 1] + rng.standard_normal()
        x = np.ascontiguousarray(x + slope * np.maximum(np.arange(n) - n // 2 + 1, 0.0))
        p, k = x.ctypes.data_as(P), ctypes.c_int()
        h, r = c.c_hb(p, n, ctypes.byref(k)), lr.hbpza_test(x)
        d = [abs(c.c_za(p, n, 0) - lr.za_test(x, "trend").stat), abs(c.c_za(p, n, 1) - lr.za_test(x, "both").stat), abs(h - r.stat)]
        worst = [max(a, b) for a, b in zip(worst, d)]
        same += k.value == len(r.breaks)
print(f"largest difference: Zivot-Andrews trend {worst[0]:.1e}, both {worst[1]:.1e}, HBPZA {worst[2]:.1e}; same number of breaks in {same} of 60")
