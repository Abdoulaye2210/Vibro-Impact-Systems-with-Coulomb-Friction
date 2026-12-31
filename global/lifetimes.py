"""Measure a_n of the states with at least n periods without a velocity zero,
at the reference point (0.4, 2) and at the display point (0.3, 10), on a grid
of cells of the half cylinder with speeds up to the number V2 of the paper.
Output: lifetimes.json with a_n for all n up to 200 and for selected larger n.
"""

import ctypes
import json
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
subprocess.run(
    [
        "cc",
        "-O2",
        "-shared",
        "-fPIC",
        "-o",
        os.path.join(HERE, "lifetimes.so"),
        os.path.join(HERE, "lifetimes.c"),
        "-lm",
    ],
    check=True,
)
LIB = ctypes.CDLL(os.path.join(HERE, "lifetimes.so"))
D, P = ctypes.c_double, ctypes.POINTER(ctypes.c_double)
LIB.grid.argtypes = [D, D, D, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long, P]


def main():
    out = {}
    for b, k, nq, nu, nmax in ((0.4, 2.0, 4000, 10000, 20000), (0.3, 10.0, 2400, 5000, 5000)):
        v1 = max(2 * k / b, np.sqrt(2 * (1 + b) * k / b))
        v2 = v1 + 3 * (1 + b) * k / v1
        cnt = np.zeros(nmax + 1)
        LIB.grid(b, k, v2, nq, 0, nu, nu, nmax, cnt.ctypes.data_as(P))
        cell = 2 * k / nq * v2 / nu
        a = cnt[::-1].cumsum()[::-1] * cell
        sel = [
            n
            for n in (0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 70, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
            if n <= nmax
        ]
        print("beta %.2f kappa %.1f V2 %.4f cells %d x %d of area %.2e" % (b, k, v2, nq, nu, cell))
        for n in sel:
            print("   n %6d  a_n %.5f" % (n, a[n]))
        d = a[:-1] - a[1:]
        out["%g %g" % (b, k)] = {
            "V2": v2,
            "cell": cell,
            "n": sel,
            "a": [a[n] for n in sel],
            "first": a[:201].tolist(),
        }
        print("   convex on the grid up to n = 12:", bool(np.all(np.diff(d[:12]) <= 0)), flush=True)
        json.dump(out, open(os.path.join(HERE, "lifetimes.json"), "w"))


if __name__ == "__main__":
    main()
