#!/usr/bin/env python3
"""Table of the area law: areas of the island near S_1 divided by the area of the pendulum well.
Runs the C program islands (grid of 400 x 400 initial states, 3,000 flights; and bisection on 360 rays for wide gaps).
"""

import subprocess, sys, math
from concurrent.futures import ThreadPoolExecutor
from scipy.integrate import quad
from scipy.optimize import brentq


def well(beta, kappa):
    b = math.pi * beta / 2
    ph = math.asin(b)
    f = lambda x: math.cos(ph) + b * ph - math.cos(x) - b * x
    # integrand between its maximum at the saddle (double zero) and the turning point
    top = brentq(f, math.pi - ph + 1e-9, 12) if f(math.pi - ph) > 0 else None
    # f vanishes doubly at ph, is positive in between
    x1 = math.pi - ph
    top = brentq(f, x1, x1 + 12)
    g = lambda s: math.sqrt(max(f(ph + (top - ph) * (1 - s * s)), 0.0)) * 2 * s * (top - ph)
    I = quad(g, 0, 1, epsabs=1e-13, epsrel=1e-13, limit=400)[0]
    return 4 / math.pi**2 * kappa**1.5 * I


def run(args):
    return subprocess.run(["./islands"] + [str(a) for a in args], capture_output=True, text=True).stdout.split()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "grid":
        jobs = [
            ("well", b, k, int(sys.argv[2]), int(sys.argv[3]))
            for k in (8, 12, 16, 20, 30, 50, 80, 130, 200)
            for b in (0.1, 0.3, 0.5)
        ]
    else:
        jobs = [
            ("ray", b, k, int(sys.argv[2]), int(sys.argv[3]))
            for k in (50, 80, 130, 200, 320, 500)
            for b in (0.1, 0.3, 0.5)
        ]
    with ThreadPoolExecutor(2) as ex:
        for r in ex.map(run, jobs):
            b, k, n, N, a = float(r[0]), float(r[1]), int(r[2]), int(r[3]), float(r[4])
            w = well(b, k)
            print(
                "%s beta %.1f kappa %5g  n %d N %d  area %.6f well %.6f ratio %.5f  (ratio-1)*kappa %.4f"
                % (mode, b, k, n, N, a, w, a / w, (a / w - 1) * k),
                flush=True,
            )
