"""Areas of the two islands at the reference point: states around A and A' without velocity zero during 500 and 20,000 periods, on grids of
360 x 360 states (Section 12.3).  Run:  python3 island_grids.py"""

import sys
import time

import numpy as np
import vio
from grid import centers
from numba import njit, prange

WINDOWS = {"A": (0.0, 0.21, 0.488, 0.612), "A'": (0.485, 0.655, 1.005, 1.130)}


@njit(cache=True, parallel=True)
def life(p, xs, vs, n):
    """number of periods without velocity zero, at most n"""
    T = 2 * np.pi / p[1]
    out = np.empty((len(vs), len(xs)), np.int64)
    for i in prange(len(vs)):
        c, log, D = np.zeros(8), np.zeros((0, 4)), np.zeros((2, 2))
        for j in range(len(xs)):
            x, v, k = xs[j], vs[i], 0
            while k < n:
                c[:] = 0.0
                c[6] = c[7] = 1e300
                x, v, _ = vio.core(p, 0.0, x, v, T, D, c, log)
                if c[6] < 1e299:
                    break
                k += 1
            out[i, j] = k
    return out


def main(m=360):
    p = vio.par(0.4, 2.0)
    for name, (a, b, c, d) in WINDOWS.items():
        cell = (b - a) * (d - c) / m**2
        for n in (500, 20_000):
            t = time.time()
            k = life(p, centers(a, b, m), centers(c, d, m), n)
            alive = k == n
            edge = alive[0].any() or alive[-1].any() or alive[:, 0].any() or alive[:, -1].any()
            print(
                "island of %-2s: area of the states without velocity zero during %6d periods: %.5f%s (%.0f s)"
                % (name, n, alive.sum() * cell, "  (touches the window)" if edge else "", time.time() - t)
            )


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:2]))
