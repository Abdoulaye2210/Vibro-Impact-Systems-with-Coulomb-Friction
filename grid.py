"""Classification of initial states on a grid by the fate of their motion (Section 12.3, Figure 23(a)).

    0  the velocity does not vanish during N periods
    1  the motion ends on the sliding family: at the end it reverses twice per period and does not touch the walls
    2  the motion ends on an attractor with impacts and rests in the gap (at the reference point the stick attractor)
    3  any other motion

Run:  python3 grid.py            (reference point, 1000 x 1100 states of |x| <= 1, |v| <= 2.2, 400 periods; some minutes)
"""

import math
import sys
import time

import numpy as np
import vio
from numba import njit, prange

NAMES = ("no velocity zero", "sliding family", "attractor with impacts and rests", "other")


@njit(cache=True)
def fate(p, x, v, nmax, tail):
    """class of the state and the time of the first velocity zero in periods (nmax if there is none)"""
    T = 2 * math.pi / p[1]
    D, n, log = np.zeros((2, 2)), np.zeros(8), np.zeros((0, 4))
    first = -1.0
    quiet = 0
    for k in range(nmax):
        n[:] = 0.0
        n[6] = n[7] = 1e300
        x, v, _ = vio.core(p, 0.0, x, v, T, D, n, log)
        if first < 0 and n[6] < 1e299:
            first = k + n[6] / T
        hits = n[vio.RIGHT] + n[vio.LEFT]
        # the sliding family attracts every motion without impacts for a few periods
        if first >= 0 and hits == 0 and n[vio.REST] == 0:
            quiet += 1
            if quiet >= 12:
                return 1, first
        else:
            quiet = 0
        if first >= 0 and k > first + tail:
            return (2 if n[vio.REST] > 0 or hits > 0 else 3), first
    if first < 0:
        return 0, float(nmax)
    return 2, first


@njit(cache=True, parallel=True)
def classify(p, xs, vs, nmax, tail):
    kind, first = np.empty((len(vs), len(xs)), np.int8), np.empty((len(vs), len(xs)))
    for i in prange(len(vs)):
        for j in range(len(xs)):
            kind[i, j], first[i, j] = fate(p, xs[j], vs[i], nmax, tail)
    return kind, first


def centers(a, b, n):
    return a + (b - a) * (np.arange(n) + 0.5) / n


def shares(kind):
    return [float((kind == c).mean()) for c in range(4)]


def main(nx=1000, nv=1100):
    t = time.time()
    p = vio.par(0.4, 2.0)
    kind, first = classify(p, centers(-1, 1, nx), centers(-2.2, 2.2, nv), 400, 300)
    print("reference point, %d x %d states of |x| <= 1, |v| <= 2.2:" % (nx, nv))
    for name, s in zip(NAMES, shares(kind)):
        print("   %-34s %.3f percent" % (name, 100 * s))
    print(
        "first velocity zero within one period: %.1f percent; median time %.2f T; %.0f s"
        % (100 * (first < 1).mean(), np.median(first), time.time() - t)
    )


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
