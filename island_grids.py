"""Areas of the two islands at the reference point: states around A and A' without velocity zero during 500 and 20,000 periods, on grids of
360 x 360 states (Section 12.3).

All states are followed for 500 periods.  For the longer time one orbit close to the edge of the island is computed first.  Its 20,000 points
fill a closed curve, which no other orbit crosses, and the states inside this curve are counted without following them one by one.
Run:  python3 island_grids.py"""

import sys
import time

import numpy as np
import vio
from grid import centers
from numba import njit, prange

WINDOWS = {"A": (-0.03, 0.25, 0.46, 0.64), "A'": (0.43, 0.67, 0.96, 1.20)}


@njit(cache=True)
def periods(p, x, v, n, points):
    """number of periods without velocity zero, at most n; the states after each period go to the rows of points"""
    T = 2 * np.pi / p[1]
    c, log, D = np.zeros(8), np.zeros((0, 4)), np.zeros((2, 2))
    for k in range(n):
        c[:] = 0.0
        c[6] = c[7] = 1e300
        x, v, _ = vio.core(p, 0.0, x, v, T, D, c, log)
        if c[6] < 1e299:
            return k
        if k < len(points):
            points[k, 0], points[k, 1] = x, v
    return n


@njit(cache=True, parallel=True)
def life(p, xs, vs, n):
    """number of periods without velocity zero, at most n, for the states of a grid"""
    out = np.empty((len(vs), len(xs)), np.int64)
    for i in prange(len(vs)):
        for j in range(len(xs)):
            out[i, j] = periods(p, xs[j], vs[i], n, np.zeros((0, 2)))
    return out


@njit(cache=True, parallel=True)
def follow(p, z, n):
    """the same for a list of states"""
    out = np.empty(len(z), np.int64)
    for i in prange(len(z)):
        out[i] = periods(p, z[i, 0], z[i, 1], n, np.zeros((0, 2)))
    return out


def inner_curve(p, z, n):
    """a closed curve inside the island with the states z: function that gives True for the states inside, and the size of the curve"""
    c = z.mean(0)
    L = np.linalg.inv(np.linalg.cholesky(np.cov(z.T)))  # makes the island round
    polar = lambda y: (np.arctan2(*((y - c) @ L.T).T[::-1]), np.linalg.norm((y - c) @ L.T, axis=1))
    # the edge of the island on the horizontal line through c
    line = c + np.outer(np.linspace(0, 0.15, 301), (1, 0))
    edge = line[np.argmin(follow(p, line, 2000) == 2000) - 1]
    for s in np.arange(0.99, 0.5, -0.01):
        y = np.empty((n, 2))
        if periods(p, *(c + s * (edge - c)), n, y) < n:
            continue
        t, q = polar(y)
        o = np.argsort(t)
        t, q = t[o], q[o]
        if np.abs(np.diff(q, append=q[0])).max() < 0.005 and np.diff(t).max() < 0.005:
            # the curve is a graph over the angle
            return lambda w: polar(w)[1] < 0.995 * np.interp(polar(w)[0], t, q, period=2 * np.pi), s
    raise RuntimeError("no closed curve found")


def main(m=360, n=20_000):
    p = vio.par(0.4, 2.0)
    for name, (a, b, c, d) in WINDOWS.items():
        cell = (b - a) * (d - c) / m**2
        t = time.time()
        xs, vs = centers(a, b, m), centers(c, d, m)
        alive = life(p, xs, vs, 500) == 500
        edge = alive[0].any() or alive[-1].any() or alive[:, 0].any() or alive[:, -1].any()
        i, j = np.nonzero(alive)
        z = np.stack([xs[j], vs[i]], 1)
        inside, s = inner_curve(p, z, n)
        k = inside(z)
        long = k.sum() + (follow(p, z[~k], n) == n).sum()
        print(
            "island of %-2s: area of the states without velocity zero during 500 periods %.5f%s, during %d periods %.5f"
            % (name, len(z) * cell, " (touches the window)" if edge else "", n, long * cell)
        )
        print(
            "   %d of %d states lie inside the closed curve (%.2f of the distance to the edge); %.0f s"
            % (k.sum(), len(z), s, time.time() - t)
        )


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
