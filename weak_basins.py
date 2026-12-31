"""Basins in the former island of A for small losses at the walls (Appendix M.3, Figure 30).

The states of a grid of the window 0.005 <= x <= 0.205, 0.497 <= v <= 0.607 are iterated until the velocity vanishes or the orbit has
settled on a periodic orbit, whose period is then determined.  Run:  python3 weak_basins.py [loss grid periods]
(without arguments: the grids 330 x 330 at the loss 1e-3 and 240 x 240 at the loss 2e-4)"""

import math
import sys
import time

import numpy as np
from grid import centers
from numba import njit, prange
from restitution import par
from vio import core

A1 = (0.5591632550, 1.0669700269)


@njit(cache=True, parallel=True)
def settle(p, xs, vs, n, longest):
    """0: the velocity vanishes; m > 0: the orbit has settled on an orbit of period m; -1: neither within n periods

    The state after n periods is compared with its next images; the distance to the periodic orbit then is below 2e-5.
    """
    T = 2 * math.pi / p[1]
    out, last = np.empty((len(vs), len(xs)), np.int64), np.empty((len(vs), len(xs), 2))
    for i in prange(len(vs)):
        D, c, log = np.zeros((2, 2)), np.zeros(8), np.zeros((0, 4))
        for j in range(len(xs)):
            x, v = xs[j], vs[i]
            c[:] = 0.0
            c[6] = c[7] = 1e300
            res = -1
            k = 0
            while k < n:
                step = min(500, n - k)
                for _ in range(step):
                    x, v, _ = core(p, 0.0, x, v, T, D, c, log)
                    if c[6] < 1e299:
                        break
                k += step
                if c[6] < 1e299:
                    res = 0
                    break
                y, w = x, v
                for m in range(1, longest + 1):
                    y, w, _ = core(p, 0.0, y, w, T, D, c, log)
                    if math.hypot(y - x, w - v) < 1e-6:
                        res = m
                        break
                if res > 0:
                    break
            out[i, j], last[i, j, 0], last[i, j, 1] = res, x, v
    return out, last


def run(loss, m, n):
    t = time.time()
    p = par(0.4, 2.0, 1 - loss)
    k, z = settle(p, centers(0.005, 0.205, m), centers(0.497, 0.607, m), n, 60)
    print("loss %.0e, %d x %d states, up to %d periods:" % (loss, m, m, n))
    near = np.hypot(z[..., 0] - A1[0], z[..., 1] - A1[1]) < 0.02
    print(
        "   velocity zero: %d; focus that continues A: %d; focus that continues A': %d; undecided: %d"
        % ((k == 0).sum(), ((k == 1) & ~near).sum(), ((k == 1) & near).sum(), (k == -1).sum())
    )
    for q in sorted(set(k[k > 1].tolist())):
        print("   sink of period %d: %d" % (q, (k == q).sum()))
    print("   %.0f s" % (time.time() - t))


def main(args):
    if args:
        run(float(args[0]), int(args[1]), int(args[2]))
        return
    run(1e-3, 330, 30_000)
    run(2e-4, 240, 100_000)


if __name__ == "__main__":
    main(sys.argv[1:])
