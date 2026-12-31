"""Shares of the long-time behaviors for random initial states at several parameter points (exploration).

For each point, 20,000 random states of the box |x| <= kappa/2, |v| <= 2 (kappa + 2)/pi are classified as in grid.py.
Run:  python3 explore_fate.py"""

import math

import numpy as np
import vio
from grid import fate
from numba import njit, prange

POINTS = (
    (0.4, 2.0),
    (0.45, 2.0),
    (0.5, 2.0),
    (0.3, 2.0),
    (0.4, 1.5),
    (0.4, 3.0),
    (0.3, 10.0),
    (0.1, 10.0),
    (0.6, 20.0),
    (0.7, 2.0),
)


@njit(cache=True, parallel=True)
def kinds(p, X, V, n, tail):
    out = np.empty(len(X), np.int8)
    for i in prange(len(X)):
        out[i] = fate(p, X[i], V[i], n, tail)[0]
    return out


def main(m=20_000):
    rng = np.random.default_rng(3)
    print(" beta  kappa   no velocity zero   sliding family   impacts and rests   other   (percent, 300 periods)")
    for b, k in POINTS:
        top = 2 * (k + 2) / math.pi
        q = kinds(vio.par(b, k), rng.uniform(-k / 2, k / 2, m), rng.uniform(-top, top, m), 300, 200)
        print("%5.2f  %5.1f   %10.2f %17.2f %17.2f %12.2f" % (b, k, *(100 * (q == c).mean() for c in range(4))))


if __name__ == "__main__":
    main()
