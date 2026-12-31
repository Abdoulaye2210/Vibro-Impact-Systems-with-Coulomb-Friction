"""Largest Lyapunov exponent of the stroboscopic map on the stick attractor at the reference point (Section 12.3).

A tangent vector is carried through all events along eight orbits of 400,000 periods; one step of the stick map takes a period and a
half, so that the result is two thirds of the mean of log|Gamma'|.  Run:  python3 stick_lyapunov.py"""

import math

import numpy as np
import vio
from numba import njit


@njit(cache=True)
def exponent(p, x, v, n, skip):
    T = 2 * math.pi / p[1]
    D, c, log = np.eye(2), np.zeros(8), np.zeros((0, 4))
    # the tangent vector is carried between the times of the stroboscope; it stays nonzero, since a stick keeps the position
    a, b, s = 1.0, 0.0, 0.0
    for k in range(skip + n):
        D[0, 0] = D[1, 1] = 1.0
        D[0, 1] = D[1, 0] = 0.0
        x, v, _ = vio.core(p, 0.0, x, v, T, D, c, log)
        a, b = D[0, 0] * a + D[0, 1] * b, D[1, 0] * a + D[1, 1] * b
        r = math.hypot(a, b)
        a, b = a / r, b / r
        if k >= skip:
            s += math.log(r)
    return s / n


def main(n=400_000):
    p = vio.par(0.4, 2.0)
    q = []
    for x in (1.0, 0.3, 0.5, -0.4, 0.62, -0.75, 0.1, 0.9):
        z = vio.strobe(p, (x, 0.0), 50)
        q.append(exponent(p, z[0], z[1], n, 100))
    print("eight orbits of %d periods: %s" % (n, " ".join("%.4f" % s for s in q)))
    print("mean %.4f per period; 0.345/1.5 = %.4f" % (np.mean(q), 0.345 / 1.5))


if __name__ == "__main__":
    main()
