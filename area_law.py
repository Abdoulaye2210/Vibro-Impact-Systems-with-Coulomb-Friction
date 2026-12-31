"""The area law of Theorem 10.2 against the area of the island of S1 (Table 7, Section 10).

1. The states without velocity zero during 3,000 flights, counted on grids of 400 x 400 and 283 x 283 points in the plane (phi, E) for
   kappa <= 50, and found by bisection on 720 rays from S1 for wider gaps; divided by A = (4/pi^2) kappa^(3/2) I(pi beta/2).
2. The same ratio in the stroboscopic plane at beta = 0.3 for kappa = 20, 50, 100: 600 x 600 states for each sign of the velocity, 1,500
   periods.  Run:  python3 area_law.py"""

import math
import sys
import time

import numpy as np
import redmap
import vio
from grid import centers
from island_grids import life
from numba import njit, prange
from scipy.integrate import quad
from scipy.optimize import brentq


def well(b):
    """the integral I(b) of the theorem"""
    h = math.asin(b)
    top = math.cos(h) + b * h
    t = brentq(lambda y: top - math.cos(y) - b * y, h + 1e-6, 2 * math.pi - h)
    f = lambda q: math.sqrt(max(0.0, top - math.cos(q) - b * q))
    m = 0.5 * (h + t)
    # the substitutions remove the square-root ends
    left = quad(lambda s: f(h + s * s) * 2 * s, 0, math.sqrt(m - h), epsabs=1e-12)[0]
    right = quad(lambda s: f(t - s * s) * 2 * s, 0, math.sqrt(t - m), epsabs=1e-12)[0]
    return left + right


def law(beta, kappa):
    return 4 / math.pi**2 * kappa**1.5 * well(math.pi * beta / 2)


def box(beta, kappa):
    """box around the pendulum well in the plane (phi, W)"""
    ph1 = math.asin(math.pi * beta / 2)
    ph2 = math.pi - ph1
    V = lambda q: -2 * math.cos(q) - math.pi * beta * q
    lo = brentq(lambda q: V(q) - V(ph2), ph1 - math.pi - 1.5, ph1 - 1e-6)
    P = math.sqrt(2 * (V(ph2) - V(ph1))) / math.pi
    W0 = kappa / math.pi
    dW = math.sqrt(kappa) * P + 2 / math.pi
    return lo - 0.25, ph2 + 0.25, W0 - 1.12 * dW, W0 + 1.12 * dW


def by_grid(beta, kappa, m, n=3000):
    a, b, c, d = box(beta, kappa)
    c = max(c, 1e-3)
    E = centers(0.5 * c * c, 0.5 * d * d, m)
    k = redmap.survive_grid(beta, kappa, centers(a, b, m), np.sqrt(2 * E), n)
    # the part connected with S1: other resonances lie outside the box
    return (k == n).mean() * (b - a) * 0.5 * (d * d - c * c)


@njit(cache=True, parallel=True)
def rays(beta, kappa, ph, E, sx, sy, first, m, n):
    """radius of the island on m rays from S1 in the scaled plane"""
    out = np.empty(m)
    for i in prange(m):
        t = first + 2 * math.pi * i / m
        r = 0.0
        step = 0.01
        # march outward until the first state that is lost, then bisect
        while True:
            q = r + step
            e = E + q * sy * math.sin(t)
            if e <= 0 or redmap.survive(beta, kappa, ph + q * sx * math.cos(t), math.sqrt(2 * e), n) < n:
                break
            r = q
        lo, hi = r, r + step
        for _ in range(16):
            q = 0.5 * (lo + hi)
            e = E + q * sy * math.sin(t)
            if redmap.survive(beta, kappa, ph + q * sx * math.cos(t), math.sqrt(2 * e), n) < n:
                hi = q
            else:
                lo = q
        out[i] = 0.5 * (lo + hi)
    return out


def by_rays(beta, kappa, m=720, n=3000):
    ph, W = redmap.S(beta, kappa, 1)
    ph2, W2 = redmap.S(beta, kappa, 2)
    E = 0.5 * W * W
    sx, sy = 1.0, kappa**1.5 / math.pi
    first = math.atan2((0.5 * W2 * W2 - E) / sy, (ph2 - ph) / sx)
    r = rays(beta, kappa, ph, E, sx, sy, first, m, n)
    t = 2 * math.pi / m
    return 0.5 * math.sin(t) * float((r * np.roll(r, 1)).sum()) * sx * sy


def strobe_plane(beta, kappa, m=600, n=1500):
    p = vio.par(beta, kappa)
    top = (kappa + 2) / math.pi + math.sqrt(kappa) + 1
    area = 0.0
    for a, b in ((1e-3, top), (-top, -1e-3)):
        area += (life(p, centers(-kappa / 2, kappa / 2, m), centers(a, b, m), n) == n).mean() * kappa * (b - a)
    return area


def main(args):
    t = time.time()
    print("kappa   " + "".join("beta = %.1f (second grid)    " % b for b in (0.1, 0.3, 0.5)))
    for k in (8, 12, 16, 20, 30, 50, 80, 130, 200):
        row = []
        for b in (0.1, 0.3, 0.5):
            A = law(b, k)
            row.append(
                "%.3f (%.3f)              " % (by_grid(b, k, 400) / A, by_grid(b, k, 283) / A)
                if k <= 50
                else "%.3f                      " % (by_rays(b, k) / A)
            )
        print("%5d   %s" % (k, "".join(row)))
    print(
        "stroboscopic plane, beta = 0.3: "
        + ", ".join("kappa = %d: %.3f" % (k, strobe_plane(0.3, k) / law(0.3, k)) for k in (20, 50, 100))
    )
    print("area of the well at the display point: %.1f; %.0f s" % (law(0.3, 10.0), time.time() - t))


if __name__ == "__main__":
    main(sys.argv[1:])
