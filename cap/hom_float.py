"""Search in floating point for homoclinic orbits of the saddle S1 (no part of a proof).

The points S1 + eps*s*e_u of the unstable eigenline are followed for s in a fundamental domain [s0, lambda_u s0).  After its excursion an orbit
that comes back near S1 leaves again on one side or on the other; where the side changes with s there is a homoclinic orbit, and
bisection gives the number s_*.  In the coordinates z = S1 + a e_u + b e_s the program prints the sign eps, the number s_*, the
index j0 of the last point of the orbit with 0.2 rho <= |a| <= 0.75 rho, and the index jr of the first point after the excursion with
|a| < 0.5 rho and |b| < 0.6 rho.

Run:  python3 hom_float.py [beta kappa]        (without arguments: the eleven points of Table 24)
"""

import math
import os
import sys

import numpy as np
from numba import njit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import vio
from vmap import symmetric_state

POINTS = [
    (0.36, 2.2),
    (0.38, 2.0),
    (0.38, 2.1),
    (0.38, 2.2),
    (0.39, 2.0),
    (0.39, 2.1),
    (0.40, 2.0),
    (0.41, 2.0),
    (0.42, 2.0),
    (0.44, 1.8),
    (0.44, 2.0),
]
RHO, NMAX = 1e-3, 60


def saddle(beta, kappa):
    """parameters, the point S1, its unstable multiplier and unit eigenvectors as columns"""
    p = vio.par(beta, kappa)
    z = vio.newton(p, symmetric_state(beta, kappa))
    _, D, _ = vio.dstrobe(p, z)
    t = D[0, 0] + D[1, 1]
    lam = 0.5 * (t + math.sqrt(t * t - 4))
    P = np.array([[D[0, 1], D[0, 1]], [lam - D[0, 0], 1 / lam - D[0, 0]]])
    P /= np.hypot(P[0], P[1])
    return p, z, lam, P * np.where(P[0] < 0, -1, 1)


@njit(cache=True)
def follow(p, z0, P, Pi, start, orbit):
    """orbit of a point of the unstable eigenline in the coordinates (a, b); returns the index of its last point"""
    T = 2 * math.pi / p[1]
    log, D, n = np.zeros((0, 4)), np.zeros((2, 2)), np.zeros(8)
    x, v = z0[0] + start * P[0, 0], z0[1] + start * P[1, 0]
    orbit[0, 0], orbit[0, 1] = start, 0.0
    for i in range(1, orbit.shape[0]):
        n[6] = n[7] = 1e300
        x, v, _ = vio.core(p, 0.0, x, v, T, D, n, log)
        if n[6] < T:
            return -i  # the velocity vanished
        dx, dv = x - z0[0], v - z0[1]
        a, b = Pi[0, 0] * dx + Pi[0, 1] * dv, Pi[1, 0] * dx + Pi[1, 1] * dv
        orbit[i, 0], orbit[i, 1] = a, b
    return orbit.shape[0] - 1


def side(orbit, last):
    """index of the closest return after the excursion and the side of the stable manifold on which the orbit leaves again"""
    far = np.hypot(orbit[: last + 1, 0], orbit[: last + 1, 1])
    out = np.nonzero(far > 0.12)[0]
    if len(out) == 0:
        return None
    back = np.nonzero(far[out[0] :] < 0.03)[0]
    if len(back) == 0:
        return None
    i = out[0] + back[0]
    while i < last and far[i] < 0.03 and abs(orbit[i, 0]) < 0.02:
        i += 1
    return out[0] + back[0], math.copysign(1.0, orbit[i, 0])


def search(beta, kappa, s0=1e-8, grid=6000):
    p, z, lam, P = saddle(beta, kappa)
    Pi = np.linalg.inv(P)
    found = []
    orbit = np.zeros((NMAX, 2))

    def look(eps, s):
        last = follow(p, z, P, Pi, eps * s, orbit)
        return side(orbit, abs(last) - (last < 0))

    for eps in (-1, 1):
        S = s0 * lam ** (np.arange(grid + 1) / grid)
        prev = None
        for s in S:
            q = look(eps, s)
            if q and prev and q[1] != prev[1][1] and abs(q[0] - prev[1][0]) <= 1:
                a, b = prev[0], s
                for _ in range(60):
                    m = 0.5 * (a + b)
                    r = look(eps, m)
                    if r is None:
                        break
                    if r[1] == prev[1][1]:
                        a = m
                    else:
                        b = m
                m = 0.5 * (a + b)
                if look(eps, m):
                    inside = [
                        i
                        for i in range(NMAX)
                        if 0.2 * RHO <= abs(orbit[i, 0]) <= 0.75 * RHO and abs(orbit[i, 1]) < 1e-5
                    ]
                    j0 = [i for i in inside if i < q[0]]
                    jr = [
                        i for i in range(q[0], NMAX) if abs(orbit[i, 0]) < 0.5 * RHO and abs(orbit[i, 1]) < 0.6 * RHO
                    ]
                    if j0 and jr:
                        found.append((eps, m, j0[-1], jr[0], abs(orbit[j0[-1], 0]) / RHO))
            prev = (s, q) if q else None
    return lam, found


def main(args):
    pts = [(float(args[0]), float(args[1]))] if len(args) == 2 else POINTS
    for b, k in pts:
        lam, found = search(b, k)
        print("beta = %.2f, kappa = %.1f, lambda_u = %.6f: %d homoclinic orbits" % (b, k, lam, len(found)))
        for f in sorted(found, key=lambda f: f[3] - f[2])[:6]:
            print("   eps = %+d   s_* = %.12e   j0 = %d   jr = %d   |a(zeta_j0)| = %.3f rho" % f)


if __name__ == "__main__":
    main(sys.argv[1:])
