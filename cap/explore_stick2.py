"""The odd periods of the stick map along the segments kappa = 2 and kappa = 2.1 (floating point, no part of a proof).

The program lists the smallest odd period for small steps of the friction and finds by bisection the friction at which the two last orbits
of period three merge.  For kappa = 2 this is the value of Theorem 12.6(e).  Run:  python3 explore_stick2.py"""

import numpy as np
from explore_stick import look
from stick_float import critical, power, shifts
from stickmap import gamma
from vio import par


def has_three(beta, kappa):
    """whether Gamma^3 - id has a zero away from the fixed point, on fine grids around its extrema"""
    p = par(beta, kappa)
    c, m = critical(p, p[3])
    x = np.linspace(m, gamma(p, m)[0], 6001)
    f = lambda s: power(p, s, 3) - s
    d = shifts(p, x, 3)
    zeros = [0.5 * (x[i] + x[i + 1]) for i in np.nonzero(d[:-1] * d[1:] <= 0)[0]]
    if any(abs(gamma(p, z)[0] - z) > 1e-3 for z in zeros):
        return True
    for i in range(1, len(x) - 1):  # extrema of |f| that may hide two close zeros
        if abs(d[i]) < abs(d[i - 1]) and abs(d[i]) <= abs(d[i + 1]) and d[i - 1] * d[i + 1] > 0:
            a, b, s = x[i - 1], x[i + 1], np.sign(d[i])
            g = 0.5 * (5**0.5 - 1)
            for _ in range(70):
                u, v = b - g * (b - a), a + g * (b - a)
                if s * f(u) < s * f(v):
                    b = v
                else:
                    a = u
            if s * f(0.5 * (a + b)) <= 0:
                return True
    return False


def main():
    for kappa in (2.0, 2.1):
        row = []
        for beta in np.arange(0.38, 0.4101, 0.0025):
            q = look(float(beta), kappa, 3000)
            row.append("%.4f: %s" % (beta, (q[4] or "none") if q else "no interval"))
        print("kappa = %.1f, smallest odd period among 3, 5, 7:  %s" % (kappa, "; ".join(row)))
    for kappa, a, b in ((2.0, 0.390, 0.393), (2.1, 0.380, 0.390)):
        for _ in range(34):
            m = 0.5 * (a + b)
            if has_three(m, kappa):
                a = m
            else:
                b = m
        print("kappa = %.1f: the last two orbits of period three merge at beta = %.9f" % (kappa, 0.5 * (a + b)))


if __name__ == "__main__":
    main()
