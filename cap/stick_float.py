"""Floating-point search for the interval I, the critical point, the fixed point and the periodic orbits of the stick map (no part of a
proof).  cap_stick_param.py takes its choices from here.  Run:  python3 stick_float.py [beta kappa]"""

import math
import os
import sys

import numpy as np
from numba import njit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stickmap import gamma, minimum, root
from vio import par

# decimal end points of the invariant intervals of Table 25
INTERVALS = {
    ("0.38", "2.0"): ("-0.886071", "-0.513632"),
    ("0.39", "2.0"): ("-0.821159", "-0.488277"),
    ("0.40", "2.0"): ("-0.763929", "-0.438241"),
    ("0.41", "2.0"): ("-0.714274", "-0.366859"),
    ("0.38", "2.1"): ("-0.844098", "-0.364473"),
    ("0.39", "2.1"): ("-0.785754", "-0.325336"),
}


@njit(cache=True)
def power(p, x, n):
    for _ in range(n):
        x = gamma(p, x, 12)[0]
    return x


@njit(cache=True)
def shifts(p, x, n):
    """Gamma^n(x) - x on a grid"""
    return np.array([power(p, q, n) - q for q in x])


def critical(p, l):
    """interval around the minimum of the branch R, L, R, reversal, stick that contains its image"""
    rows = [(q, *gamma(p, q, 12)) for q in np.linspace(l + 1e-6, 0.0, 4001)]
    good, v = zip(*[(r[0], r[1]) for r in rows if r[3:] == (3, 3, 1)])
    i = int(np.argmin(v))
    return minimum(p, good[max(i - 2, 0)], good[min(i + 2, len(good) - 1)])


def choose_interval(beta, kappa):
    """decimal end points: the interval [Gamma(c), Gamma^2(c)], c the critical point, enlarged a little and rounded outward"""
    if (beta, kappa) in INTERVALS:
        return INTERVALS[beta, kappa]
    p = par(float(beta), float(kappa))
    _, m = critical(p, p[3])
    top = gamma(p, m)[0]
    lo = math.floor((m - 2e-5 * (top - m)) * 1e6) / 1e6
    return "%.6f" % lo, "%.6f" % (math.ceil((gamma(p, lo)[0] + 4e-6) * 1e6) / 1e6)


def periodic_points(p, lo, hi, n, grid=20000):
    """points of minimal period n (prime) in [lo, hi], by the changes of sign of Gamma^n - id on a grid"""
    x = np.linspace(lo, hi, grid)
    d = shifts(p, x, n)
    out = []
    for i in np.nonzero(d[:-1] * d[1:] < 0)[0]:
        y = root(lambda q: power(p, q, n) - q, x[i], x[i + 1])
        if abs(power(p, y, n) - y) < 1e-9 and abs(gamma(p, y)[0] - y) > 1e-6:
            out.append(y)
    return out


def main(args):
    pts = [tuple(args[:2])] if len(args) >= 2 else list(INTERVALS)
    for beta, kappa in pts:
        p = par(float(beta), float(kappa))
        c, m = critical(p, p[3])
        lo, hi = choose_interval(beta, kappa)
        fix = root(lambda s: gamma(p, s)[0] - s, float(lo), c)
        print(
            "beta = %s, kappa = %s: c = %.8f, Gamma(c) = %.8f, Gamma^2(c) = %.8f, I = [%s, %s], fixed point %.12f, Gamma' = %.6f"
            % (beta, kappa, c, m, gamma(p, m)[0], lo, hi, fix, gamma(p, fix)[1])
        )
        for n in (3, 5, 7):
            y = periodic_points(p, float(lo), float(hi), n)
            print("   period %d: %s" % (n, ", ".join("%.12f" % q for q in y[:14]) if y else "none"))


if __name__ == "__main__":
    main(sys.argv[1:])
