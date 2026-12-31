"""The stick map at a given parameter point: the inequalities behind Theorem O.2.

Arguments: beta kappa.  The interval I, the fixed point and the periodic orbit are found in floating point (stick_float.py) and then
certified in ball arithmetic with the functions of cap_stick.py.  Run:  python3 cap_stick_param.py 0.38 2.1"""

import math
import sys
import time

from cap_stick import cover, exclude_three, fixed_point, need, periodic
from fmtexact import interval, up
from stick_float import choose_interval, critical, par, periodic_points, root
from stickmap import gamma
from vmap import System, arb


def growth(n):
    """largest root of x^n - 2 x^(n-2) - 1 by bisection, rounded down to six decimals"""
    a, b = 1.0, 2.0
    for _ in range(60):
        m = 0.5 * (a + b)
        if m**n - 2 * m ** (n - 2) - 1 > 0:
            b = m
        else:
            a = m
    return math.floor(a * 1e6) / 1e6


def main(beta, kappa):
    t = time.time()
    S, p = System(beta, kappa), par(float(beta), float(kappa))
    lo, hi = choose_interval(beta, kappa)
    print(
        "(beta, kappa) = (%s, %s), F = omega = 1, l = -kappa/2, r = kappa/2; I = [%s, %s]; 200 bits"
        % (beta, kappa, lo, hi)
    )
    a, b = arb(lo), arb(hi)
    n, G, D, T, small = cover(S, a, b)
    need(G > a and G < b, "Gamma(I) in the interior of I")
    print(
        "(a) %d intervals (the smallest of length %s): impacts right, left, right, reversal, stick, release to the left"
        % (n, small.str(2, radius=False))
    )
    print(
        "    Gamma(I) in %s, |Gamma'| <= %s, the stick begins at a time in %s"
        % (interval(G, 7), up(D, 3), interval(T, 4))
    )
    c, _ = critical(p, p[3])
    q, dq = fixed_point(S, root(lambda s: gamma(p, s)[0] - s, float(lo), c))
    print("(b) p_* in %s, Gamma'(p_*) in %s" % (interval(q, 15), interval(dq, 7)))
    print("(c)", end=" ")
    for m in (3, 5, 7):
        y = periodic_points(p, float(lo), float(hi), m)
        if y:
            break
        print("no orbit of period %d found in floating point;" % m, end=" ")
    y = min(y)
    periodic(S, m, y)
    if m == 5:
        k, A, d = exclude_three(S, a, b, q)
        print(
            "(d) %d enclosures: Gamma^3 - id has no zero in I outside %s, where (Gamma^3)' - 1 in %s"
            % (k, interval(A, 8), interval(d, 4))
        )
    g = growth(m)
    print("(e) entropy at least log %.6f >= %.6f" % (g, math.floor(math.log(g) * 1e6) / 1e6))
    print("all inequalities hold; %.1f s" % (time.time() - t))
    print(
        "ROW %s %s [%s, %s] %s %d | %s %s %d %.12f"
        % (beta, kappa, lo, hi, interval(G, 7), n, q.str(12, radius=False), dq.str(7, radius=False), m, y)
    )


if __name__ == "__main__":
    main(*sys.argv[1:3])
