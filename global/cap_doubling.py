"""Computer-assisted proof of the motions of period 2T that bifurcate from the asymmetric motion A (Section on the period doubling of A).

At given parameters (beta, kappa) with kappa < kappa_pd(beta) the program encloses an orbit of period four of the reduced map g near the
two-cycle A, that is a zero-free motion of period 2T with four impacts, proves that its minimal period is four, that its velocity has no zero,
and encloses the trace of D g^4 and the first Birkhoff coefficient b1 of g^4.  The method is that of cap_orbits.py.

Units F = omega = 1.  Ball arithmetic of python-flint, module balljet.
Run:  python3 cap_doubling.py > ../logs/cap_doubling.log
"""

import math
from flint import arb
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kam"))  # balljet.py
from balljet import *
from cap_orbits import speeds, newton_float, krawczyk, min_speed, flight_jet, PI

CASES = [
    ("0.42", "1.78"),
    ("0.45", "1.68"),
    ("0.5", "1.49"),
    ("0.5", "1.48"),
    ("0.5", "1.465"),
    ("0.55", "1.21"),
    ("0.57", "1.08"),
]


def two_cycle(beta, kappa):
    """phases psi + r, psi - r of A in floating point"""
    K = lambda r: math.pi**2 * math.sin(r) / (2 * r) - 2 * math.cos(r) - 2 * r * math.sin(r)
    psi = lambda r: math.asin(math.pi * beta / (2 * math.cos(r)))
    f = lambda r: math.cos(psi(r)) * K(r) - kappa
    a, b = 1e-6, math.acos(math.pi * beta / 2) - 1e-12
    for _ in range(200):
        c = (a + b) / 2
        if f(c) > 0:
            a = c
        else:
            b = c
    return psi(a), a


def certify(beta_s, kappa_s):
    m = 4
    al = arb(0)
    beta = arb(beta_s)
    kappa = arb(kappa_s)
    psi, r = two_cycle(float(beta_s), float(kappa_s))
    p = [psi + r, psi - r]
    best = None
    for x in [0.01 * j for j in range(1, 40)]:
        try:
            y = newton_float([p[0] + x, p[1] - x, p[0] - x, p[1] + x], m, al, beta, kappa)
        except Exception:
            continue
        v = [float(t) for t in y]
        if abs(v[0] - v[2]) > 1e-3 and max(abs(v[j] - p[j % 2]) for j in range(4)) < 0.6:
            sp = [speeds(y, i, m, al, beta, kappa) for i in range(m)]
            if min(float(min_speed(y[i], sp[i][1], sp[i][0], beta)) for i in range(m)) > 0:
                best = y
                break
    print("beta = %s, kappa = %s, two-cycle A with phases %.9f, %.9f" % (beta_s, kappa_s, p[0], p[1]))
    if best is None:
        print("  no orbit of period four found")
        return False
    box, ok = krawczyk(best, m, al, beta, kappa, arb("1e-20"))
    print(
        "  exactly one orbit in the box of radius 1e-20: %s; minimal period four: %s"
        % (ok, bool(abs(box[0] - box[2]) > arb("1e-3")))
    )
    sp = [speeds(box, i, m, al, beta, kappa) for i in range(m)]
    mins = [min_speed(box[i], sp[i][1], sp[i][0], beta) for i in range(m)]
    print("  phases %s" % ", ".join(dec(b, 12) for b in box))
    print("  speeds %s" % ", ".join(dec(s[1], 12) for s in sp))
    print(
        "  smallest speed on the flights >= %s, no velocity zero: %s"
        % (down(min(mins, key=float), 5), all(v > 0 for v in mins))
    )
    phi = Jet.var(0, box[0])
    W = jsqrt(Jet.var(1, sp[0][1] * sp[0][1] / 2) * 2)
    for i in range(m):
        th, W = flight_jet(phi, W, beta, kappa, sp[i][0])
        phi = phi + th - PI
    G = [phi - box[0], W * W * arb("0.5") - sp[0][1] * sp[0][1] / 2]
    tr = G[0][(1, 0)] + G[1][(0, 1)]
    print("  trace of D g^4 in %s" % dec(tr, 12))
    if abs(tr) < 2:
        R = birkhoff5(G)
        print(
            "  elliptic, theta/(2 pi) in %s, |lambda^3-1| >= %s, |lambda^4-1| >= %s, b1 in %s, b1 != 0: %s"
            % (
                dec(R["theta"] / (2 * PI), 10),
                down(R["nonres"][3], 5),
                down(R["nonres"][4], 5),
                dec(R["b1"], 10),
                not R["b1"].contains(0),
            )
        )
    return ok


if __name__ == "__main__":
    print("ball arithmetic with %d bits; Taylor degree %d" % (ctx.prec, Jet.N))
    for b, k in CASES:
        certify(b, k)
