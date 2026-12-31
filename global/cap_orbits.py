"""Computer-assisted proof of locked motions of higher type and of the islands around them (Theorem on finite gaps).

For a type q = p/r of order m (r if p and r are odd, 2r otherwise) and parameters (beta, kappa) the program encloses a periodic orbit
(phi_i, W_i), i = 0..m-1, of the reduced map g with m crossings in m q half periods.  The unknowns are the reduced phases; the equations say
that the speed of the arrival is the speed of the next departure.  The interval Newton method (Krawczyk form with an approximate inverse) proves
that a solution exists and is unique in the box.  The minimum of the speed on every flight is enclosed at the critical points of the speed, so
that the motion has no velocity zero.  The jets of the m flights then give the multiplier and the first Birkhoff coefficient b1 of g^m.

Units F = omega = 1.  Ball arithmetic of python-flint, 300 bits, module balljet.
Run:  python3 cap_orbits.py > ../logs/cap_orbits.log
"""

import math, sys
from flint import arb, arb_mat, fmpq
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kam"))  # balljet.py
from balljet import *

PI = arb.pi()


def order(p, r):
    return r if (p * r) % 2 else 2 * r


def speeds(ph, i, m, al, beta, kappa):
    """flight i -> i+1: crossing time, departure speed, arrival speed"""
    P = lambda j: ph[j % m] + al * m * (j // m)
    t = P(i + 1) - P(i) + PI
    c = (kappa + P(i).cos() + P(i + 1).cos()) / t
    return t, c - P(i).sin() + beta * t / 2, c + P(i + 1).sin() - beta * t / 2


def residual(ph, m, al, beta, kappa):
    s = [speeds(ph, i, m, al, beta, kappa) for i in range(m)]
    return [s[(i - 1) % m][2] - s[i][1] for i in range(m)]


def jacobian(ph, m, al, beta, kappa):
    """derivatives of the residuals; every flight depends on two phases"""
    J = [[arb(0)] * m for _ in range(m)]
    P = lambda j: ph[j % m] + al * m * (j // m)
    for i in range(m):  # flight i -> i+1
        a, b = P(i), P(i + 1)
        t = b - a + PI
        C = kappa + a.cos() + b.cos()
        # c = C/t : derivatives with respect to a and b
        ca = -a.sin() / t + C / (t * t)
        cb = -b.sin() / t - C / (t * t)
        da, db = ca - a.cos() - beta / 2, cb + beta / 2  # departure speed c - sin a + beta t/2
        aa, ab = ca + beta / 2, cb + b.cos() - beta / 2  # arrival speed   c + sin b - beta t/2
        j = (i + 1) % m
        J[i][i] = J[i][i] - da
        J[i][j] = J[i][j] - db  # residual i   = arrival(i-1) - departure(i)
        J[j][i] = J[j][i] + aa
        J[j][j] = J[j][j] + ab  # residual i+1 = arrival(i) - departure(i+1)
    return J


def newton_float(ph, m, al, beta, kappa, n=60):
    import mpmath as mp

    mp.mp.prec = 260
    x = [mp.mpf(v) for v in ph]
    A = lambda v: arb(mp.nstr(v, 75))
    for _ in range(n):
        X = [arb(A(v).mid()) for v in x]
        f = residual(X, m, al, beta, kappa)
        J = jacobian(X, m, al, beta, kappa)
        M = arb_mat(m, m, [J[i][j] for i in range(m) for j in range(m)])
        b = arb_mat(m, 1, f)
        d = M.solve(b)
        s = max(abs(float(d[i, 0])) for i in range(m))
        fac = 1.0 if s < 0.3 else 0.3 / s
        x = [x[i] - mp.mpf(fac) * mp.mpf(d[i, 0].mid().str(75, radius=False)) for i in range(m)]
        if s < 1e-60:
            break
    return [arb(A(v).mid()) for v in x]


def krawczyk(x0, m, al, beta, kappa, rad):
    X = [v + arb(0, rad) for v in x0]
    J = jacobian(X, m, al, beta, kappa)
    J0 = jacobian(x0, m, al, beta, kappa)
    C = arb_mat(m, m, [J0[i][j] for i in range(m) for j in range(m)]).inv()
    C = arb_mat(m, m, [arb(C[i, j].mid()) for i in range(m) for j in range(m)])
    f = arb_mat(m, 1, residual(x0, m, al, beta, kappa))
    R = C * arb_mat(m, m, [J[i][j] for i in range(m) for j in range(m)])
    Cf = C * f
    out = []
    ok = True
    for i in range(m):
        s = arb(0)
        for j in range(m):
            e = (arb(1) if i == j else arb(0)) - R[i, j]
            s += e * arb(0, rad)
        v = x0[i] - Cf[i, 0] + s
        ok = ok and X[i].contains_interior(v)
        out.append(v)
    return out, ok


def min_speed(phi, W, t, beta):
    """rigorous lower bound of the speed W - sin(phi+s) + sin(phi) - beta s for 0 <= s <= t"""
    c = (-beta).acos()
    cand = [arb(0), t]
    for n in range(-3, 40):
        for u in (c + 2 * n * PI, -c + 2 * n * PI):
            s = u - phi
            if not (s < 0 or s > t):
                cand.append(s)
    m = None
    for s in cand:
        v = lo(W - (phi + s).sin() + phi.sin() - beta * s)
        m = v if m is None else m.min(v)
    return m


def flight_jet(phi, W, beta, kappa, th0):
    F = lambda th: W * th + jcos(phi + th) - jcos(phi) + th * jsin(phi) - th * th * (beta / 2) - kappa
    dF = lambda th: W - jsin(phi + th) + jsin(phi) - th * beta
    th = implicit_time(F, dF, th0)
    return th, dF(th)


def certify(p, r, beta_s, kappa_s, start):
    m = order(p, r)
    beta = arb(beta_s)
    kappa = arb(kappa_s)
    al = PI * p / r - PI
    x0 = newton_float(start, m, al, beta, kappa)
    box, ok = krawczyk(x0, m, al, beta, kappa, arb("1e-20"))
    print("type q = %d/%d, order m = %d, beta = %s, kappa = %s" % (p, r, m, beta_s, kappa_s))
    print("  exactly one orbit in the box of radius 1e-20: %s" % ok)
    sp = [speeds(box, i, m, al, beta, kappa) for i in range(m)]
    P = lambda j: box[j % m] + al * m * (j // m)
    mins = [min_speed(P(i), sp[i][1], sp[i][0], beta) for i in range(m)]
    tot = sum((s[0] for s in sp), arb(0)) / PI
    print("  phases %s" % ", ".join(dec(b, 15) for b in box))
    print("  speeds %s" % ", ".join(dec(s[1], 15) for s in sp))
    print("  crossing times / pi %s, sum %s" % (", ".join(dec(s[0] / PI, 10) for s in sp), dec(tot, 10)))
    print(
        "  smallest speed on the flights >= %s, no velocity zero: %s"
        % (down(min(mins, key=float), 6), all(v > 0 for v in mins))
    )
    phi = Jet.var(0, box[0])
    W = jsqrt(Jet.var(1, sp[0][1] * sp[0][1] / 2) * 2)
    for i in range(m):
        th, W = flight_jet(phi, W, beta, kappa, sp[i][0])
        phi = phi + th - PI
    G = [phi - box[0] - al * m, W * W * arb("0.5") - sp[0][1] * sp[0][1] / 2]
    tr = G[0][(1, 0)] + G[1][(0, 1)]
    print("  trace of D g^m in %s" % dec(tr, 14))
    if abs(tr) < 2:
        R = birkhoff5(G)
        print(
            "  elliptic, theta/(2 pi) in %s, |lambda^3-1| >= %s, |lambda^4-1| >= %s, b1 in %s, b1 != 0: %s"
            % (
                dec(R["theta"] / (2 * PI), 12),
                down(R["nonres"][3], 5),
                down(R["nonres"][4], 5),
                dec(R["b1"], 12),
                not R["b1"].contains(0),
            )
        )
    return ok


CASES = [
    (3, 1, "0.1", "60"),
    (2, 1, "0.2", "12"),
    (2, 1, "0.05", "40"),
    (5, 3, "0.02", "50"),
    (5, 3, "0.12", "9"),
    (7, 3, "0.02", "60"),
    (3, 2, "0.005", "60"),
    (4, 3, "0.001", "80"),
    (1, 3, "0.005", "0.8"),
    (1, 2, "0.0001", "4"),
    (2, 1, "0.1", "14"),
    (5, 3, "0.1", "14"),
    (3, 1, "0.1", "14"),
]
if __name__ == "__main__":
    print("ball arithmetic with %d bits; Taylor degree %d" % (ctx.prec, Jet.N))
    import json, os

    starts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "orbit_starts.json")))
    for p, r, b, k in CASES:
        for st in starts["%d/%d %s %s" % (p, r, b, k)]:
            certify(p, r, b, k, st)
