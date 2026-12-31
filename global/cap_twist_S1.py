"""Computer-assisted part of the theorem on the twist of the symmetric motion S1 (complete stability of S1).

S1 is described by S = sin(phi_1) = pi beta/2 and w = W/C, C = cos(phi_1); then kappa = C (pi w - 2) and cos(theta) = 1 - pi/w.
The program proves
 1. the polynomials N1, N2 of the closed form: N1 > 0 for w >= pi/2, N2 has exactly one zero w_a in (pi/2, infinity), N2 - N1 exactly one
    zero w_b, and R = N2/N1 is strictly increasing on [w_a, w_b];
 2. along the curve C^2 = R(w), 0 <= S <= S_max, the motion S1 is zero-free and the second Birkhoff coefficient b2 is negative;
 3. at the resonance of order three (w = 2 pi/3) the coefficient g02 is not zero;
 4. at the resonance of order four (w = pi) the quotient 2|d|/|b1| is larger than 1 for S < S4 and smaller than 1 for S > S4, with an
    enclosure of S4.
Ball arithmetic of python-flint, module balljet.   Run: python3 cap_twist_S1.py > ../logs/cap_twist_S1.log
"""

import math, sys, time
from flint import arb, acb, ctx, fmpq
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kam"))  # balljet.py
from balljet import *

ctx.prec = 160
PI = arb.pi()


def flight_left(phi, W, beta, kappa, th0):
    F = lambda th: W * th + jcos(phi + th) - jcos(phi) + th * jsin(phi) - th * th * (beta / 2) - kappa
    dF = lambda th: W - jsin(phi + th) + jsin(phi) - th * beta
    th = implicit_time(F, dF, th0)
    return th, dF(th)


def jetS1(S, w):
    C = (1 - S * S).sqrt()
    beta = 2 * S / PI
    W = w * C
    kappa = PI * W - 2 * C
    ph = S.asin()
    phi = Jet.var(0, ph)
    Wj = jsqrt(Jet.var(1, W * W / 2) * 2)
    th, Wp = flight_left(phi, Wj, beta, kappa, PI)
    return [phi + th - PI - ph, Wp * Wp * arb("0.5") - W * W / 2]


def norm(G):
    """linear normalization and complex form; F[(j,k)] = coefficient of z^j zb^k"""
    N = Jet.N
    a, b = G[0][(1, 0)], G[0][(0, 1)]
    c, d = G[1][(1, 0)], G[1][(0, 1)]
    if c < 0:
        G = [
            Jet({(i, j): v * (-1) ** j for (i, j), v in G[0].c.items()}),
            Jet({(i, j): v * (-1) ** (j + 1) for (i, j), v in G[1].c.items()}),
        ]
        a, b = G[0][(1, 0)], G[0][(0, 1)]
        c, d = G[1][(1, 0)], G[1][(0, 1)]
    ct = (a + d) / 2
    st = (1 - ct * ct).sqrt()
    s = (st / c).sqrt()
    P = [[s, (a - ct) * s / st], [arb(0), c * s / st]]
    dP = P[0][0] * P[1][1]
    Pi = [[P[1][1] / dP, -P[0][1] / dP], [arb(0), P[0][0] / dP]]
    Y1 = Jet({(1, 0): P[0][0], (0, 1): P[0][1]})
    Y2 = Jet({(0, 1): P[1][1]})
    p1 = [Jet.const(1)]
    p2 = [Jet.const(1)]
    for _ in range(N):
        p1.append(p1[-1] * Y1)
        p2.append(p2[-1] * Y2)
    H = []
    for Gk in G:
        r = Jet()
        for (i, j), v in Gk.c.items():
            if i + j:
                r = r + p1[i] * p2[j] * v
        H.append(r)
    Psi = [H[0] * Pi[0][0] + H[1] * Pi[0][1], H[1] * Pi[1][1]]
    half = arb(1) / 2
    y1 = {(1, 0): acb(half), (0, 1): acb(half)}
    y2 = {(1, 0): acb(0, -half), (0, 1): acb(0, half)}
    q1 = [{(0, 0): acb(1)}]
    q2 = [{(0, 0): acb(1)}]
    for _ in range(N):
        q1.append(pmul(q1[-1], y1))
        q2.append(pmul(q2[-1], y2))
    F = {}
    for comp, unit in ((0, acb(1)), (1, acb(0, 1))):
        for (i, j), v in Psi[comp].c.items():
            F = padd(F, pscale(pmul(q1[i], q2[j]), unit * v))
    return cplx(ct, st), F


def res4(G):
    """at theta = pi/2: z -> lambda (z + i b1/2 |z|^2 z + d zb^3) + O(4); returns b1, d"""
    lam, F = norm(G)
    lam = acb(0, 1)
    lamb = lam.conjugate()
    F = dict(F)
    F[(1, 0)] = lam
    F.pop((0, 1), None)
    h = {(j, k): v / (lam**j * lamb**k - lam) for (j, k), v in F.items() if j + k == 2}
    Ph = padd({(1, 0): acb(1)}, h)
    F2 = pcompose(pinverse(Ph), pcompose(F, Ph))
    return 2 * (lamb * F2[(2, 1)]).imag, lamb * F2.get((0, 3), acb(0))


N1 = lambda w: 2 * PI**2 * w**3 - (2 * PI**3 - 4 * PI) * w**2 - 16 * w + 2 * PI * (4 + PI**2)
N2 = lambda w: (PI * w - 2) * (5 * PI * w * w - 4 * (PI**2 - 2) * w - 4 * PI)
dN1 = lambda w: 6 * PI**2 * w**2 - 2 * (2 * PI**3 - 4 * PI) * w - 16
dN2 = lambda w: 15 * PI**2 * w**2 - 2 * (4 * PI**3 + 2 * PI) * w + 4 * PI**2 - 16
R = lambda w: N2(w) / N1(w)
dR = lambda w: (dN2(w) * N1(w) - N2(w) * dN1(w)) / N1(w) ** 2


def sign_on(f, a, b, n, want):
    for k in range(n):
        x = ball(a + (b - a) * k / n, a + (b - a) * (k + 1) / n)
        v = f(x)
        if not (v > 0 if want > 0 else v < 0):
            return False
    return True


def w_of(C2, wa, wb):
    """enclosure of the solutions w of R(w) = c for all c in the ball C2, C2 in [0, 1]; R is increasing on [w_a, w_b]"""
    out = []
    for c, side in ((arb(C2.lower()), -1), (arb(C2.upper()), 1)):
        x = float((wa + wb).mid()) / 2
        for _ in range(60):  # Newton's method, no rigor needed
            q = arb(x)
            x = min(max(float((q - (R(q) - c) / dR(q)).mid()), float(wa)), float(wb))
        q = arb(x)
        for _ in range(6):
            q = arb((q - (R(q) - c) / dR(q)).mid())
        e = arb(10) ** (-40)
        for _ in range(120):  # step outward until R is on the right side of c
            v = q + side * e
            if side < 0 and (v <= wa or R(v) <= c) or side > 0 and (v >= wb or R(v) >= c):
                break
            e = 4 * e
        else:
            raise ValueError("zero curve")
        out.append(v)
    return ball(out[0], out[1])


def prove(f, a, b, n0, minw=1e-9):
    """f(ball) returns a number if the property holds on the ball and None otherwise; bisection until it holds everywhere"""
    stack = [(arb((a + (b - a) * k / n0).mid()), arb((a + (b - a) * (k + 1) / n0).mid())) for k in range(n0)]
    n = 0
    m = None
    while stack:
        x, y = stack.pop()
        n += 1
        try:
            v = f(ball(x, y))
        except (ValueError, ZeroDivisionError):
            v = None
        if v is not None and v.is_finite():
            m = v if m is None else m.min(v)
            continue
        if float(y - x) < minw:
            print("   not decided near %s" % dec(x, 12))
            return False, n, m
        c = arb(((x + y) / 2).mid())
        stack += [(x, c), (c, y)]
    return True, n, m


def res4d(S):
    """res4 with the derivative with respect to S"""
    lam, F = normd(jetS1(Dual(S, 1), PI))
    lam = acb(0, 1)
    lamb = lam.conjugate()
    F = dict(F)
    F[(1, 0)] = Dual(lam, 0)
    F.pop((0, 1), None)
    h = {(j, k): v / (lam**j * lamb**k - lam) for (j, k), v in F.items() if j + k == 2}
    Ph = padd({(1, 0): Dual(acb(1), 0)}, h)
    F2 = pcompose(pinverse(Ph), pcompose(F, Ph))
    b = Dual(lamb, 0) * F2[(2, 1)]
    return 2 * b.imag, Dual(lamb, 0) * F2[(0, 3)]


def normd(G):
    return norm(G)


def speedmin(S, w):
    """lower bound of the speed on the flight of S1: critical points where cos = -beta"""
    C = (1 - S * S).sqrt()
    beta = 2 * S / PI
    W = w * C
    ph = S.asin()
    c = (-beta).acos()
    cand = [arb(0), PI]
    for u in (c, 2 * PI - c):
        s = u - ph
        if not (s < 0 or s > PI):
            cand.append(s)
    m = None
    for s in cand:
        v = lo(W - (ph + s).sin() + ph.sin() - beta * s)
        m = v if m is None else m.min(v)
    return m


if __name__ == "__main__":
    t0 = time.time()
    # 1. polynomials
    print(
        "N1 > 0 on [pi/2, 10]:",
        sign_on(N1, PI / 2, arb(10), 4000, 1),
        "; for w >= 10 the leading term dominates:",
        bool(2 * PI**2 * 1000 - (2 * PI**3 - 4 * PI) * 100 - 160 > 0),
    )
    wa = (2 * (PI**2 - 2) + (4 * (PI**2 - 2) ** 2 + 20 * PI**2).sqrt()) / (5 * PI)
    p = lambda w: 3 * PI * w**3 - (2 * PI**2 + 6) * w**2 + 4 * PI * w - 2 * PI**2
    a, b, c, d = 3 * PI, -(2 * PI**2 + 6), 4 * PI, -2 * PI**2
    disc = 18 * a * b * c * d - 4 * b**3 * d + b * b * c * c - 4 * a * c**3 - 27 * a * a * d * d
    lo_, hi_ = arb("2.5"), arb("2.6")
    assert p(lo_) < 0 and p(hi_) > 0
    for _ in range(140):
        m = arb(((lo_ + hi_) / 2).mid())
        lo_, hi_ = (m, hi_) if p(m) < 0 else (lo_, m)
    wb = ball(lo_, hi_)
    print("w_a = %s, w_b = %s, discriminant of the cubic negative: %s" % (dec(wa, 18), dec(wb, 18), bool(disc < 0)))
    print("R' > 0 on [w_a, w_b]:", sign_on(dR, lo(wa), hi(wb), 400, 1))
    rot = lambda w: (1 - PI / w).acos() / (2 * PI)
    print(
        "rotation number at w_a: %s, at w_b: %s;  kappa at beta = 0: %s"
        % (dec(rot(wa), 14), dec(rot(wb), 14), dec(PI * wb - 2, 14))
    )
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    if only != "zero":
        # 3. order three
        Jet.N = 2

        def g02(S):
            v = lo(abs(norm(jetS1(S, 2 * PI / 3))[1][(0, 2)]) * 2)
            return v if v > arb("0.6") else None

        ok, n, m = prove(g02, arb(0), arb("0.995"), 400)
        print(
            "order three, 0 <= S <= 0.995: |g02| >= %s, not zero: %s (%d intervals)"
            % (down(m, 4) if ok else "-", ok, n)
        )
        # 4. order four: f(S) = 2|d|/|b1|
        Jet.N = 3

        def quot(S):
            b1, dd = res4(jetS1(S, PI))
            return b1, 2 * abs(dd) / abs(b1)

        lo_, hi_ = arb("0.70"), arb("0.73")
        assert quot(lo_)[1] > 1 and quot(hi_)[1] < 1
        for _ in range(60):
            m = arb(((lo_ + hi_) / 2).mid())
            q = quot(m)[1]
            if q > 1:
                lo_ = m
            elif q < 1:
                hi_ = m
            else:
                break
        S4 = ball(lo_, hi_)
        print(
            "order four: 2|d|/|b1| = 1 at S4 = %s, beta4 = %s, kappa = %s"
            % (dec(S4, 14), dec(2 * S4 / PI, 14), dec((1 - S4 * S4).sqrt() * (PI**2 - 2), 14))
        )

        def above(S):
            b1, q = quot(S)
            return lo(q) if q > 1 and not b1.contains(0) else None

        def below(S):
            b1, q = quot(S)
            return lo(1 - q) if q < 1 and not b1.contains(0) else None

        ok, n, m = prove(above, arb(0), lo(S4) - arb("1e-4"), 200)
        print("  quotient > 1 on [0, S4 - 1e-4]: %s (%d intervals)" % (ok, n))
        ok, n, m = prove(below, hi(S4) + arb("1e-4"), arb("0.997"), 200)
        print("  quotient < 1 on [S4 + 1e-4, 0.997]: %s (%d intervals)" % (ok, n))

        # the squared quotient as a function of S has a negative derivative near S4: jets with dual numbers
        def slope(S):
            b1, d = res4d(S)
            f = 4 * (d.real * d.real + d.imag * d.imag) / (b1 * b1)
            return lo(-f.d) if f.d < 0 else None

        ok, n, m = prove(slope, lo(S4) - arb("1e-4"), hi(S4) + arb("1e-4"), 20)
        print("  derivative of the squared quotient negative on [S4 - 1e-4, S4 + 1e-4]: %s (%d intervals)" % (ok, n))
        print("  time %.0f s" % (time.time() - t0))
        sys.stdout.flush()
    # 2. b2 and admissibility along the zero curve; mean value forms with respect to S
    from tape import on_interval

    Jet.N = 5
    ctx.prec = 140
    top = arb("0.9916")
    cnt = 0
    worst = None
    ok = True
    mspeed = None

    def b2_of(S):
        """b2 at the point of the zero curve with the parameter S (ball), as a dual number in S"""
        w = w_of(1 - S * S, wa, wb)
        Sd = Dual(S, 1)
        return birkhoff5(jetS1(Sd, Dual(w, -2 * S / dR(w))))["b2"]

    stack = [(top * k / 100, top * (k + 1) / 100) for k in range(100)]
    stack = [(arb(x.mid()), arb(y.mid())) for x, y in stack]
    stack[0] = (arb(0), stack[0][1])
    while stack:
        x, y = stack.pop()
        cnt += 1
        good = False
        c = arb(((x + y) / 2).mid())
        h = hi((y - x) / 2) + arb(2) ** (-100)
        try:
            v = on_interval(b2_of, c, h)
            S = c + arb(0, 1) * h
            m = speedmin(S, w_of(1 - S * S, wa, wb))
            good = v.v < 0 and m > 0
        except (ValueError, ZeroDivisionError):
            pass
        if good:
            u = hi(v.v)
            worst = u if worst is None else worst.max(u)
            mspeed = m if mspeed is None else mspeed.min(m)
        elif float(y - x) < 1e-9:
            ok = False
            print("   not decided near S = %s" % dec(x, 10))
            break
        else:
            stack += [(x, c), (c, y)]
        if cnt % 1000 == 0:
            print("   ... %d intervals, %.0f s" % (cnt, time.time() - t0))
            sys.stdout.flush()
    print(
        "zero curve, 0 <= S <= 0.9916 (beta <= %s): b2 <= -%s and smallest speed >= %s: %s (%d intervals)"
        % (
            dec(2 * top / PI, 8),
            down(-worst, 4) if worst is not None else "?",
            down(mspeed, 5) if mspeed is not None else "?",
            ok,
            cnt,
        )
    )
    w = w_of(1 - arb("0.9923") ** 2, wa, wb)
    print("  at S = 0.9923 the smallest speed is negative:", bool(hi(speedmin(arb("0.9923"), w)) < 0))
    print("total time %.0f s" % (time.time() - t0))
