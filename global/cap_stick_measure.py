"""Computer-assisted part of the theorem on the invariant measures of the stick map (kappa = 2).

Gamma(s, beta): the particle is released from rest at s at the time -a, a = arccos(beta); it hits the right, the left and the right wall,
reverses its velocity and comes to rest at x; Gamma = -x.  Jets in (s, beta) in ball arithmetic (module balljet) enclose Gamma and its
derivatives G1, G2, G3 with respect to s on boxes.  The program proves
 B. at a number beta_M near 0.3978 the critical point satisfies Gamma^6(c) = p, where p is the fixed point, p is repelling, the points
    Gamma^j(c), 1 <= j <= 5, are different from c, and d/dbeta (Gamma^6(c) - p) is not zero;
 C. at a number beta_sn near 0.3912 a pair of 3-cycles is born: Gamma^3(s) = s, (Gamma^3)'(s) = 1, (Gamma^3)''(s) and d Gamma^3/dbeta
    are not zero;
 A. at beta_M and at beta_sn, for every s of the core [Gamma(c), Gamma^2(c)]: the sequence of events is the one above, Gamma has one
    critical point c in the core, a nondegenerate minimum, and 2 G1 G3 - 3 G2^2 < 0 (negative Schwarzian derivative);
 The orbits of period three for 0.3895 <= beta <= 0.4 are the subject of stick3.cpp.
Run: python3 cap_stick_measure.py > ../logs/cap_stick_measure.log
"""

import sys, time, math
from flint import arb, ctx
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kam"))  # balljet.py
from balljet import *

ctx.prec = 200
PI = arb.pi()
R = arb(1)


class NotProved(Exception):
    pass


def X(t, t0, x0, v0, e, b, S, C):
    d = t - t0
    return x0 + d * v0 - C(t) + C(t0) - d * S(t0) - d * d * b * (arb(e) / 2)


def V(t, t0, v0, e, b, S):
    return v0 + S(t) - S(t0) - (t - t0) * b * e


AS = lambda x: x.sin()
AC = lambda x: x.cos()


def newton(f, df, g, rad=None):
    """ball that contains, for all data in the balls used by f and df, exactly one zero of f in it (interval Newton)"""
    m = arb(g)
    r = arb(2) ** (-(9 * ctx.prec) // 10) if rad is None else rad
    for _ in range(12):
        m = arb((m - f(m) / df(m)).mid())
    for _ in range(2 * ctx.prec):
        T = m + arb(0, 1) * r
        d = df(T)
        if d.contains(0):
            raise NotProved("derivative")
        Y = m - f(m) / d
        if T.contains_interior(Y):
            for _ in range(30):
                m2 = arb(Y.mid())
                Z = Y.intersection(m2 - f(m2) / df(Y))
                if float(Z.rad()) > 0.99 * float(Y.rad()):
                    break
                Y = Z
            return Y
        r = r * 2
    raise NotProved("newton")


def min_speed_positive(t0, v0, t1, e, b, start0, end0):
    """e v > 0 strictly between the events t0 and t1 for all data in the balls; minima of e v where e cos t = b, e sin t < 0"""
    cc = b.acos()
    for n in range(-2, 6):
        t = (-cc if e > 0 else PI - cc) + 2 * n * PI
        if t < t0 or t > t1:
            continue
        if start0 and (t - t0).contains(0):
            continue
        if not V(t, t0, v0, e, b, AS) * e > 0:
            raise NotProved("speed")
    if not start0 and not v0 * e > 0:
        raise NotProved("speed at the start")


def floats(s, b, k=2.0):
    """approximate event times in floating point"""
    r = k / 2
    a = math.acos(b)
    t0, x0, v0 = -a, s, 0.0
    out = []
    vel = lambda t, e: v0 + math.sin(t) - math.sin(t0) - (t - t0) * b * e
    pos = (
        lambda t, e: x0
        + (t - t0) * v0
        - math.cos(t)
        + math.cos(t0)
        - (t - t0) * math.sin(t0)
        - (t - t0) ** 2 * b * e / 2
    )

    def first(f, start, h=2e-2):
        u = start + 1e-6
        fu = f(u)
        while u < start + 12:
            w = u + h
            fw = f(w)
            if fu * fw <= 0:
                lo_, hi_ = u, w
                for _ in range(52):
                    m = (lo_ + hi_) / 2
                    if (f(m) > 0) == (fu > 0):
                        lo_ = m
                    else:
                        hi_ = m
                return (lo_ + hi_) / 2
            u, fu = w, fw
        raise NotProved("float")

    for e in (1, -1, 1):
        t = first(lambda q: pos(q, e) - r * e, t0)
        v = vel(t, e)
        out.append(t)
        t0, x0, v0 = t, r * e, -v
    t = first(lambda q: vel(q, -1), t0)
    out.append(t)
    x0 = pos(t, -1)
    t0 = t
    v0 = 0.0
    out.append(first(lambda q: vel(q, 1), t0))
    return out


class Ref:
    """mean value forms: the jets computed at the center of a box are recorded (mode 1) and used on the box (mode 2)"""

    mode = 0
    vals = []
    pos = 0
    ds = arb(0)
    db = arb(0)


def keep(q):
    """on a box, replace every coefficient of order < N of the jet q by its intersection with the mean value form around the center: the
    coefficient c_ij has the partial derivatives (i + 1) c_(i+1)j and (j + 1) c_i(j+1) with respect to s and beta"""
    if Ref.mode == 1:
        Ref.vals.append(q)
        return q
    if Ref.mode == 2:
        m = Ref.vals[Ref.pos]
        Ref.pos += 1
        new = dict(q.c)
        z = arb(0)
        for n in range(Jet.N - 1, -1, -1):
            for i in range(n + 1):
                k = (i, n - i)
                w = (
                    m[k]
                    + (i + 1) * new.get((i + 1, n - i), z) * Ref.ds
                    + (n - i + 1) * new.get((i, n - i + 1), z) * Ref.db
                )
                old = new.get(k, z)
                new[k] = old.intersection(w) if old.overlaps(w) else w
        return Jet(new)
    return q


def gamma_box(s, b):
    """jet of Gamma on the box s x b (balls) with mean value forms of all intermediate quantities"""
    sm, bm = arb(s.mid()), arb(b.mid())
    try:
        Ref.mode = 1
        Ref.vals = []
        gamma(sm, bm)
        Ref.mode = 2
        Ref.pos = 0
        Ref.ds = s - sm
        Ref.db = b - bm
        return gamma(s, b)
    finally:
        Ref.mode = 0


def event(F, D, T):
    """jet of the event time contained in the ball T, computed twice: the second time from the smaller enclosure of the first"""
    for _ in range(2):
        t = keep(implicit_time(F, D, T))
        T = t.a0()
    return t


def gamma(s, b):
    """jet of Gamma at the balls s, b in the variables (s, beta), with the certificate of the events"""
    return gamma_jet(Jet.var(0, s), Jet.var(1, b))


def gamma_jet(sj, bj):
    """the same for a position given by the jet sj in the variables (s, beta); bj is the jet of beta"""
    s, b = sj.a0(), bj.a0()
    g = floats(float(s.mid()), float(b.mid()))
    a = b.acos()
    aj = event(lambda t: jcos(t) - bj, lambda t: -jsin(t), a)
    t0j, x0j, v0j = -aj, sj, Jet.const(0)
    t0, x0, v0 = -a, s, arb(0)
    first = True
    for i, e in enumerate((1, -1, 1)):
        w = R * e
        T = newton(lambda t: X(t, t0, x0, v0, e, b, AS, AC) - w, lambda t: V(t, t0, v0, e, b, AS), g[i])
        D = lambda t: V(t, t0j, v0j, e, bj, jsin)
        tj = event(lambda t: X(t, t0j, x0j, v0j, e, bj, jsin, jcos) - w, D, T)
        vj = keep(D(tj))
        T = tj.a0()
        min_speed_positive(t0, v0, T, e, b, first, False)
        if not vj.a0() * e > 0:
            raise NotProved("impact speed")
        t0j, x0j, v0j = tj, Jet.const(w), -vj
        t0, x0, v0 = T, w, -vj.a0()
        first = False
    T = newton(lambda t: V(t, t0, v0, -1, b, AS), lambda t: t.cos() + b, g[3])
    tj = event(lambda t: V(t, t0j, v0j, -1, bj, jsin), lambda t: jcos(t) + bj, T)
    T = tj.a0()
    if not T.cos() > b:
        raise NotProved("reversal")
    min_speed_positive(t0, v0, T, -1, b, False, True)
    xj = keep(X(tj, t0j, x0j, v0j, -1, bj, jsin, jcos))
    if not abs(xj.a0()) < R:
        raise NotProved("position of the reversal")
    t0j, x0j, v0j = tj, xj, Jet.const(0)
    t0, x0, v0 = T, xj.a0(), arb(0)
    T = newton(lambda t: V(t, t0, v0, 1, b, AS), lambda t: t.cos() - b, g[4])
    tj = event(lambda t: V(t, t0j, v0j, 1, bj, jsin), lambda t: jcos(t) - bj, T)
    T = tj.a0()
    if not (abs(T.cos()) < b and T.sin() > 0):
        raise NotProved("stick")
    min_speed_positive(t0, v0, T, 1, b, True, True)
    xj = keep(X(tj, t0j, x0j, v0j, 1, bj, jsin, jcos))
    if not abs(xj.a0()) < R:
        raise NotProved("position of the stick")
    if not (T > 2 * PI + a and T < 3 * PI - a):
        raise NotProved("time of the stick")
    return -xj


def critical(b, c0):
    """enclosure of the critical point c(beta), beta in the ball b"""
    m = arb(c0)
    for _ in range(10):
        G = gamma(m, arb(b.mid()))
        m = arb((m - G[(1, 0)] / (2 * G[(2, 0)])).mid())
    r = arb(2) ** (-(3 * ctx.prec) // 4) + 4 * arb(b.rad())
    for _ in range(40):
        C = m + arb(0, 1) * r
        Y = m - gamma(m, b)[(1, 0)] / (2 * gamma(C, b)[(2, 0)])
        if C.contains_interior(Y):
            return Y
        r = 2 * r
    raise NotProved("critical point")


def fixed(b, p0):
    m = arb(p0)
    for _ in range(10):
        G = gamma(m, arb(b.mid()))
        m = arb((m - (G[(0, 0)] - m) / (G[(1, 0)] - 1)).mid())
    r = arb(2) ** (-(3 * ctx.prec) // 4) + 4 * arb(b.rad())
    for _ in range(40):
        P = m + arb(0, 1) * r
        Y = m - (gamma(m, b)[(0, 0)] - m) / (gamma(P, b)[(1, 0)] - 1)
        if P.contains_interior(Y):
            return Y
        r = 2 * r
    raise NotProved("fixed point")


def comp(g, inner):
    """jet of g(inner(s, beta), beta): g is the jet of a function of two variables at (inner.a0(), beta)"""
    u = inner.tail()
    w = Jet.var(1, 0)
    out = Jet.const(g.a0())
    pu = [Jet.const(1)]
    pw = [Jet.const(1)]
    for _ in range(Jet.N):
        pu.append(pu[-1] * u)
        pw.append(pw[-1] * w)
    for (i, j), v in g.c.items():
        if i + j:
            out = out + pu[i] * pw[j] * v
    return out


def G3(s, b):
    """jet of Gamma^3 in (s, beta) by composition"""
    g1 = gamma(s, b)
    x2 = comp(gamma(g1.a0(), b), g1)
    return comp(gamma(x2.a0(), b), x2)


def part_B():
    Jet.N = 2

    def F(b):
        c = critical(b, "-0.6137")
        p = fixed(b, "-0.6966")
        x = c
        dx = arb(0)
        orb = []
        for _ in range(6):
            G = gamma(x, b)
            dx = G[(1, 0)] * dx + G[(0, 1)]
            x = G[(0, 0)]
            orb.append(x)
        P = gamma(p, b)
        dp = P[(0, 1)] / (1 - P[(1, 0)])
        return x - p, dx - dp, c, p, orb, P[(1, 0)]

    ctx.prec = 400
    m = arb("0.39780102855964")
    for _ in range(7):
        f = F(m)
        m = arb((m - f[0] / f[1]).mid())
    B = m + arb(0, "1e-60")
    f0 = F(m)[0]
    fB = F(B)
    Y = m - f0 / fB[1]
    print(
        "B. beta_M = %s, exactly one zero in the ball of radius 1e-60: %s"
        % (dec(Y, 24), bool(B.contains_interior(Y)))
    )
    fB = F(Y)
    print(
        "   d/dbeta(Gamma^6(c) - p) = %s; c = %s, p = %s, Gamma'(p) = %s"
        % (dec(fB[1], 8), dec(fB[2], 14), dec(fB[3], 14), dec(fB[5], 10))
    )
    print(
        "   orbit of c: %s; none of the first five is c: %s"
        % (", ".join(dec(v, 10) for v in fB[4]), all(not v.overlaps(fB[2]) for v in fB[4][:5]))
    )
    sys.stdout.flush()
    ctx.prec = 200
    return Y


def part_C():
    ctx.prec = 400
    Jet.N = 3
    s, b = arb("-0.66"), arb("0.3911")
    for _ in range(60):
        g = G3(s, b)
        f1 = g.a0() - s
        f2 = g[(1, 0)] - 1
        a11, a12, a21, a22 = g[(1, 0)] - 1, g[(0, 1)], 2 * g[(2, 0)], g[(1, 1)]
        det = a11 * a22 - a12 * a21
        ds = (f1 * a22 - f2 * a12) / det
        db = (a11 * f2 - a21 * f1) / det
        big = max(abs(float(ds)), abs(float(db)), 1e-300)
        fac = min(1.0, 3e-3 / big)
        s = arb((s - arb(fac) * ds).mid())
        b = arb((b - arb(fac) * db).mid())
        if big < 1e-40:
            break
    r = arb("1e-50")
    Sb, Bb = s + arb(0, 1) * r, b + arb(0, 1) * r
    g0 = G3(s, b)
    g = G3(Sb, Bb)
    f1 = g0.a0() - s
    f2 = g0[(1, 0)] - 1
    a11, a12, a21, a22 = [arb(v.mid()) for v in (g0[(1, 0)] - 1, g0[(0, 1)], 2 * g0[(2, 0)], g0[(1, 1)])]
    det = a11 * a22 - a12 * a21
    I = [[a22 / det, -a12 / det], [-a21 / det, a11 / det]]
    J = [[g[(1, 0)] - 1, g[(0, 1)]], [2 * g[(2, 0)], g[(1, 1)]]]
    M = [[(1 if i == j else 0) - (I[i][0] * J[0][j] + I[i][1] * J[1][j]) for j in range(2)] for i in range(2)]
    e = arb(0, 1) * r
    K = [
        s - (I[0][0] * f1 + I[0][1] * f2) + M[0][0] * e + M[0][1] * e,
        b - (I[1][0] * f1 + I[1][1] * f2) + M[1][0] * e + M[1][1] * e,
    ]
    ok = Sb.contains_interior(K[0]) and Bb.contains_interior(K[1])
    g = G3(K[0], K[1])
    print("C. saddle-node of the 3-cycle: s = %s, beta_sn = %s: %s" % (dec(K[0], 16), dec(K[1], 16), bool(ok)))
    print("   (Gamma^3)'' = %s, dGamma^3/dbeta = %s" % (dec(2 * g[(2, 0)], 8), dec(g[(0, 1)], 8)))
    x1 = gamma(K[0], K[1])[(0, 0)]
    x2 = gamma(x1, K[1])[(0, 0)]
    print("   cycle: %s, %s, %s" % (dec(K[0], 10), dec(x1, 10), dec(x2, 10)))
    sys.stdout.flush()
    ctx.prec = 200
    return K[0], K[1]


def part_A(name, b, c0):
    """beta in the small ball b: Gamma maps the core [Gamma(c), Gamma^2(c)] into itself, c is its only critical point in the core, Gamma'' > 0
    at c, and 2 G1 G3 - 3 G2^2 < 0 on the core (negative Schwarzian derivative away from c)"""
    t0 = time.time()
    Jet.N = 2
    ctx.prec = 200
    c = critical(b, c0)
    g1 = gamma(c, b).a0()
    g2 = gamma(g1, b).a0()
    g3 = gamma(g2, b).a0()
    ok = bool(g1 < c and c < g2 and g3 > g1 and g3 < g2)
    L, U, CL, CU = lo(g1), hi(g2), lo(c), hi(c)
    Jet.N = 4
    ctx.prec = 110
    n0 = 64
    ends = [arb((L + (U - L) * i / n0).mid()) for i in range(n0 + 1)]
    ends[0] = L
    ends[-1] = U
    boxes = [(ends[i], ends[i + 1]) for i in range(n0)]
    cnt = 0
    worst = None
    small = None
    while boxes and ok:
        s1, s2 = boxes.pop()
        cnt += 1
        good = False
        try:
            g = gamma_box(ball(s1, s2), b)
            d1, d2, d3 = g[(1, 0)], 2 * g[(2, 0)], 6 * g[(3, 0)]
            q = 2 * d1 * d3 - 3 * d2 * d2
            good = q < 0 and (d1 < 0 if s2 <= CL else (d1 > 0 if s1 >= CU else d2 > 0))
        except (NotProved, ValueError, ZeroDivisionError):
            pass
        if good:
            worst = hi(q) if worst is None else worst.max(hi(q))
            continue
        if float(s2 - s1) < 1e-8:
            ok = False
            print("   not decided near s = %s" % dec(s1, 8))
            break
        m = arb(((s1 + s2) / 2).mid())
        boxes += [(s1, m), (m, s2)]
    print(
        "A. %s: core [%s, %s] invariant, one critical point c = %s, 2 G1 G3 - 3 G2^2 <= %s on the core: %s (%d intervals, %.0f s)"
        % (name, dec(g1, 10), dec(g2, 10), dec(c, 12), dec(worst, 6), ok, cnt, time.time() - t0)
    )
    sys.stdout.flush()
    ctx.prec = 200
    return ok


if __name__ == "__main__":
    Jet.N = 3
    G = gamma(arb("-0.60038458830979"), arb("0.4"))
    print("check: Gamma(c*) at beta = 0.4: %s, Gamma' = %s" % (dec(G[(0, 0)], 14), dec(G[(1, 0)], 6)))
    bM = part_B()
    ssn, bsn = part_C()
    part_A("beta = beta_M", bM, "-0.6137")
    part_A("beta = beta_sn", bsn, "-0.6531")
