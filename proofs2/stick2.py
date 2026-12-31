"""Second proof of the statements on the stick map: Theorems 12.4 (a) to (d) and 12.5, Theorem O.2 (a) to (d), Proposition O.3.

Written without cap_stick.py, cap_stick_param.py, cap_entropy.py, cap_almost_all.py.  The position s of the release is carried by Taylor models
(a polynomial in s - s_c with ball coefficients and a bound of the rest on a complex disc, class TM of bk2.py), so that Gamma, its iterates and
their derivatives are enclosed on whole intervals.  Units F = omega = 1, walls at -kappa/2 and kappa/2."""

import sys, time, math, json
from flint import arb, acb, acb_poly, arb_poly, ctx
import bk2
from bk2 import TM, C, setup, mid, ball, Fail, up


class Par:
    pass


def params(b, k):
    p = Par()
    p.b = arb(b)
    p.k = arb(k)
    p.r = p.k / 2
    p.a = p.b.acos()
    p.q = (1 - p.b * p.b).sqrt()
    return p


def vel(t, t0, v0, sg, P):
    return v0 + (t.sin() - t0.sin()) - (t - t0) * P.b * sg


def pos(t, t0, x0, v0, sg, P):
    d = t - t0
    return x0 + v0 * d + (t0.cos() - t.cos()) - d * t0.sin() - d * d * P.b * sg * (arb(1) / 2)


def solve(F, args, guess):
    """zero t of F(t, *args)[0], F(...)[1] = dF/dt, for all values in the Taylor models args; Krawczyk operator with polynomial center"""
    C.approx = True
    pc = [mid(x) for x in args]
    c = guess if type(guess) is TM else TM(guess)
    for _ in range(80):
        f, d = F(c, *pc)
        st = f * d.inv()
        c = mid(c - st)
        if float(st.bound()) < 2.0 ** (-ctx.prec + 24):
            break
    Y = mid(F(c, *pc)[1].inv())
    C.approx = False
    v0 = (Y * F(c, *args)[0]).bound()
    r = (2 * v0 + arb(2) ** (-ctx.prec + 30)).upper()
    for _ in range(16):
        k = (v0 + (Y * F(ball(c, r), *args)[1] - 1).bound() * r).upper()
        if k < r:
            return ball(c, k)
        r = 2 * r
    raise Fail("event time")


def real_range(z, rho=None):
    return z.deriv_range(C.r if rho is None else rho) if z.p.length() > 1 or z.e > 0 else z.c0().real


# ---------------- floating point version, for the initial guesses only
def fl_events(s, b, k):
    r = k / 2
    a = math.acos(b)
    q = math.sqrt(1 - b * b)

    def root(f, lo, h):
        t = lo
        y = f(t)
        while True:
            u = t + h
            z = f(u)
            if y * z <= 0:
                break
            t, y = u, z
            if t > 60:
                raise Fail("no event")
        for _ in range(70):
            m = (t + u) / 2
            w = f(m)
            if y * w <= 0:
                u = m
            else:
                t, y = m, w
        return (t + u) / 2

    V = lambda t, t0, v0, sg: v0 + math.sin(t) - math.sin(t0) - sg * b * (t - t0)
    X = (
        lambda t, t0, x0, v0, sg: x0
        + v0 * (t - t0)
        + math.cos(t0)
        - math.cos(t)
        - (t - t0) * math.sin(t0)
        - sg * b * (t - t0) ** 2 / 2
    )
    ts = [root(lambda t: X(t, -a, s, 0.0, 1) - r, -a + 1e-3, 0.01)]
    v = -V(ts[0], -a, 0.0, 1)
    x = r
    sg = -1
    for wall in (-r, r):
        t0 = ts[-1]
        ts.append(root(lambda t: X(t, t0, x, v, sg) - wall, t0 + 1e-6, 0.01))
        v = -V(ts[-1], t0, v, sg)
        x = wall
        sg = -sg
    t0 = ts[-1]
    ts.append(root(lambda t: V(t, t0, v, -1), t0 + 1e-9, 0.01))
    x4 = X(ts[-1], t0, x, v, -1)
    t4 = ts[-1]
    ts.append(root(lambda t: V(t, t4, 0.0, 1), max(t4 + 1e-6, 2 * math.pi + a), 0.01))
    return ts, -X(ts[-1], t4, x4, 0.0, 1)


def Gam_fl(s, b, k):
    return fl_events(s, b, k)[1]


# ---------------- one step of the stick map for a Taylor model s
def Gamma(s, P, check=True, info=None):
    g, _ = fl_events(float(s.c0().real.mid()), float(P.b.mid()), float(P.k.mid()))
    a = TM(-P.a)
    z = TM(0)
    r = P.r
    t1 = solve(lambda t, s: (pos(t, a, s, z, 1, P) - r, vel(t, a, z, 1, P)), [s], g[0])
    w1 = vel(t1, a, z, 1, P)
    t2 = solve(lambda t, t0, w: (pos(t, t0, TM(r), -w, -1, P) + r, vel(t, t0, -w, -1, P)), [t1, w1], g[1])
    w2 = -vel(t2, t1, -w1, -1, P)
    t3 = solve(lambda t, t0, w: (pos(t, t0, TM(-r), w, 1, P) - r, vel(t, t0, w, 1, P)), [t2, w2], g[2])
    w3 = vel(t3, t2, w2, 1, P)
    t4 = solve(lambda t, t0, w: (vel(t, t0, -w, -1, P), t.cos() + P.b), [t3, w3], g[3])
    x4 = pos(t4, t3, TM(r), -w3, -1, P)
    t5 = solve(lambda t, t0: (vel(t, t0, z, 1, P), t.cos() - P.b), [t4], g[4])
    x5 = pos(t5, t4, x4, z, 1, P)
    if check:
        T = [real_range(t) for t in (t1, t2, t3, t4, t5)]
        w = [real_range(x) for x in (w1, w2, w3)]
        X4, X5 = real_range(x4), real_range(x5)
        pi = arb.pi()
        a_ = P.a
        # flight 1: the speed increases on (-a, a) and decreases on (a, 2 pi - a), so it is positive on (-a, t1] if it is positive at t1
        ok = T[0] < 2 * pi - a_ and T[0] > a_ and w[0] > 0

        # flights 2, 3 and the part of flight 4 before t4 - h: speed bounded below on short pieces of time
        def low(t0, w0, sg, te, tol):  # lower bound of w0 + sg (sin t - sin t0) - b (t - t0) on [t0, te]
            L = te - t0
            n = 40
            m = None
            for i in range(n):
                u = L * ((arb(i) + arb(1) / 2) / n + arb(0, arb(1) / (2 * n) * (1 + arb("1e-15"))))
                d = (u / 2).sin() * 2 * (t0 + u / 2).cos()
                v = (w0 + sg * d - P.b * u).lower()
                m = v if m is None or v < m else m
            return m

        m2, m3 = low(T[0], w[0], -1, T[1], 0), low(T[1], w[1], 1, T[2], 0)
        h = arb("0.15")
        ok = ok and T[1] > T[0] and T[2] > T[1] and m2 > 0 and m3 > 0 and w[1] > 0 and w[2] > 0
        m4 = low(T[2], w[2], -1, T[3] - h, 0) if T[3] - h > T[2] else w[2].lower()
        # on [t4 - h, t4] the velocity increases (c > 0 there), so t4 is its first zero; c(t4) > f: reversal; x4 > l, x5 < r; t5 in (2 pi + a, 3 pi - a): stick
        c4 = (T[3] - h / 2 + arb(0, h / 2 * (1 + arb("1e-15")))).cos()
        ok = (
            ok
            and T[3] > T[2]
            and m4 > 0
            and c4 > 0
            and T[3].cos() > P.b
            and T[3] > 2 * pi - a_
            and T[3] < 2 * pi + a_
            and X4 > -r
            and X5 < r
            and T[4] > 2 * pi + a_
            and T[4] < 3 * pi - a_
        )
        if not ok:
            raise Fail("event sequence")
        if info is not None:
            info.append(
                (
                    t5,
                    min(
                        float(m2), float(m3), float(m4), float(w[0].lower()), float(w[1].lower()), float(w[2].lower())
                    ),
                )
            )
    return -x5


def var(c):
    return TM(acb_poly([acb(c), acb(1)]))


def rng(f, rho, k=0, n=8):
    """range of the k-th derivative of the model on the real interval |b| <= rho, by n pieces"""
    q = f.p
    for _ in range(k):
        q = q.derivative()
    e = f.e if k == 0 else (f.e * math.factorial(k) / (C.r - rho) ** k)
    e = e.upper()
    lo = hi = None
    for i in range(n):
        x = arb(rho) * (2 * arb(i) + 1 - n) / n + arb(0, (arb(rho) / n * (1 + arb("1e-20"))).upper())
        v = q(acb(x)).real + arb(0, e)
        lo = v.lower() if lo is None or v.lower() < lo else lo
        hi = v.upper() if hi is None or v.upper() > hi else hi
    return lo, hi


def fl_down(x):
    return math.nextafter(float(x), -math.inf)


def fl_up(x):
    return math.nextafter(float(x), math.inf)


def iterates(c, rho, P, k, deg=8, fac=2.0, check=True):
    setup(deg, (arb(rho) * fac).upper())
    inf = []
    x = var(c)
    out = [x]
    for _ in range(k):
        x = Gamma(x, P, check, inf)
        out.append(x)
    return out, inf


def cover(lo, hi, P, test, k=1, r0=0.004, fmin=1e-8, deg=8):
    """cells [c - rho, c + rho] whose union contains [lo, hi]; test(c, rho, iterates, info) returns a value (kept) or None (the cell is halved)"""
    x = lo
    out = []
    rho = r0
    while x < hi:
        rh = min(rho, max((hi - x) / 2 + 1e-14, 2e-6))
        c = arb(x) + arb(rh)
        v = None  # the last interval may reach 4e-6 beyond hi
        try:
            it, inf = iterates(c, arb(rh), P, k, deg)
            v = test(c, arb(rh), it, inf)
        except Fail:
            pass
        if v is not None:
            out.append((float(c), rh, v))
            x = x + 2 * rh * (1 - 1e-9)
            rho = min(1.5 * rh, r0)
        else:
            rho = rh / 2
            if rho < fmin:
                raise Fail("cover at %.9f" % x)
    return out


def value_derivs(x, P, n=1, r="1e-20"):
    """Gamma^n(x), (Gamma^n)'(x), (Gamma^n)''(x) at one point"""
    setup(3, arb(r))
    y = var(arb(x))
    for _ in range(n):
        y = Gamma(y, P)
    q = y.p
    e = y.e
    z = acb(0)
    q1 = q.derivative()
    q2 = q1.derivative()
    R = C.r
    return q(z).real + arb(0, e), q1(z).real + arb(0, (e / R).upper()), q2(z).real + arb(0, (2 * e / R**2).upper())


def kneading(P, c0, N=120, prec=760):
    old = ctx.prec
    ctx.prec = prec
    b, k = P.txt
    P = params(b, k)
    P.txt = (b, k)
    c = arb(c0)
    for _ in range(14):
        v, d, dd = value_derivs(c, P, 1, "1e-85")
        c = (c - d / dd).mid()
    setup(3, arb("1e-85"))
    G = Gamma(var(c), P)
    h = arb("1e-100")
    q1 = G.p.derivative()
    er = arb(0, (G.e / (C.r - h)).upper())
    q2 = q1.derivative()
    assert (
        q1(acb(-h)).real + er < 0
        and q1(acb(h)).real + er > 0
        and q2(acb(arb(0, h))).real + arb(0, (2 * G.e / (C.r - h) ** 2).upper()) > 0
    )
    x = G.p(acb(arb(0, h))).real + arb(0, G.e)
    sg = []
    cb = c + arb(0, h)
    dmin = None
    orb = [x]
    for n in range(1, N + 1):
        d = x - cb
        if not (d > 0 or d < 0):
            raise Fail("kneading sign %d" % n)
        sg.append(1 if d > 0 else -1)
        a = abs(d).lower()
        dmin = a if dmin is None or a < dmin else dmin
        m = x.mid()
        dl = x.rad()
        rr = (4 * dl + arb("1e-150")).upper()
        setup(3, rr)
        G = Gamma(var(m), P)
        x = G.p(acb(arb(0, dl))).real + arb(0, G.e)
        orb.append(x)
    ctx.prec = old
    return c, sg, dmin, orb


def first_zero(sg, lo=0.0):
    """D(t) = 1 + sum eps_1 ... eps_n t^n: enclosure of the first zero on (0, 0.68); the rest of the series is at most t^(N+1)/(1 - t)"""
    old = ctx.prec
    ctx.prec = 200
    w = [1]
    [w.append(w[-1] * e) for e in sg]
    N = len(sg)
    D = arb_poly(w)
    D1 = D.derivative()
    f = lambda t: D(t) + arb(0, (t ** (N + 1) / (1 - t)).upper())
    a, b = arb("0.4"), arb("0.68")
    assert f(b) < 0
    for _ in range(75):
        m = ((a + b) / 2).mid()
        v = f(m)
        if v > 0:
            a = m
        elif v < 0:
            b = m
        else:
            break
    # D > 0 on [0, a]: adaptive; close to a use that D' < 0
    x = arb(0)
    st = arb("0.01")
    ok = True
    n = 0
    while x < a:
        y = x + st if x + st < a else a
        I = (x + y) / 2 + arb(0, ((y - x) / 2).upper())
        n += 1
        if f(I) > 0:
            x = y.mid()
            st = st * arb("1.5")
        else:
            J = (x + a) / 2 + arb(0, ((a - x) / 2).upper())
            dr = ((N + 1) * J**N / (1 - J) + J ** (N + 1) / (1 - J) ** 2).upper()
            if a - x < arb("0.02") and D1(J) + arb(0, dr) < 0:
                break  # decreasing on [x, a] and positive at a
            st = st / 2
            if st < arb("1e-9"):
                ok = False
                break
    ctx.prec = old
    return a, b, ok


PTS = [
    (
        "0.38",
        "2.0",
        -0.886071,
        -0.513632,
        (-0.8860647, -0.5136358),
        "-0.800412544544",
        -2.165838,
        3,
        "-0.878017161289",
        "-0.7189380485",
        "0.5407446026",
    ),
    (
        "0.39",
        "2.0",
        -0.821159,
        -0.488277,
        (-0.8211549, -0.4882806),
        "-0.741250290443",
        -2.062065,
        3,
        "-0.821144494362",
        "-0.6603127260",
        "0.4812118250",
    ),
    (
        "0.40",
        "2.0",
        -0.763929,
        -0.438241,
        (-0.7639250, -0.4382449),
        "-0.684323137518",
        -2.014437,
        5,
        "-0.759164093578",
        "-0.6003845883",
        "0.4425287333",
    ),
    (
        "0.41",
        "2.0",
        -0.714274,
        -0.366859,
        (-0.7142695, -0.3668629),
        "-0.629747969286",
        -2.018301,
        7,
        "-0.711339936272",
        "-0.5388109248",
        "0.4029728774",
    ),
    (
        "0.38",
        "2.1",
        -0.844098,
        -0.364473,
        (-0.8440938, -0.3644785),
        "-0.732563990108",
        -2.171505,
        3,
        "-0.844037097528",
        "-0.6256187335",
        "0.4812118250",
    ),
    (
        "0.39",
        "2.1",
        -0.785754,
        -0.325336,
        (-0.7857489, -0.3253410),
        "-0.676031715852",
        -2.111754,
        5,
        "-0.778207399300",
        "-0.5658810839",
        "0.4421894538",
    ),
]


def basic(P, lo, hi, out, r0=0.004):
    """event sequence on [lo, hi], range of Gamma and of the time of the stick, laps"""

    def test(c, rho, it, inf):
        G = it[1]
        a, b = rng(G, rho, 0, 64)
        d = rng(G, rho, 1)
        d2 = rng(G, rho, 2)
        s = -1 if d[1] < 0 else 1 if d[0] > 0 else 0
        if s == 0 and not d2[0] > 0:
            return None
        if not (a > lo and b < hi):
            return None
        t = rng(inf[0][0], rho)
        return (a, b, s, t[0], t[1], inf[0][1], d[0], d[1])

    cs = cover(lo, hi, P, test, 1, r0)
    g0 = min(v[0] for *_, v in cs)
    g1 = max(v[1] for *_, v in cs)
    sq = [v[2] for *_, v in cs]
    i0 = [i for i, q in enumerate(sq) if q == 0]
    uni = i0 and sq == [-1] * i0[0] + [0] * len(i0) + [1] * (len(sq) - i0[-1] - 1)
    t0, t1 = min(v[3] for *_, v in cs), max(v[4] for *_, v in cs)
    dm = max(max(abs(float(v[6])), abs(float(v[7]))) for *_, v in cs)
    pi = float(arb.pi())
    a = float(P.a)
    out(
        "  events and Gamma(I): %d intervals; Gamma(I) in [%.7f, %.7f]; stick at times in [%.4f, %.4f], window (%.4f, %.4f); smallest checked speed %.4f; |Gamma'| <= %.3f; one minimum (signs of Gamma' -, 0, +; Gamma'' > 0 in the middle): %s"
        % (
            len(cs),
            fl_down(g0.lower()) - 5e-8,
            fl_up(g1.upper()) + 5e-8,
            float(t0) - 5e-5,
            float(t1) + 5e-5,
            2 * pi + a,
            3 * pi - a,
            min(v[5] for *_, v in cs),
            dm + 5e-4,
            bool(uni),
        )
    )
    if not uni:
        raise Fail("laps")
    return cs, g0, g1, (cs[i0[0]][0] + cs[i0[-1]][0]) / 2


def orbit_sign(P, y, n, h="1e-9"):
    h = arb(h)
    y = arb(y)
    v = []
    for s in (-1, 1):
        setup(0, 0)
        x = TM((y + s * h))
        z = x
        [z := Gamma(z, P) for _ in range(n)]
        v.append((z - x).c0().real)
    setup(3, (2 * h).upper())
    G = Gamma(var(y), P)
    a, b = rng(G, h * (1 + arb("1e-10")))
    return v, bool(a > y + h or b < y - h)


def no_period(P, lo, hi, k, out):
    """zeros of Gamma^k - id in [lo, hi]"""

    def test(c, rho, it, inf):
        a, b = rng(it[k] - it[0], rho)
        if a > 0:
            return (1, a, b)
        if b < 0:
            return (-1, a, b)
        d0, d1 = rng(it[k] - it[0], rho, 1)
        return (0, d0, d1) if d1 < 0 else None

    cs = cover(lo, hi, P, test, k, 0.002)
    q = [v[0] for *_, v in cs]
    i0 = [i for i, x in enumerate(q) if x == 0]
    one = i0 == list(range(i0[0], i0[-1] + 1))
    a, b = cs[i0[0]][0] - cs[i0[0]][1], cs[i0[-1]][0] + cs[i0[-1]][1]
    out(
        "  Gamma^%d - id: %d intervals, no zero outside [%.8f, %.8f], derivative in [%.3f, %.3f] there: %s"
        % (
            k,
            len(cs),
            a,
            b,
            min(float(cs[i][2][1]) for i in i0) - 1e-3,
            max(float(cs[i][2][2]) for i in i0) + 1e-3,
            one,
        )
    )
    return one, a, b


def attracting(P, p, M, orb, steps, cc, out):
    """Proposition O.3 (b): Gamma^3 maps K = [p - 1e-5, p + 1e-5] into its interior, multiplier in M, Gamma^j(K) does not contain c, the critical orbit enters K"""
    h = arb("1e-5")
    p = arb(p)
    it, _ = iterates(p, h * (1 + arb("1e-10")), P, 3)
    a, b = rng(it[3], h)
    d = rng(it[3], h, 1)
    r = [rng(x, h) for x in it[:3]]
    ok = a > p - h and b < p + h and d[0] > arb(M[0]) and d[1] < arb(M[1]) and all(x[0] > cc or x[1] < cc for x in r)
    en = [n for n, x in enumerate(orb, 1) if abs(x - p) < h]
    pat = "".join("+" if x[0] > cc else "-" for x in (r[1], r[2], r[0]))
    out(
        "  (b) Gamma^3(K) in the interior of K, derivative on K in [%.5f, %.5f], no critical point in the orbit of K: %s; first Gamma^n(c) in K: n = %d; all later ones of the same class: %s; signs of Gamma^(n+1), Gamma^(n+2), Gamma^(n+3): %s"
        % (d[0], d[1], ok, en[0], all((n in en) for n in range(en[0], len(orb) + 1, 3)), pat)
    )
    return ok


def almost_all(P, lo, hi, U0, K1, m, out):
    """Proposition O.3 (c): the facts about U0, K1 and the expansion outside U0"""
    u0, u1 = arb(U0[0]), arb(U0[1])
    k0, k1 = arb(K1[0]), arb(K1[1])

    def on(a, b, k, f, r0=0.002):
        return cover(float(a) - 1e-12, float(b) + 1e-12, P, f, k, r0)

    f1 = lambda c, rho, it, inf: (lambda v: v if v[0] > u0 and v[1] < u1 else None)(rng(it[3], rho))
    f2 = lambda c, rho, it, inf: rng(it[3], rho)
    A1 = on(u0, u1, 3, f1)
    A2 = []
    D = [(min(v[0] for *_, v in A1), max(v[1] for *_, v in A1))]  # D_1 = Gamma^3(closure U0) in U0
    for _ in range(m - 1):
        B = on(D[-1][0], D[-1][1], 3, f2, 0.0005)
        A2 += B
        D.append((min(v[0] for *_, v in B), max(v[1] for *_, v in B)))  # D_(j+1) = Gamma^3(D_j)
    if not (D[-1][0] > k0 and D[-1][1] < k1):
        raise Fail("D not in K1")

    def f3(c, rho, it, inf):
        v, d = rng(it[3], rho), rng(it[3], rho, 1)
        return (v, d) if v[0] > k0 and v[1] < k1 and d[0] > -1 and d[1] < 1 else None

    A3 = on(k0, k1, 3, f3)
    dm = max(max(abs(float(v[1][0])), abs(float(v[1][1]))) for *_, v in A3)
    cnt = [0, 0, 0]

    def expd(c, rho, it, inf):
        d1 = rng(it[1], rho, 1)
        if not (d1[0] > 0 or d1[1] < 0):
            return None
        for j in (1, 2, 3):
            if j > 1:
                v = rng(it[j - 1], rho)
                if v[0] > u0 and v[1] < u1:
                    return j  # nothing to prove for iterates from here on: the orbit has met U0
            d = rng(it[j], rho, 1)
            if d[0] > arb("1.05") or d[1] < -arb("1.05"):
                return j
        return None

    B1 = cover(lo, float(u0) + 1e-12, P, expd, 3, 0.002)
    B2 = cover(float(u1) - 1e-12, hi, P, expd, 3, 0.002)
    for *_, j in B1 + B2:
        cnt[j - 1] += 1
    out(
        "  (c) Gamma^3(U0) in U0: %d intervals; the iterate number %d of Gamma^3 maps U0 into K1: %d intervals more; Gamma^3(K1) in the interior of K1 with |(Gamma^3)'| <= %.5f: %d; expansion >= 1.05 outside U0 with j = 1, 2, 3 on %d, %d, %d intervals"
        % (len(A1), m, len(A2), dm + 1e-5, len(A3), *cnt)
    )


def schwarzian(P, lo, hi, out):
    def test(c, rho, it, inf):
        d1, d2, d3 = [
            (lambda v: (v[0] + v[1]) / 2 + arb(0, ((v[1] - v[0]) / 2).upper()))(rng(it[1], rho, k)) for k in (1, 2, 3)
        ]
        q = 2 * d3 * d1 - 3 * d2 * d2
        return q.upper() if q < 0 else None

    cs = cover(lo, hi, P, test, 1, 0.002)
    out(
        "  Schwarzian derivative: 2 Gamma''' Gamma' - 3 Gamma''^2 <= %.4f on I, %d intervals"
        % (max(float(v) for *_, v in cs) + 1e-4, len(cs))
    )


def main(out):
    ctx.prec = 130
    T = time.time()
    out("Theorems 12.4 and 12.5, reference point (0.4, 2), I = [-0.7640, -0.4379]")
    P = params("0.4", "2")
    P.txt = ("0.4", "2")
    cs, g0, g1, cg = basic(P, -0.7640, -0.4379, out)
    x = arb("-0.6843231375180145")
    v, d, dd = value_derivs(x, P)
    s = [(value_derivs(arb(t), P)[0] - arb(t)) for t in ("-0.684323137518015", "-0.684323137518014")]
    out(
        "  fixed point: Gamma - id > 0 and < 0 at the two decimals of the statement: %s %s; Gamma'(p) = %s"
        % (s[0] > 0, s[1] < 0, d.str(12))
    )
    for y in ("-0.755883385559", "-0.659669548324"):
        v, dj = orbit_sign(P, y, 5)
        out(
            "  Gamma^5(x) - x at %s -+ 1e-9: %s, %s; Gamma of the interval disjoint from it: %s"
            % (y, v[0].str(8), v[1].str(8), dj)
        )
    no_period(P, -0.7640, -0.4379, 3, out)
    c, sg, dm, orb = kneading(P, cg)
    a, b, ok = first_zero(sg)
    out(
        "  c = %s, |Gamma^n(c) - c| >= %.3g for n <= 120; signs %s"
        % (c.str(22), dm, "".join("+" if e > 0 else "-" for e in sg))
    )
    out(
        "  D > 0 on [0, t1], D(t2) < 0: %s; t = %s; in the interval of the statement: %s; entropy %s"
        % (
            ok,
            a.str(18),
            bool(a > arb("0.64240988211771") and b < arb("0.64240988211792")),
            (-((a + b) / 2).log()).str(15),
        )
    )
    for bt, kp, lo, hi, G, ps, dp, n, y, cp, h in PTS:
        out("Theorem O.2 and Proposition O.3 at (%s, %s), I = [%s, %s]" % (bt, kp, lo, hi))
        P = params(bt, kp)
        P.txt = (bt, kp)
        cs, g0, g1, cg = basic(P, lo, hi, out, 0.0015)
        out("  Gamma(I) in the interval of the table: %s" % bool(g0 > arb(str(G[0])) and g1 < arb(str(G[1]))))
        e = arb("1e-12")
        s = [(value_derivs(arb(ps) + q, P)[0] - arb(ps) - q) for q in (-e, e)]
        d = value_derivs(ps, P)[1]
        out(
            "  fixed point within 1e-12 of %s: %s; |Gamma' - table| < 1e-6: %s"
            % (ps, bool(s[0] > 0 and s[1] < 0), bool(abs(d - arb(str(dp))) < arb("1e-6")))
        )
        v, dj = orbit_sign(P, y, n)
        out("  period %d: Gamma^n(x) - x at y -+ 1e-9: %s, %s; disjoint: %s" % (n, v[0].str(6), v[1].str(6), dj))
        if n == 5:
            no_period(P, lo, hi, 3, out)
        c, sg, dm, orb = kneading(P, cg)
        a, b, ok = first_zero(sg)
        q = -((a + b) / 2).log()
        out(
            "  c = %s (table %s); D > 0 before the zero: %s; entropy %s (table %s), e^h = %s"
            % (c.str(14), cp, ok, q.str(14), h, q.exp().str(13))
        )
        if (bt, kp) == ("0.39", "2.0"):
            attracting(P, "-0.6594975286", ("-0.075", "-0.065"), orb, 6, c + arb(0, arb("1e-100")), out)
            almost_all(P, lo, hi, ("-0.677", "-0.643"), ("-0.668", "-0.652"), 2, out)
            schwarzian(P, lo, hi, out)
        if (bt, kp) == ("0.38", "2.1"):
            attracting(P, "-0.6280558824", ("0.137", "0.139"), orb, 9, c + arb(0, arb("1e-100")), out)
            almost_all(P, lo, hi, ("-0.651", "-0.598"), ("-0.640", "-0.610"), 3, out)
        out("  (%.0f s)" % (time.time() - T))


if __name__ == "__main__":
    main(lambda *x: print(*x, flush=True))
