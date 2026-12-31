"""Second proof of Theorems 8.7, 8.8 and Proposition 8.9 (twist of the asymmetric motion on kappa = 2, motion with three crossings).

Written without the modules balljet.py, cap_twist2.py, cap_twist_branch.py, cap_three_twist.py.  Differences to the first proof:
  - the fixed points are found from the flights themselves (Krawczyk operator), not from the closed form of Theorem 7.1;
  - the normal form is computed with time-one maps of Hamiltonian flows (Lie series), so that all coordinates preserve area and b2 needs
    no correction formula;
  - the dependence on a parameter is carried by Taylor models: a number is a polynomial in the parameter b, |b| <= r complex, with ball
    coefficients, and a bound e of the rest on that disc.  Derivatives of the rest are bounded by Cauchy's estimate.
Units F = omega = 1."""

import sys, time, math
from flint import arb, acb, acb_poly, ctx

ctx.prec = 200
PI = arb.pi()


class C:
    n = 0
    r = arb(0)
    approx = False


def setup(n, r):
    C.n = n
    C.r = arb(r)
    C.approx = False


def up(x):
    return abs(x).upper()


class TM:
    __slots__ = ("p", "e")

    def __init__(s, p, e=None):
        s.p = p if isinstance(p, acb_poly) else acb_poly([acb(p)])
        s.e = e if e is not None else arb(0)

    def bound(s):
        t = arb(0)
        q = arb(1)
        for c in s.p.coeffs():
            t = t + up(c) * q
            q = q * C.r
        return (t + s.e).upper()

    def __add__(s, o):
        if type(o) is not TM:
            return TM(s.p + acb(o), s.e)
        return TM(s.p + o.p, (s.e + o.e).upper())

    __radd__ = __add__

    def __neg__(s):
        return TM(-s.p, s.e)

    def __sub__(s, o):
        return s + (-o)

    def __rsub__(s, o):
        return (-s) + o

    def __mul__(s, o):
        if type(o) is not TM:
            o = acb(o)
            return TM(s.p * o, (s.e * up(o)).upper())
        q = s.p * o.p
        cs = q.coeffs()
        if C.approx:
            return TM(acb_poly(cs[: C.n + 1])) if len(cs) > C.n + 1 else TM(q)
        e = arb(0)
        if len(cs) > C.n + 1:
            w = C.r ** (C.n + 1)
            for c in cs[C.n + 1 :]:
                e = e + up(c) * w
                w = w * C.r
            q = acb_poly(cs[: C.n + 1])
        if s.e > 0 or o.e > 0:
            e = e + s.e * o.bound() + o.e * s.bound()
        return TM(q, e.upper())

    __rmul__ = __mul__

    def c0(s):
        cs = s.p.coeffs()
        return cs[0] if cs else acb(0)

    def split(s):
        c = s.c0()
        return c, TM(s.p - c, s.e)

    def series(s, a, rest):
        """sum a[k] u^k, u = s - s(0), k <= m = len(a) - 1; rest(U, m) bounds the rest of the series for |u| <= U"""
        c, u = s.split()
        r = TM(a[-1])
        for x in reversed(a[:-1]):
            r = r * u + x
        if not C.approx and (u.p.length() > 0 or u.e > 0):
            U = u.bound()
            r = TM(r.p, (r.e + rest(U, len(a) - 1)).upper())
        return r

    def _m(s):
        return C.n + 2 if s.p.length() > 1 or s.e > 0 else 0

    def inv(s):
        c = s.c0()
        m = s._m()
        i = 1 / c
        a = [i]
        for _ in range(m):
            a.append(-a[-1] * i)

        def rest(U, m):
            q = (U * up(i)).upper()
            if not q < 1:
                raise Fail("division")
            return up(i) * q ** (m + 1) / (1 - q)

        return s.series(a, rest)

    def __truediv__(s, o):
        return s * o.inv() if type(o) is TM else s * (1 / acb(o))

    def __rtruediv__(s, o):
        return s.inv() * o

    def __pow__(s, k):
        r = TM(1)
        for _ in range(k):
            r = r * s
        return r

    def sqrt(s):
        c = s.c0()
        m = s._m()
        a = [c.sqrt()]
        for k in range(1, m + 1):
            a.append(a[-1] * (arb(3) / 2 - k) / k / c)

        def rest(U, m):
            B = acb(c.real + arb(0, U), c.imag + arb(0, U))
            k = arb(1)
            if not (c.real - U > 0):
                raise Fail("square root")
            for j in range(1, m + 2):
                k = k * (arb(3) / 2 - j) / j
            return up(k) * up(B.sqrt()) * (U / (up(c) * 0 + abs(c).lower() - U)) ** (m + 1)

        return s.series(a, rest)

    def _trig(s, sh):
        c = s.c0()
        sn, cn = c.sin(), c.cos()
        cyc = [sn, cn, -sn, -cn]
        m = s._m()
        a = []
        f = arb(1)
        for k in range(m + 1):
            if k:
                f = f / k
            a.append(cyc[(k + sh) % 4] * f)

        def rest(U, m):
            g = arb(1)
            for j in range(1, m + 2):
                g = g / j
            return (
                g * U ** (m + 1) * (up(sn) + up(cn)) * U.exp()
            )  # |sin|, |cos| <= (|sin c| + |cos c|) e^U on the disc of radius U

        return s.series(a, rest)

    def sin(s):
        return s._trig(0)

    def cos(s):
        return s._trig(1)

    def deriv_range(s, rho, k=0):
        """enclosure of the k-th derivative (k = 0, 1) for real |b| <= rho; polynomial part and Cauchy's estimate of the rest"""
        q = s.p
        rho = arb(rho)
        if k:
            q = q.derivative()
        v = q(acb(arb(0, rho)))
        return v.real + arb(0, (s.e if k == 0 else s.e / (C.r - rho)).upper())


class Fail(Exception):
    pass


def mid(z):
    return TM(acb_poly([acb(c.real.mid(), c.imag.mid()) for c in z.p.coeffs()]))


def ball(z, r):
    return TM(z.p, (z.e + r).upper())


def f0(z):
    return float(up(z.c0()))


ZERO = 0


def isz(c):
    return type(c) is int


# ------------------------------------------------ polynomials in two variables, truncated at the degree N; the int 0 is the exact zero
class Ring:
    def __init__(s, N):
        s.N = N
        s.mon = [(i, d - i) for d in range(N + 1) for i in range(d, -1, -1)]
        s.ix = {m: k for k, m in enumerate(s.mon)}
        s.n = len(s.mon)
        s.tab = []
        for a, (i, j) in enumerate(s.mon):
            for b, (k, l) in enumerate(s.mon):
                if i + j + k + l <= N:
                    s.tab.append((a, b, s.ix[(i + k, j + l)]))
        s.zero = [ZERO] * s.n

    def const(s, c):
        r = list(s.zero)
        r[0] = c
        return r

    def var(s, k, c=ZERO):
        r = s.const(c)
        r[1 + k] = TM(1)
        return r

    def mul(s, p, q):
        r = list(s.zero)
        nz = [not isz(c) for c in p]
        nq = [not isz(c) for c in q]
        for a, b, c in s.tab:
            if nz[a] and nq[b]:
                r[c] = r[c] + p[a] * q[b]
        return r


def add(p, q):
    return [b if isz(a) else a if isz(b) else a + b for a, b in zip(p, q)]


def sub(p, q):
    return [a if isz(b) else -b if isz(a) else a - b for a, b in zip(p, q)]


def scal(c, p):
    return [ZERO if isz(a) else a * c for a in p]


def nil(p):
    q = list(p)
    q[0] = ZERO
    return q


def apply1(R, ders, p):
    u = nil(p)
    r = R.const(ders[R.N])
    for k in range(R.N - 1, -1, -1):
        r = R.mul(r, u)
        r[0] = r[0] + ders[k]
    return r


def psincos(R, p):
    s, c = p[0].sin(), p[0].cos()
    cyc = [s, c, -s, -c]
    f = [arb(1)]
    for k in range(1, R.N + 1):
        f.append(f[-1] / k)
    return apply1(R, [cyc[k % 4] * f[k] for k in range(R.N + 1)], p), apply1(
        R, [cyc[(k + 1) % 4] * f[k] for k in range(R.N + 1)], p
    )


def psqrt(R, p):
    s = p[0].sqrt()
    i = p[0].inv()
    d = [s]
    for k in range(1, R.N + 1):
        d.append(d[-1] * i * ((arb(3) / 2 - k) / k))
    return apply1(R, d, p)


def pinv(R, p):
    i = p[0].inv()
    d = [i]
    for k in range(1, R.N + 1):
        d.append(-(d[-1] * i))
    return apply1(R, d, p)


# ------------------------------------------------ one flight across the gap; sg = -1 to the left, +1 to the right
def dist(sg, ph, W, th, be):
    a = ph + th
    return W * th + (ph.cos() - a.cos() - th * ph.sin()) * sg - be * th * th * (arb(1) / 2)


def speed(sg, ph, W, th, be):
    return W + ((ph + th).sin() - ph.sin()) * sg - be * th


def flight_time(sg, ph, W, be, ka, guess):
    """the zero th of dist - ka near guess, for all values in the Taylor models; Krawczyk operator with polynomial center"""
    C.approx = True
    pc, Wc, bc = mid(ph), mid(W), mid(be)
    c = TM(guess) if type(guess) is not TM else guess
    for _ in range(60):
        st = (dist(sg, pc, Wc, c, bc) - ka) / speed(sg, pc, Wc, c, bc)
        c = mid(c - st)
        if float(st.bound()) < 2.0 ** (-ctx.prec + 24):
            break
    Y = mid(speed(sg, pc, Wc, c, bc).inv())
    C.approx = False
    v0 = (Y * (dist(sg, ph, W, c, be) - ka)).bound()
    r = (2 * v0 + arb(2) ** (-ctx.prec + 30)).upper()
    for _ in range(14):
        k = (v0 + (Y * speed(sg, ph, W, ball(c, r), be) - 1).bound() * r).upper()
        if k < r:
            return ball(c, k)
        r = 2 * r
    raise Fail("flight time")


def flight(R, sg, ph, E, be, ka, th0):
    """series of the phase and of the energy E = W^2/2 after the flight; th0 is the flight time of the constant terms"""
    W = psqrt(R, scal(2, E))
    s0, c0 = psincos(R, ph)
    th = R.const(th0)
    d = 1
    h = arb(1) / 2
    while True:
        s1, c1 = psincos(R, add(ph, th))
        V = sub(add(W, scal(sg, sub(s1, s0))), [ZERO if isz(x) else x * be for x in th])
        if d > R.N:
            break
        D = add(R.mul(W, th), scal(sg, sub(sub(c0, c1), R.mul(th, s0))))
        t2 = R.mul(th, th)
        D = sub(D, [ZERO if isz(x) else x * be * h for x in t2])
        D[0] = ZERO
        th = sub(th, R.mul(D, pinv(R, V)))
        d *= 2  # the constant term of D vanishes because th0 is the flight time
    return add(ph, th), scal(h, R.mul(V, V)), V[0]


def compose_flights(R, ph0, E0, be, ka, signs, guesses):
    ph, E = R.var(0, ph0), R.var(1, E0)
    ths = []
    vs = []
    for sg, g in zip(signs, guesses):
        W0 = (E[0] * 2).sqrt()
        if C.approx:
            pc, Wc, bc = mid(ph[0]), mid(W0), mid(be)
            t = g if type(g) is TM else TM(g)
            for _ in range(60):
                st = (dist(sg, pc, Wc, t, bc) - ka) / speed(sg, pc, Wc, t, bc)
                t = mid(t - st)
                if float(st.bound()) < 2.0 ** (-ctx.prec + 24):
                    break
        else:
            t = flight_time(sg, ph[0], W0, be, ka, g)
        ths.append(t)
        ph, E, v = flight(R, sg, ph, E, be, ka, t)
        vs.append(v)
    return ph, E, ths, vs


R1 = Ring(1)


def newton(ph, E, be, ka, signs, g, total, tol):
    for it in range(60):
        p, e, ths, _ = compose_flights(R1, ph, E, be, ka, signs, g)
        g = [mid(t) for t in ths]
        f = (p[0] - ph - total, e[0] - E)
        a, b, c, d = p[1] - 1, p[2], e[1], e[2] - 1
        i = (a * d - b * c).inv()
        s = ((d * f[0] - b * f[1]) * i, (a * f[1] - c * f[0]) * i)
        ph, E = mid(ph - s[0]), mid(E - s[1])
        if float((s[0].bound() + s[1].bound())) < tol:
            break
    return ph, E, g, (a, b, c, d, i)


def fixed_point(ph, E, be, ka, signs, guesses, total):
    """zero of (phase after the flights - ph - total, energy after the flights - E) for all values of the parameter: Newton for the
    polynomial part, Krawczyk operator for the rest"""
    n, r0 = C.n, C.r
    C.approx = True
    tol = 2.0 ** (-ctx.prec + 50)
    C.n = 0
    ph, E, g, _ = newton(TM(ph), TM(E), TM(mid(be).c0()), ka, signs, [TM(x) for x in guesses], total, tol)
    C.n = n
    ph, E, g, (a, b, c, d, i) = newton(ph, E, mid(be), ka, signs, g, total, tol)
    Y = [[mid(d * i), mid(-(b * i))], [mid(-(c * i)), mid(a * i)]]
    C.approx = False
    p, e, ths, _ = compose_flights(R1, ph, E, be, ka, signs, g)
    f = (p[0] - ph - total, e[0] - E)
    s = [(Y[k][0] * f[0] + Y[k][1] * f[1]).bound() for k in (0, 1)]
    r = [(2 * x + arb(2) ** (-ctx.prec + 45)).upper() for x in s]
    for _ in range(14):
        p, e, ths, vs = compose_flights(R1, ball(ph, r[0]), ball(E, r[1]), be, ka, signs, g)
        D = [[p[1] - 1, p[2]], [e[1], e[2] - 1]]
        A = [[(Y[k][0] * D[0][j] + Y[k][1] * D[1][j] - (1 if k == j else 0)).bound() for j in (0, 1)] for k in (0, 1)]
        K = [(s[k] + A[k][0] * r[0] + A[k][1] * r[1]).upper() for k in (0, 1)]
        if K[0] < r[0] and K[1] < r[1]:
            return ball(ph, K[0]), ball(E, K[1]), g
        r = [2 * x for x in r]
    raise Fail("fixed point")


# ------------------------------------------------ normal form with Hamiltonian flows, in independent variables z, z* (z* = conj z on real points)
def dz(R, p, k):
    r = list(R.zero)
    for a, m in enumerate(R.mon):
        if m[k] and not isz(p[a]):
            r[R.ix[(m[0] - 1, m[1]) if k == 0 else (m[0], m[1] - 1)]] = p[a] * m[k]
    return r


def bracket(R6, f, H):
    return scal(acb(0, -2), sub(R6.mul(dz(R6, f, 0), dz(R6, H, 1)), R6.mul(dz(R6, f, 1), dz(R6, H, 0))))


def flow(R, R6, K, t):
    """the coordinates (z, z*) after the time t = 1 or -1 of the flow of K, truncated at the degree R.N"""
    out = []
    for k in (0, 1):
        f = R6.var(k)
        r = list(f)
        c = arb(1)
        for j in range(1, R.N + 1):
            f = bracket(R6, f, K)
            c = c * t / j
            r = add(r, scal(c, f))
        out.append([r[R6.ix[m]] for m in R.mon])
    return out


def comp(R, P, Q):
    """P o Q for pairs of series without constant term"""
    pw = [[R.const(TM(1))], [R.const(TM(1))]]
    for k in (0, 1):
        for _ in range(R.N):
            pw[k].append(R.mul(pw[k][-1], Q[k]))
    out = [list(R.zero), list(R.zero)]
    for a, (i, j) in enumerate(R.mon):
        if a == 0 or (isz(P[0][a]) and isz(P[1][a])):
            continue
        m = R.mul(pw[0][i], pw[1][j])
        out = [o if isz(p[a]) else add(o, [ZERO if isz(x) else x * p[a] for x in m]) for o, p in zip(out, P)]
    return out


def has0(z):
    return abs(z.c0()).lower() <= z.e


def normal_form(R, F, last=None):
    """F: pair of series in the canonical coordinates (x, y) with F(0) = 0.  Returns cos(theta), lambda, the coefficients b1 (and b2) in the
    orientation in which 0 < theta < pi, g02 g02*, and 64 h40 h04 = |d|^2 for the coefficient d of the resonance of order four.
    """
    m11, m12, m21, m22 = F[0][1], F[0][2], F[1][1], F[1][2]
    cs = (m11 + m22) * (arb(1) / 2)
    sn = (1 - cs * cs).sqrt()
    neg = m12.c0().real.mid() > 0
    sp = -sn if neg else sn
    I1 = acb(0, 1)  # oriented angle theta' with m12 sin(theta') < 0
    la, li = cs + sp * I1, cs - sp * I1
    c = (-(m12 * sp * 4).inv()).sqrt()
    w = [c * m12, c * (la - m11)]
    ws = [c * m12, c * (li - m11)]  # eigenvectors; [w, w*] = i/2, so dx dy = dY1 dY2
    lin = [list(R.zero) for _ in range(2)]
    for k in (0, 1):
        lin[k][1], lin[k][2] = w[k], ws[k]
    G = comp(R, F, lin)
    id_ = acb(0, -2)  # the inverse of [w, w*]
    sc = lambda x, p: [ZERO if isz(y) else y * x for y in p]
    T = [scal(id_, sub(sc(ws[1], G[0]), sc(ws[0], G[1]))), scal(id_, sub(sc(w[0], G[1]), sc(w[1], G[0])))]
    out = dict(cos=cs, lam=la if not neg else li, det=m11 * m22 - m12 * m21)
    if not (
        has0(T[0][1] - la)
        and has0(T[0][2])
        and has0(T[1][1])
        and has0(T[1][2] - li)
        and has0(w[0] * ws[1] - w[1] * ws[0] - acb(0, arb(1) / 2))
    ):
        raise Fail("linear part")
    T[0][1], T[0][2], T[1][1], T[1][2] = la, ZERO, ZERO, li
    out["g02sq"] = T[0][R.ix[(0, 2)]] * T[1][R.ix[(2, 0)]] * 4
    R6 = Ring(R.N + 1)
    N4 = ZERO
    top = R.N + 1 if last is None else last
    for m in range(3, top + 1):
        # E = N^{-1} o T with N = R o flow(N4): its terms of degree m - 1 are the Hamiltonian vector field of H_m
        E = [sc(li, T[0]), sc(la, T[1])]
        if m > 4:
            Q = list(R6.zero)
            Q[R6.ix[(2, 2)]] = N4
            E = comp(R, flow(R, R6, Q, -1), E)
        H = {(k, m - k): TM(0) for k in range(m + 1)}
        for a, (i, j) in enumerate(R.mon):
            if i + j == m - 1:
                H[(i, j + 1)] = H[(i, j + 1)] + E[0][a] * (acb(0, arb(1) / 2) / m)
                H[(i + 1, j)] = H[(i + 1, j)] + E[1][a] * (acb(0, arb(-1) / 2) / m)
        for a, (i, j) in enumerate(R.mon):  # test: P1 = -2i dH/dz*, P2 = 2i dH/dz
            if i + j == m - 1 and not (
                has0(E[0][a] - H[(i, j + 1)] * acb(0, -2 * (j + 1)))
                and has0(E[1][a] - H[(i + 1, j)] * acb(0, 2 * (i + 1)))
            ):
                raise Fail("not symplectic")
        if m == 4:
            N4 = H[(2, 2)]
            out["b1"] = N4 * (8 if neg else -8)
            out["dd"] = H[(4, 0)] * H[(0, 4)] * 64
        if m == 6:
            out["b2"] = H[(3, 3)] * (24 if neg else -24)
        if m == top:
            break
        K = list(R6.zero)
        for (i, j), h in H.items():
            if i != j:
                K[R6.ix[(i, j)]] = -(h / (1 - (la ** (i - j) if i > j else li ** (j - i))))
        T = comp(R, flow(R, R6, K, -1), comp(R, T, flow(R, R6, K, 1)))
    return out


R2, R3, R5 = Ring(2), Ring(3), Ring(5)


def birkhoff(R, fp, be, ka, signs, last=None):
    ph, E, g = fp
    p, e, ths, vs = compose_flights(R, ph, E, be, ka, signs, g)
    p[0] = ZERO
    e[0] = ZERO
    o = normal_form(R, (p, e), last=last)
    o["speeds"] = vs
    o["times"] = ths
    return o


def par(c):
    return TM(acb_poly([acb(c), acb(1)]))


# ------------------------------------------------ the function (1 + 2 cos theta) b1, which has no pole at lambda^3 = 1
def hat_b1(F):
    """only the monomials z^2 z*, z z*^2 of the cubic Hamiltonian are removed; the effect of h30 z^3 + h03 z*^3 on b1 is added in closed form"""
    R = R3
    m11, m12, m21, m22 = F[0][1], F[0][2], F[1][1], F[1][2]
    cs = (m11 + m22) * (arb(1) / 2)
    sn = (1 - cs * cs).sqrt()
    neg = m12.c0().real.mid() > 0
    sp = -sn if neg else sn
    I1 = acb(0, 1)
    la, li = cs + sp * I1, cs - sp * I1
    c = (-(m12 * sp * 4).inv()).sqrt()
    w = [c * m12, c * (la - m11)]
    ws = [c * m12, c * (li - m11)]
    lin = [list(R.zero) for _ in range(2)]
    for k in (0, 1):
        lin[k][1], lin[k][2] = w[k], ws[k]
    G = comp(R, F, lin)
    id_ = acb(0, -2)
    sc = lambda x, p: [ZERO if isz(y) else y * x for y in p]
    T = [scal(id_, sub(sc(ws[1], G[0]), sc(ws[0], G[1]))), scal(id_, sub(sc(w[0], G[1]), sc(w[1], G[0])))]
    if not (has0(T[0][1] - la) and has0(T[0][2]) and has0(T[1][1]) and has0(T[1][2] - li)):
        raise Fail("linear part")
    T[0][1], T[0][2], T[1][1], T[1][2] = la, ZERO, ZERO, li
    R6 = Ring(4)

    def ham(E, m):
        H = {(k, m - k): TM(0) for k in range(m + 1)}
        for a, (i, j) in enumerate(R.mon):
            if i + j == m - 1:
                H[(i, j + 1)] = H[(i, j + 1)] + E[0][a] * (acb(0, arb(1) / 2) / m)
                H[(i + 1, j)] = H[(i + 1, j)] + E[1][a] * (acb(0, arb(-1) / 2) / m)
        for a, (i, j) in enumerate(R.mon):
            if i + j == m - 1 and not (
                has0(E[0][a] - H[(i, j + 1)] * acb(0, -2 * (j + 1)))
                and has0(E[1][a] - H[(i + 1, j)] * acb(0, 2 * (i + 1)))
            ):
                raise Fail("not symplectic")
        return H

    H = ham([sc(li, T[0]), sc(la, T[1])], 3)
    K = list(R6.zero)
    K[R6.ix[(2, 1)]] = -(H[(2, 1)] / (1 - la))
    K[R6.ix[(1, 2)]] = -(H[(1, 2)] / (1 - li))
    T = comp(R, flow(R, R6, K, -1), comp(R, T, flow(R, R6, K, 1)))
    E = [sc(li, T[0]), sc(la, T[1])]
    H = ham(E, 3)
    Q = list(R6.zero)
    Q[R6.ix[(3, 0)]] = H[(3, 0)]
    Q[R6.ix[(0, 3)]] = H[(0, 3)]  # T = R o flow(h30 z^3 + h03 z*^3) o flow(H4)
    E = comp(R, flow(R, R6, Q, -1), E)
    H4 = ham(E, 4)
    g02sq = H[(3, 0)] * H[(0, 3)] * 144
    q = ((1 + cs) * (1 - cs).inv()).sqrt()  # cot(theta/2); cos(3 theta/2)/sin(theta/2) = (2 cos theta - 1) q
    return H4[(2, 2)] * (8 if neg else -8) * (1 + 2 * cs) - g02sq * (2 * cs - 1) * q * (arb(1) / 2), g02sq, cs


def hat_at(fp, be, ka, signs):
    ph, E, g = fp
    p, e, ths, vs = compose_flights(R3, ph, E, be, ka, signs, g)
    p[0] = ZERO
    e[0] = ZERO
    return hat_b1((p, e))


def rho_A(b, ka=2.0):
    """floating point: the parameter rho < 0 of A with kappa_A(b, rho) = ka (Theorem 7.1), only used as an initial guess"""
    f = (
        lambda r: math.sqrt(1 - (math.pi * b / 2 / math.cos(r)) ** 2)
        * (math.pi**2 / 2 * math.sin(r) / r - 2 * math.cos(r) - 2 * r * math.sin(r))
        - ka
    )
    lo, hi = 1e-9, math.acos(math.pi * b / 2) - 1e-9
    for _ in range(80):
        m = (lo + hi) / 2
        if f(m) > 0:
            lo = m
        else:
            hi = m
    return -(lo + hi) / 2


def guess_A(b):
    r = rho_A(b)
    ps = math.asin(math.pi * b / 2 / math.cos(r))
    W = math.pi / 2 * math.cos(ps) * math.sin(r) / r + b * r
    return ps - r, W * W / 2, (math.pi + 2 * r, math.pi - 2 * r)


def A_at(be):
    ph, E, g = guess_A(float(be.c0().real.mid()))
    return fixed_point(acb(ph), acb(E), be, 2, (-1, 1), g, 2 * PI)


def thm87():
    print("Theorem 8.7")
    ctx.prec = 240
    setup(6, arb("3e-5"))
    rho = arb("1.5e-5")
    be = par(arb("0.400015"))
    o = birkhoff(R5, A_at(be), be, 2, (-1, 1))
    b1, b2, cs = o["b1"], o["b2"], o["cos"]
    c = cs.deriv_range(rho)
    m = min(float((2 - 2 * t).lower()) for t in cheb(c)[1:7])
    print(
        "  on [0.4, 0.40003]: cos theta in",
        c.str(8, more=True),
        "; |lambda^m - 1| >= %.5f for m = 1, ..., 6" % (math.sqrt(m) - 1e-9),
    )
    d = piecewise(b1, rho, 1)
    v = piecewise(b2, rho, 0)
    print("  b1' in [%.4f, %.4f], b2 in [%.4f, %.4f]" % (d + v))
    setup(0, 0)
    s = []
    for t in ("0.40002856294585942126", "0.40002856294585942127", "0.4", "0.40003"):
        x = TM(arb(t))
        y = birkhoff(R3, A_at(x), x, 2, (-1, 1))["b1"].c0().real
        s.append(y)
        print("  b1(%s) = %s" % (t, y.str(8)))
    print("  sign change between the two decimals:", s[0] > 0, s[1] < 0, " at the ends:", s[2] > 0, s[3] < 0)
    x = arb("0.400028562945859421265") + arb(0, arb("1e-20"))
    setup(3, arb("1e-9"))
    o = birkhoff(R5, A_at(par(x.mid())), par(x.mid()), 2, (-1, 1))
    print(
        "  at beta_0: b1' = %s, b2 = %s, rotation number %s"
        % (
            o["b1"].deriv_range("1e-12", 1).str(10),
            o["b2"].deriv_range("1e-12").str(12),
            (o["cos"].deriv_range("1e-12").acos() / (2 * PI)).str(12),
        )
    )


def cheb(c):
    t = [arb(1), c]
    [t.append(2 * c * t[-1] - t[-2]) for _ in range(6)]
    return t


def piecewise(f, rho, k, n=200):
    """range of the k-th derivative on |b| <= rho by n pieces of the polynomial"""
    q = f.p.derivative() if k else f.p
    lo, hi = 1e99, -1e99
    e = (f.e if k == 0 else f.e / (C.r - rho)).upper()
    for i in range(n):
        x = rho * (2 * arb(i) + 1 - n) / n + arb(0, (rho / n * (1 + arb("1e-20"))).upper())
        v = q(acb(x)).real + arb(0, e)
        lo = min(lo, float(v.lower()))
        hi = max(hi, float(v.upper()))
    return lo - 1e-9 * abs(lo), hi + 1e-9 * abs(hi)


def cover(lo, hi, sign, n=7, prec=140):
    """hat b1 has the given sign on [lo, hi]: discs of radius r about centers c, on each a Taylor model"""
    ctx.prec = prec
    x = lo
    k = 0
    r = 1e-3
    worst = 1e99
    rmin = 1
    wb = 1e99
    while x < hi:
        rr = min(r, (hi - x) / 2 + 1e-9)
        setup(n, arb(rr))
        c = arb(x + rr)
        be = par(c)
        try:
            h, g, cs = hat_at(A_at(be), be, 2, (-1, 1))
            v = h.deriv_range(arb(rr))
            m = float((v if sign > 0 else -v).lower())
            ok = m > 0 and g.deriv_range(arb(rr)) > -1
        except Fail:
            ok = False
        if ok:
            k += 1
            worst = min(worst, m)
            rmin = min(rmin, rr)
            x = x + 2 * rr * (1 - 1e-6)
            r = min(1.3 * rr, 4e-3)
        else:
            r = rr / 2
            if r < 1e-9:
                print("  fails at", x)
                return False
    print(
        "  hat b1 %s 0 on [%.7f, %.7f]: %d discs, radius >= %.2g, |hat b1| >= %.5f"
        % (">" if sign > 0 else "<", lo, hi, k, rmin, worst)
    )
    return True


def thm88():
    print("Theorem 8.8")
    t = time.time()
    cover(0.34783, 0.40001, 1)
    cover(0.4000295, 0.46469, -1)
    print("  %.0f s" % (time.time() - t))
    ctx.prec = 240
    setup(0, 0)
    for nm, sh, ds in (
        ("beta_3", arb(1) / 2, ("0.37917881250420", "0.37917881250421")),
        ("beta_4", arb(0), ("0.41519716267356", "0.41519716267357")),
    ):
        v = []
        for t in ds:
            x = TM(arb(t))
            q = A_at(x)
            p, e, _, _ = compose_flights(R1, q[0], q[1], x, 2, (-1, 1), q[2])
            v.append(((p[1] + e[2]).c0().real / 2 + sh))
        print("  %s in (%s, %s): signs" % (nm, ds[0], ds[1]), v[0] < 0, v[1] > 0)
    setup(3, arb("1e-9"))
    x = par(arb("0.379178812504205"))
    h, g, cs = hat_at(A_at(x), x, 2, (-1, 1))
    print(
        "  at beta_3: |g02|^2 =",
        g.deriv_range("1e-14").str(12),
        ", hat b1 sqrt 3 =",
        (h.deriv_range("1e-14") * arb(3).sqrt()).str(12),
    )
    x = par(arb("0.415197162673565"))
    o = birkhoff(R3, A_at(x), x, 2, (-1, 1))
    print(
        "  at beta_4: b1/2 =",
        (o["b1"].deriv_range("1e-14") / 2).str(12),
        ", |d| =",
        o["dd"].deriv_range("1e-14").sqrt().str(12),
    )


def prop89():
    print("Proposition 8.9")
    ctx.prec = 240
    setup(0, 0)
    be = TM(arb("0.005"))
    s = (-1, 1, -1)
    fp = fixed_point(acb(0.11593), acb(1.2912**2 / 2), be, arb("0.8"), s, (0.90412, 1.28203, 0.95544), PI)
    o = birkhoff(R5, fp, be, arb("0.8"), s)
    c = o["cos"].c0().real
    T = cheb(c)
    print(
        "  phase %s, energy %s, flights %s"
        % (fp[0].c0().real.str(12), fp[1].c0().real.str(12), " ".join(t.c0().real.str(8) for t in o["times"]))
    )
    print(
        "  theta/2pi = %s, |lambda^3-1| = %s, |lambda^4-1| = %s, b1 = %s, b2 = %s"
        % (
            (c.acos() / (2 * PI)).str(12),
            (2 - 2 * T[3]).sqrt().str(8),
            (2 - 2 * T[4]).sqrt().str(8),
            o["b1"].c0().real.str(12),
            o["b2"].c0().real.str(12),
        )
    )
    print("  tr D sigma = 2 cos theta =", (2 * c).str(14), " tr D Phi =", (4 * c * c - 2).str(14))


if __name__ == "__main__":
    t = time.time()
    thm87()
    prop89()
    thm88()
    print("total time %.0f s" % (time.time() - t))
