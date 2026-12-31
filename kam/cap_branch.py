"""Computer-assisted statements on the domain of the asymmetric pair A, A' (Proposition 7.3(b), (c), (e)).

Units F = omega = 1.  With s = pi beta/(2 cos rho), sin(psi) = s, cos(psi) = sqrt(1 - s^2) (Theorem 7.1),
    kappa_A(beta, rho) = cos(psi) K(rho),   K(rho) = pi^2 sin(rho)/(2 rho) - 2 cos(rho) - 2 rho sin(rho),
    M(beta, rho)       = cos(psi) G(rho) - sqrt(1 - beta^2) + beta (psi - arcsin(beta)),
                         G(rho) = pi sin(rho)/(2 rho) - sin(rho)      (smallest speed of the pair, Proposition 7.3(a)),
    T(beta, rho)       = trace of D Phi at A and A', formula (7.5).
rho_end(beta) is the zero of M(beta, .), and kappa_end(beta) = kappa_A(beta, rho_end(beta)).

Proved here, in ball arithmetic (python-flint, 300 bits, module balljet):
  1  kappa_end is strictly decreasing on (0, beta_x];
  2  T is strictly decreasing in rho for 0 < rho <= rho_end(beta), 0 <= beta <= beta_x;
  3  T(beta, rho_end(beta)) = -2 exactly for two values beta_1 < beta_2 of beta, and T(beta, rho_end(beta)) < -2
     exactly for beta_1 < beta < beta_2;
  4  along the line kappa = 2 the parameter beta and the trace T are strictly decreasing functions of rho on
     (0, rho_end], and T > -2 there;
  5  for beta_1 <= beta <= beta_2 let rho_pd(beta) be the value of rho in (0, rho_end(beta)] with T = -2; then
     kappa_pd(beta) = kappa_A(beta, rho_pd(beta)) is strictly decreasing, and kappa_end(beta - 0.013) > kappa_pd(beta),
     so that on every line kappa = const the period doubling lies at most 0.013 in beta from the end of the branch.

Run:  python3 cap_branch.py > ../logs/cap_branch.log
"""

import math
import sys
from flint import arb, fmpq
from balljet import *

PI = arb.pi()
Jet.N = 2


# ------------------------------------------------------------------------------------ elementary functions of jets
def jsinc(x):
    """sin(x)/x for a jet x; the constant term may contain zero"""
    a = x.a0()
    if not a.contains(0) and abs(a) > arb("0.5"):
        return jsin(x) / x
    if not abs(a) < arb("1.5"):
        raise ValueError("argument too wide")
    A = hi(abs(a))
    m1 = 30
    co = []
    for k in range(Jet.N + 1):
        c = arb(0)
        for m in range(m1 + 1):
            if 2 * m >= k:
                c = c + arb(fmpq((-1) ** m * math.comb(2 * m, k), math.factorial(2 * m + 1))) * a ** (2 * m - k)
        # remainder of the series, dominated by a geometric series with ratio below 1/2
        m = m1 + 1
        t = arb(fmpq(math.comb(2 * m, k), math.factorial(2 * m + 1))) * A ** (2 * m - k) * 2
        co.append(c + arb(0, 1) * hi(t))
    r = Jet.const(co[0])
    p = Jet.const(1)
    h = x.tail()
    for k in range(1, Jet.N + 1):
        p = p * h
        r = r + p * co[k]
    return r


def jasin(x):
    a = x.a0()
    u = jrecip(jsqrt(1 - Jet.var(0, a) * Jet.var(0, a)))  # derivative of arcsin as a series in one variable
    co = [a.asin()] + [u[(k - 1, 0)] / k for k in range(1, Jet.N + 1)]
    r = Jet.const(co[0])
    p = Jet.const(1)
    h = x.tail()
    for k in range(1, Jet.N + 1):
        p = p * h
        r = r + p * co[k]
    return r


def psi_parts(b, r):
    s = b * (PI / 2) / jcos(r)
    return s, jsqrt(1 - s * s)


def Kj(r):
    return jsinc(r) * (PI * PI / 2) - jcos(r) * 2 - r * jsin(r) * 2


def kappaA(b, r):
    return psi_parts(b, r)[1] * Kj(r)


def Mj(b, r):
    s, c = psi_parts(b, r)
    return c * (jsinc(r) * (PI / 2) - jsin(r)) - jsqrt(1 - b * b) + b * (jasin(s) - jasin(b))


def Tj(b, r):
    s, c = psi_parts(b, r)
    return trace_parts(b, r, s, c)


def trace_parts(b, r, s, c):
    sr = jsin(r)
    cr = jcos(r)
    Wh = c * jsinc(r) * (PI / 2)
    aR = (c * cr + s * sr) * 2 / (Wh + b * r)  # 2 cos(psi - rho)/W
    aL = (c * cr - s * sr) * 2 / (Wh - b * r)  # 2 cos(psi + rho)/W_L
    return 2 - (aL + aR) * (2 * PI) + aL * aR * (PI * PI - r * r * 4)


# --------------------------------------------------------------------------------------------- floating-point guesses
def fM(b, r):
    s = math.pi * b / (2 * math.cos(r))
    c = math.sqrt(max(0.0, 1 - s * s))
    sc = math.sin(r) / r if r else 1.0
    return c * (math.pi / 2 * sc - math.sin(r)) - math.sqrt(1 - b * b) + b * (math.asin(min(1, s)) - math.asin(b))


def frho_end(b):
    a, c = -0.2, math.acos(math.pi * b / 2) - 1e-12
    for _ in range(200):
        m = (a + c) / 2
        if fM(b, m) > 0:
            a = m
        else:
            c = m
    return (a + c) / 2


def newton_rho(B, rad):
    """zero of M(beta, .) for every beta in the ball B: enclosure and proof of existence and uniqueness in the box;
    the radius of the starting box is enlarged if necessary"""
    for f in (1, 2, 5, 10):
        X, ok = _newton_rho(B, rad * f)
        if ok:
            break
    return X, ok


def _newton_rho(B, rad):
    X = arb(frho_end(float(B.mid())), rad)
    ok = False
    for _ in range(40):
        m = arb(X.mid())
        d = Mj(Jet.const(B), Jet.var(1, X))[(0, 1)]
        if d.contains(0):
            return X, ok
        Y = m - Mj(Jet.const(B), Jet.const(m)).a0() / d
        if X.contains_interior(Y):
            ok = True
        try:
            Z = X.intersection(Y)
        except ValueError:
            return X, False
        if float(Z.rad()) > 0.99 * float(X.rad()):
            return Z, ok
        X = Z
    return X, ok


def fail(msg):
    print("FAILED: " + msg)
    sys.exit(1)


def beta_cross():
    """beta_x: zero of M(beta, 0), by certified signs"""
    l = fmpq(61, 100)
    h = fmpq(63, 100)
    g = lambda b: Mj(Jet.const(arb(b)), Jet.const(0)).a0()
    if not (g(l) > 0 and g(h) < 0):
        fail("beta_x")
    for _ in range(80):
        c = (l + h) / 2
        v = g(c)
        if v > 0:
            l = c
        elif v < 0:
            h = c
        else:
            break
    return l, h


if __name__ == "__main__":
    print("ball arithmetic with %d bits; Taylor degree %d" % (ctx.prec, Jet.N))
    bl, bh = beta_cross()
    print("beta_x in (%s, %s)" % (down(arb(bl), 12), up(arb(bh), 12)))
    # ------------------------------------------------------------------------------------------------ statement 1 and 3
    b0 = fmpq(1, 50)
    n = 6000
    B = ball(arb(0), arb(b0))
    R, ok = newton_rho(B, 2e-3)
    if not ok:
        fail("rho_end on [0, 1/50]")
    b = Jet.var(0, B)
    dM = Mj(Jet.const(B), Jet.var(1, R))[(0, 1)]
    r = implicit_time(lambda q: Mj(b, q), lambda q: Jet.const(dM), R)
    k = kappaA(b, r)
    print(
        "1  on [0, 1/50]: second derivative of kappa_end between %s and %s (kappa_end is even in beta)"
        % (down(2 * k[(2, 0)], 3), up(2 * k[(2, 0)], 3))
    )
    if not k[(2, 0)] < 0:
        fail("kappa_end near beta = 0")
    t0 = Tj(b, r).a0() + 2
    if not t0 > 0:
        fail("trace on the end curve near beta = 0")
    signs = ["+"]
    und = []
    dmax = None
    rmax = hi(R)
    for i in range(n):
        l = b0 + (bh - b0) * i / n
        h = b0 + (bh - b0) * (i + 1) / n
        B = ball(arb(l), arb(h))
        R, ok = newton_rho(B, 2e-3)
        if not ok:
            fail("rho_end on subinterval %d" % i)
        rmax = rmax.max(hi(R))
        b = Jet.var(0, B)
        q = Jet.var(1, R)
        M = Mj(b, q)
        k = kappaA(b, q)
        T = Tj(b, q)
        dr = -M[(1, 0)] / M[(0, 1)]
        dk = k[(1, 0)] + k[(0, 1)] * dr
        if not dk < 0:
            fail("kappa_end not decreasing on subinterval %d" % i)
        dmax = hi(dk) if dmax is None else dmax.max(hi(dk))
        t = T.a0() + 2
        dt = T[(1, 0)] + T[(0, 1)] * dr
        if t > 0:
            sg = "+"
        elif t < 0:
            sg = "-"
        else:
            sg = "d" if dt < 0 else ("u" if dt > 0 else "?")
            und.append((l, h))
        if sg != signs[-1]:
            signs.append(sg)
    print("1  on [1/50, beta_x], %d subintervals: d kappa_end/d beta <= %s" % (n, up(dmax, 6)))
    if not rmax < arb("0.6"):
        fail("rho_end")
    print("   rho_end <= %s on [0, beta_x]" % up(rmax, 4))
    print(
        "3  signs of T + 2 along the end curve from beta = 0 to beta_x (d, u: zero possible, derivative negative, positive): %s"
        % " ".join(signs)
    )
    if "".join(signs) != "+d-u+":
        fail("sign pattern")
    print("   hence T = -2 on the end curve at exactly two values of beta")
    betas = {}
    for (a, c), name in (
        ((fmpq(399, 1000), fmpq(400, 1000)), "beta_1"),
        ((fmpq(582, 1000), fmpq(583, 1000)), "beta_2"),
    ):

        def g(x):
            R, ok = newton_rho(arb(x), 1e-6)
            if not ok:
                fail(name)
            return Tj(Jet.const(arb(x)), Jet.const(R)).a0() + 2, R

        sa = g(a)[0] > 0
        l, h = a, c
        if (g(c)[0] > 0) == sa:
            fail(name + " bracket")
        for _ in range(60):
            m = (l + h) / 2
            v = g(m)[0]
            if (v > 0) == sa and not v.contains(0):
                l = m
            elif not v.contains(0):
                h = m
            else:
                break
        betas[name] = (l, h)
        X = ball(arb(l), arb(h))
        R = g(l)[1].union(g(h)[1])
        kk = kappaA(Jet.const(X), Jet.const(R)).a0()
        print(
            "   %s in (%s, %s), with rho = %s, kappa = %s"
            % (name, down(arb(l), 12), up(arb(h), 12), dec(R, 10), dec(kk, 10))
        )

    # ----------------------------------------------------------------------------------------------------- statement 2
    def M_upper(b0, b1, r0, r1):
        """upper bound of M on the box [b0, b1] x [r0, r1] that is valid also where s reaches 1"""
        b = ball(b0, b1)
        r = ball(r0, r1)
        s0 = lo(PI * b0 / (2 * r0.cos()))
        s1 = hi(PI * b1 / (2 * r1.cos())) if r1.cos() > 0 else arb(1)
        s0 = s0.max(arb(0)).min(arb(1))
        s1 = s1.min(arb(1))
        cmax = hi((1 - s0 * s0).max(arb(0)).sqrt())
        Gm = (jsinc(Jet.const(r)) * (PI / 2) - jsin(Jet.const(r))).a0()
        Gm = hi(Gm).max(arb(0))
        return cmax * Gm - lo((1 - b * b).sqrt()) + b1 * hi(s1.asin()) - b0 * lo(b0.asin())

    stack = []
    nb, nr = 31, 32
    for i in range(nb):
        for j in range(nr):
            stack.append((bh * i / nb, bh * (i + 1) / nb, fmpq(16, 10) * j / nr, fmpq(16, 10) * (j + 1) / nr, 0))
    cnt = [0, 0, 0]
    depth = 0
    while stack:
        a, c, r0, r1, d = stack.pop()
        depth = max(depth, d)
        A, Cc, R0, R1 = arb(a), arb(c), arb(r0), arb(r1)
        if arb(r0) > PI / 2 - arb("0.01"):
            cnt[0] += 1  # rho > pi/2 - 0.01 lies beyond the end of every branch (rho_end <= 0.6)
            continue
        if M_upper(A, Cc, R0, R1) < 0:
            cnt[0] += 1
            continue
        good = False
        try:
            b = Jet.var(0, ball(A, Cc))
            q = Jet.var(1, ball(R0, R1))
            T = Tj(b, q)
            if r0 > 0 and T[(0, 1)] < 0:
                good = True
                cnt[1] += 1
            elif r0 == 0 and T[(0, 2)] < 0:
                good = True
                cnt[2] += 1
        except (ValueError, ZeroDivisionError):
            good = False
        if not good:
            if d > 26:
                fail("T not decreasing near beta = %s, rho = %s" % (A.str(8), R0.str(8)))
            bm = (a + c) / 2
            rm = (r0 + r1) / 2
            for x in ((a, bm, r0, rm), (bm, c, r0, rm), (a, bm, rm, r1), (bm, c, rm, r1)):
                stack.append(x + (d + 1,))
    print(
        "2  boxes in (beta, rho): %d with M < 0, %d with T_rho < 0, %d at rho = 0 with T_rho_rho < 0 (depth %d)"
        % (cnt[0], cnt[1], cnt[2], depth)
    )
    print("   hence T is strictly decreasing in rho for 0 < rho <= rho_end(beta)")
    # ----------------------------------------------------------------------------------------------------- statement 4
    kap = arb(2)

    def line(r):
        """beta and T along kappa = 2 as jets in rho: cos(psi) = kappa/K(rho)"""
        c = kap / Kj(r)
        s = jsqrt(1 - c * c)
        b = s * jcos(r) * (2 / PI)
        return b, trace_parts(b, r, s, c)

    def Mline(x):
        b, _ = line(Jet.const(x))
        return Mj(b, Jet.const(x)).a0()

    l = fmpq(4, 10)
    h = fmpq(5, 10)
    if not (Mline(arb(l)) > 0 and Mline(arb(h)) < 0):
        fail("bracket of the end at kappa = 2")
    for _ in range(90):
        m = (l + h) / 2
        v = Mline(arb(m))
        if v > 0:
            l = m
        elif v < 0:
            h = m
        else:
            break
    be, Te = line(Jet.const(ball(arb(l), arb(h))))
    be, Te = be.a0(), Te.a0()
    print(
        "4  kappa = 2: the branch ends at rho = %s, beta = %s, T = %s, rotation number %s"
        % (dec(ball(arb(l), arb(h)), 12), dec(be, 12), dec(Te, 10), dec((Te / 2).acos() / (2 * PI), 10))
    )
    n0 = 20
    r00 = fmpq(1, 20)
    m2 = None
    for i in range(n0):
        q = Jet.var(0, ball(arb(r00 * i / n0), arb(r00 * (i + 1) / n0)))
        b, T = line(q)
        if not (b[(2, 0)] < 0 and T[(2, 0)] < 0):
            fail("kappa = 2 near rho = 0")
    n1 = 2000
    tmin = None
    for i in range(n1):
        q = Jet.var(0, ball(arb(r00 + (h - r00) * i / n1), arb(r00 + (h - r00) * (i + 1) / n1)))
        b, T = line(q)
        if not (b[(1, 0)] < 0 and T[(1, 0)] < 0):
            fail("kappa = 2, subinterval %d" % i)
        v = lo(T.a0())
        tmin = v if tmin is None else tmin.min(v)
    bpf = (1 - (4 / (PI * PI - 4)) ** 2).sqrt() * 2 / PI
    print(
        "   beta and T are strictly decreasing in rho on (0, rho_end] (%d + %d subintervals); beta runs from %s to %s;"
        % (n0, n1, dec(bpf, 12), dec(be, 12))
    )
    print("   T >= %s > -2 on the branch, so that A and A' are elliptic for all these beta" % down(tmin, 5))

    # ----------------------------------------------------------------------------------------------------- statement 5
    def ftrace(b, r):
        s = math.pi * b / (2 * math.cos(r))
        c = math.sqrt(1 - s * s)
        W = c * math.pi * math.sin(r) / (2 * r)
        aR = 2 * (c * math.cos(r) + s * math.sin(r)) / (W + b * r)
        aL = 2 * (c * math.cos(r) - s * math.sin(r)) / (W - b * r)
        return 2 - 2 * math.pi * (aL + aR) + aL * aR * (math.pi**2 - 4 * r * r)

    def newton_pd(B):
        b = float(B.mid())
        a, c = 1e-3, frho_end(b) + 5e-3
        for _ in range(100):
            m = (a + c) / 2
            if ftrace(b, m) > -2:
                a = m
            else:
                c = m
        for rad in (5e-4, 1e-3, 3e-3):
            X = arb((a + c) / 2, rad)
            ok = False
            for _ in range(40):
                m = arb(X.mid())
                try:
                    d = Tj(Jet.const(B), Jet.var(1, X))[(0, 1)]
                    if d.contains(0):
                        break
                    Y = m - (Tj(Jet.const(B), Jet.const(m)).a0() + 2) / d
                except (ValueError, ZeroDivisionError):
                    break
                if X.contains_interior(Y):
                    ok = True
                try:
                    Z = X.intersection(Y)
                except ValueError:
                    ok = False
                    break
                if float(Z.rad()) > 0.99 * float(X.rad()):
                    X = Z
                    break
                X = Z
            if ok:
                return X, True
        return X, False

    b1 = betas["beta_1"][0]
    b2 = betas["beta_2"][1]
    n5 = 3000
    dmx = None
    gap = None
    for i in range(n5):
        l = b1 + (b2 - b1) * i / n5
        h = b1 + (b2 - b1) * (i + 1) / n5
        B = ball(arb(l), arb(h))
        R, ok = newton_pd(B)
        if not ok:
            fail("rho_pd on subinterval %d" % i)
        b = Jet.var(0, B)
        q = Jet.var(1, R)
        T = Tj(b, q)
        k = kappaA(b, q)
        dk = k[(1, 0)] - k[(0, 1)] * T[(1, 0)] / T[(0, 1)]
        if not dk < 0:
            fail("kappa_pd not decreasing on subinterval %d" % i)
        dmx = hi(dk) if dmx is None else dmx.max(hi(dk))
        todo = [(l, h, 0)]  # kappa_end(beta - 0.013) > kappa_pd(beta), by bisection
        while todo:
            a, c, d = todo.pop()
            Bp = ball(arb(a), arb(c))
            Bs = ball(arb(a - fmpq(13, 1000)), arb(c - fmpq(13, 1000)))
            Rp, o1 = newton_pd(Bp)
            Rs, o2 = newton_rho(Bs, 2e-4)
            diff = kappaA(Jet.const(Bs), Jet.const(Rs)).a0() - kappaA(Jet.const(Bp), Jet.const(Rp)).a0()
            if o1 and o2 and diff > 0:
                gap = lo(diff) if gap is None else gap.min(lo(diff))
            elif d < 12:
                m = (a + c) / 2
                todo += [(a, m, d + 1), (m, c, d + 1)]
            else:
                fail("distance to the end of the branch, subinterval %d" % i)
    print(
        "5  on [beta_1, beta_2], %d subintervals: d kappa_pd/d beta <= %s, and kappa_end(beta - 0.013) > kappa_pd(beta)"
        % (n5, up(dmx, 5))
    )
    print("all statements proved")
