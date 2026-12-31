"""Second proof of the persistence of the locked motions up to definite losses at the walls (five parameter points).

The program shares no code with lossy.cpp and differs in two points.  The pair A(e), A'(e) is parametrized by rho = r^2, of which all
quantities are analytic functions, so that first derivatives are enough at the pitchfork rho = 0.  The traces come from the second
derivatives of the generating function h: with E = -h_1 and E' = e^2 h_2 (e = part of the speed that the walls return) a perturbation of the
phases of an orbit satisfies  e^2 (h_12 d_- + h_22 d) + h_11 d + h_12 d_+ = 0.

For each (beta, kappa) and the numbers e_l < e_p of the table the program proves
  1. e = e_p encloses the value at rho = 0; de/drho > 0 on 0 <= rho <= rho_A, where e(rho_A) = 1;
  2. F = 1 + e^4 - tr(D g_e^2) has F(0) = 0 (F is computed there), dF/drho > 0 for rho <= rho_0 and F > 0 for rho_0 <= rho <= rho_A;
     1 + e^4 + tr > 0; no velocity zero on the two flights;
  3. for e_l <= e <= e_p - 1e-9 the motion that continues S1 has |tr D g_e| < 1 + e^2 and no velocity zero.
Ball arithmetic of python-flint.                    Run: python3 loss2.py > ../../logs/loss2.log
"""

import math, time
from flint import arb, fmpq, ctx

ctx.prec = 120
PI = arb.pi()
CASES = [
    ("0.30", "2.3", "0.0241", "0.611344526"),
    ("0.40", "2.0", "0.1387", "0.631452618"),
    ("0.40", "1.9", "0.0925", "0.537471546"),
    ("0.45", "1.8", "0.2065", "0.642560404"),
    ("0.50", "1.6", "0.3080", "0.709332376"),
]


def dec(s):
    a, b = s.split(".")
    return fmpq(int(a + b), 10 ** len(b))


lo, hi = (lambda x: float(x.lower())), (lambda x: float(x.upper()))


class U:
    """value and derivative with respect to one parameter"""

    __slots__ = ("v", "d")

    def __init__(self, v, d=0):
        self.v, self.d = arb(v), arb(d)

    @staticmethod
    def of(x):
        return x if isinstance(x, U) else U(x)

    def __add__(self, o):
        o = U.of(o)
        return U(self.v + o.v, self.d + o.d)

    __radd__ = __add__

    def __neg__(self):
        return U(-self.v, -self.d)

    def __sub__(self, o):
        return self + (-U.of(o))

    def __rsub__(self, o):
        return U.of(o) - self

    def __mul__(self, o):
        o = U.of(o)
        return U(self.v * o.v, self.v * o.d + self.d * o.v)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = U.of(o)
        q = self.v / o.v
        return U(q, (self.d - q * o.d) / o.v)

    def __rtruediv__(self, o):
        return U.of(o) / self

    def sin(self):
        return U(self.v.sin(), self.v.cos() * self.d)

    def cos(self):
        return U(self.v.cos(), -self.v.sin() * self.d)


def even(rho, shift, n=22):
    """sin(r)/r (shift = 1) or cos(r) (shift = 0) as a function of rho = r^2 <= 1, with its derivative; the omitted terms are below 1e-40"""
    v, d = arb(0), arb(0)
    for j in range(n - 1, -1, -1):
        c = arb((-1) ** j) / arb.fac_ui(2 * j + shift)
        d = d * rho.v + v
        v = v * rho.v + c
    return U(v + arb(0, 1e-40), (d + arb(0, 1e-40)) * rho.d)


def second(ph, ps, tau, W, Wa, be, ka):
    """h_11, h_12, h_22 for the flight from the phase ph to the phase ps with the crossing time tau, departure speed W and arrival speed Wa"""
    K = (ka + ph.cos() + ps.cos()) / tau
    return (
        -W * ((K - ph.sin()) / tau - be / 2 - ph.cos()),
        W * ((K + ps.sin()) / tau - be / 2),
        Wa * (ps.cos() - (K + ps.sin()) / tau - be / 2),
    )


def margin(ph, W, be, a):
    """smallest speed at the phase pi - a during the flight"""
    return W - a.sin() + ph.sin() - be * (PI - a - ph)


def newton(f, X0, tries=30):
    """X0: float.  encloses the zero of f near X0, for all values of the other quantities in their balls; f(U) -> U"""
    r = 1e-13
    for _ in range(tries):
        X = arb(X0, r)
        m = f(U(arb(X0))).v
        s = f(U(X, 1)).d
        if not s.contains(0):
            N = arb(X0) - m / s
            if X.contains_interior(N):
                for _ in range(3):
                    s = f(U(N, 1)).d
                    m = f(U(arb(N.mid()))).v
                    M = arb(N.mid()) - m / s
                    N = N.intersection(M)
                return N
        r *= 4
    return None


def pair(rho, be, ka, a, guess, full=True):
    """quantities of the two-cycle for rho in a ball: e, F, G = 1 + e^4 + tr and the margins, with derivatives with respect to rho"""
    s1, c = even(U(rho, 1), 1), even(U(rho, 1), 0)
    rr = rho.sqrt() if not rho.contains(0) else arb(0).union(rho.upper().sqrt())
    P2 = PI * PI - 4 * U(rho, 1)
    q = lambda ps: 4 * (ka + 2 * ps.cos() * c) / P2 - 2 * ps.cos() * s1 - 2 * be
    inv = lambda ps: -1 - 4 * be / q(ps)
    SM = lambda ps: 2 * PI * (ka + 2 * ps.cos() * c) / P2 - 2 * ps.sin() * c + PI * be
    f = lambda ps: SM(ps) * (inv(ps) - 1) - 4 * ps.sin() * c + 2 * PI * be
    c0, s0, p0 = c, s1, P2  # in the search for psi the derivative is the one with respect to psi

    def fpsi(x):
        nonlocal c, s1, P2
        c, s1, P2 = U(c0.v), U(s0.v), U(p0.v)
        y = f(x)
        c, s1, P2 = c0, s0, p0
        return y

    ps = newton(fpsi, guess)
    if ps is None:
        return None
    dps = -f(U(ps)).d / fpsi(U(ps, 1)).d
    ps = U(ps, dps)
    ie = inv(ps)
    e = 1 / ie
    S, D = SM(ps), q(ps)

    # the phases psi +- r and the speeds S/2 +- r q/2 contain odd powers of r.  The trace is even in r: it is computed from sums and products
    # of the two sites, written as numbers x + r y with x, y functions of rho.
    class R:  # x + r y, r^2 = rho
        __slots__ = ("x", "y")

        def __init__(s_, x, y=0):
            s_.x, s_.y = U.of(x), U.of(y)

        def __add__(s_, o):
            o = o if isinstance(o, R) else R(o)
            return R(s_.x + o.x, s_.y + o.y)

        __radd__ = __add__

        def __neg__(s_):
            return R(-s_.x, -s_.y)

        def __sub__(s_, o):
            return s_ + (-(o if isinstance(o, R) else R(o)))

        def __rsub__(s_, o):
            return R(o) - s_

        def __mul__(s_, o):
            o = o if isinstance(o, R) else R(o)
            return R(s_.x * o.x + RH * s_.y * o.y, s_.x * o.y + s_.y * o.x)

        __rmul__ = __mul__

        def inv(s_):
            n = s_.x * s_.x - RH * s_.y * s_.y
            return R(s_.x / n, -s_.y / n)

        def __truediv__(s_, o):
            return s_ * (o if isinstance(o, R) else R(o)).inv()

        def conj(s_):
            return R(s_.x, -s_.y)

    RH = U(rho, 1)
    sp, cp = ps.sin(), ps.cos()
    s_, c_ = R(sp * c, cp * s1), R(cp * c, -1 * sp * s1)  # sin and cos of psi + r
    tau, W = R(PI, -2), R(S / 2, D / 2)
    Wa = W.conj() * R(ie)  # flight 0: psi + r -> psi - r, time pi - 2r, speeds W0 and W1/e
    K = (R(ka) + c_ + c_.conj()) / tau
    h11 = -W * ((K - s_) / tau - R(be / 2) - c_)
    h12 = W * ((K + s_.conj()) / tau - R(be / 2))
    h22 = Wa * (c_.conj() - (K + s_.conj()) / tau - R(be / 2))
    e2 = e * e
    A0 = (
        h11 + R(e2) * h22.conj()
    )  # site 0: departure with h, arrival of the flight 1, the image of flight 0 under r -> -r
    num, den = A0 * A0.conj() - R(e2) * (h12 * h12 + h12.conj() * h12.conj()), h12 * h12.conj()
    tr = num.x / den.x
    one = 1 + e2 * e2
    val = lambda z: (z.x.v + rr * z.y.v, z.x.v - rr * z.y.v)
    low = 9.0
    for ph, w, wa in ((ps.v + rr, val(W)[0], val(Wa)[0]), (ps.v - rr, val(W)[1], val(Wa)[1])):
        low = min(low, lo(w), lo(wa), lo(w - a.sin() + ph.sin() - be * (PI - a - ph)))
    return dict(e=e, F=one - tr, G=one + tr, speed=low, psi=float(ps.v.mid()))


def symmetric(e, be, ka, a, guess):
    """trace of D g_e at the motion that continues S1, for e in a ball, with the smallest speed"""
    f = lambda p: ((ka + 2 * p.cos()) / PI - p.sin() + PI * be / 2) * (1 / e - 1) - 2 * p.sin() + PI * be
    p = newton(f, guess)
    if p is None:
        return None
    W = (ka + 2 * p.cos()) / PI - p.sin() + PI * be / 2
    h11, h12, h22 = second(p, p, PI, W, W / e, be, ka)
    return -(h11 + e * e * h22) / h12, min(lo(W), lo(W - a.sin() + p.sin() - be * (PI - a - p))), float(p.mid())


def fl(f, x, h=1e-7):
    for _ in range(60):
        d = (f(x + h) - f(x - h)) / (2 * h)
        s = f(x) / d
        x -= max(-0.1, min(0.1, s))
        if abs(s) < 1e-14:
            break
    return x


allok = True
for bs, ks, els, eps_ in CASES:
    t0 = time.time()
    b, k = float(dec(bs)), float(dec(ks))
    be, ka = arb(dec(bs)), arb(dec(ks))
    a = be.acos()
    q = (
        lambda ps, r: 4 * (k + 2 * math.cos(ps) * math.cos(r)) / (math.pi**2 - 4 * r * r)
        - 2 * math.cos(ps) * (math.sin(r) / r if r else 1)
        - 2 * b
    )
    f = (
        lambda ps, r: (
            2 * math.pi * (k + 2 * math.cos(ps) * math.cos(r)) / (math.pi**2 - 4 * r * r)
            - 2 * math.sin(ps) * math.cos(r)
            + math.pi * b
        )
        * (-2 - 4 * b / q(ps, r))
        - 4 * math.sin(ps) * math.cos(r)
        + 2 * math.pi * b
    )
    psf = lambda r, g: fl(lambda p: f(p, r), g)
    g0 = None
    for z in range(1, 157):  # starting value of psi at r = 0: the zero with 0 < e < 1
        try:
            p = psf(0.0, z * 0.01)
        except (ZeroDivisionError, OverflowError):
            continue
        if 0 < p < 1.57 and abs(f(p, 0.0)) < 1e-9 and 0 < 1 / (-1 - 4 * b / q(p, 0.0)) < 1:
            g0 = p
            break
    x = pair(arb(0), be, ka, a, g0)
    ep = x["e"].v
    good = bool(
        ep > arb(dec(eps_)) - arb(1) / 10**9
        and ep < arb(dec(eps_)) + arb(1) / 10**9
        and x["F"].v.contains(0)
        and x["F"].v.rad() < 1e-20
    )
    print(
        "beta = %s, kappa = %s: e_p = %s, F(0) = %s, de/drho = %s, dF/drho = %s"
        % (bs, ks, ep.str(16), x["F"].v.str(3), x["e"].d.str(8), x["F"].d.str(8))
    )
    rho, h, g, n, low, first = arb(0), 1e-4, g0, 0, 9.0, True
    top = 0.0
    R0 = None
    while good:  # intervals of rho from 0 until e > 1
        X = arb(rho.mid() + h / 2, h / 2)
        r = math.sqrt(float(X.mid()))
        g1 = psf(r, g)
        x = pair(X, be, ka, a, g1)
        n += 1
        ok = x is not None and x["e"].d > 0 and x["G"].v > 0 and (x["F"].d > 0 if first else x["F"].v > 0)
        if ok and not x["speed"] > 0:
            ok = False
        if not ok:
            if first and float(rho.mid()) > 0:
                first = False
                R0 = float(rho.mid())
                continue
            h /= 2
            if h < 1e-9:
                print("   not decided near rho = %g" % float(rho.mid()))
                good = False
            continue
        low = min(low, x["speed"])
        g = g1
        rho = arb(rho.mid() + h)
        h = min(1.5 * h, 0.01)
        if x["e"].v > 1:
            break
        y = pair(arb(rho.mid()), be, ka, a, psf(math.sqrt(float(rho.mid())), g))
        if y is not None and y["e"].v > 1:
            break
    print(
        "   pair: %s (%d intervals, dF/drho > 0 for rho <= %s, F > 0 up to rho = %.6f where e > 1, smallest speed >= %.4f)"
        % (good, n, "%.4f" % R0 if R0 else "the end", float(rho.mid()), low)
    )
    allok &= good
    # the motion that continues S1, from e_p - 1e-9 downward
    pf = lambda e, g: fl(
        lambda p: ((k + 2 * math.cos(p)) / math.pi - math.sin(p) + math.pi * b / 2) * (1 / e - 1)
        - 2 * math.sin(p)
        + math.pi * b,
        g,
    )
    E, el, h, g, n, low, good = arb(dec(eps_)) - arb(1) / 10**9, arb(dec(els)), 1e-10, g0, 0, 9.0, True
    E = arb(E.upper()) if False else E
    top = E
    while good and top > el:
        bot = top - h
        bot = bot if bot > el else el
        X = bot.union(top)
        em = float(X.mid())
        g1 = pf(em, g)
        y = symmetric(X, be, ka, a, g1)
        n += 1
        ok = False
        if y is not None:
            t, sp, _ = y
            ok = bool(abs(t) < 1 + X * X) and sp > 0
        if ok:
            low = min(low, sp)
            top = bot
            h *= 1.6
            g = g1
        else:
            h /= 2
            if h < 1e-13:
                print("   not decided near e = %.12f" % em, y)
                good = False
    print(
        "   motion that continues S1 attracting and free of velocity zeros for %s <= e <= e_p - 1e-9: %s (%d intervals, smallest speed >= %.5f), %.1f s"
        % (els, good, n, low, time.time() - t0)
    )
    allok &= good
print("all five parameter points:", allok)
