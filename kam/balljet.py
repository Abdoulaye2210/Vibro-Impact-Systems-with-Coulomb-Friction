"""Truncated Taylor arithmetic in two variables over real balls (python-flint, arb) and the Birkhoff normal form of
an area-preserving map at an elliptic fixed point up to degree five.

Every operation is an extension of the exact operation on truncated Taylor series to balls.  The coefficients
computed for a composition of analytic functions therefore contain the exact Taylor coefficients at every base
point, and for every parameter value, contained in the ball input.

Contents
  Jet            truncated power series in (X, Y), total degree <= Jet.N, arb coefficients
  jsin, jcos, jsqrt, jrecip
  Dual           numbers v + d eps with eps^2 = 0 (value and derivative with respect to a parameter), real or complex
                 ball components; they can be used as coefficients of a Jet
  implicit_time  the power series of an event time, coefficient by coefficient
  birkhoff5      rotation angle and the first two Birkhoff coefficients (Appendix A, extended to degree five)

Used by cap_twist2.py, cap_three_twist.py, cap_branch.py.
"""

from flint import arb, acb, ctx, fmpq

ctx.prec = 300


def lo(x):
    """lower end point of a ball, as an exact arb"""
    return arb(x.lower())


def hi(x):
    return arb(x.upper())


def ball(a, b):
    """smallest ball containing the exact numbers a <= b"""
    return arb(a).union(arb(b))


def down(x, n):
    """decimal string with n decimals, a rigorous lower bound of the ball x (rounded towards minus infinity)"""
    return _fix(
        (
            (lo(x) * arb(10) ** n).floor().unique_fmpz()
            if (lo(x) * arb(10) ** n).floor().unique_fmpz() is not None
            else (lo(x) * arb(10) ** n - 1).floor().unique_fmpz()
        ),
        n,
    )


def up(x, n):
    """decimal string with n decimals, a rigorous upper bound of the ball x (rounded towards plus infinity)"""
    return _fix(
        (
            (hi(x) * arb(10) ** n).ceil().unique_fmpz()
            if (hi(x) * arb(10) ** n).ceil().unique_fmpz() is not None
            else (hi(x) * arb(10) ** n + 1).ceil().unique_fmpz()
        ),
        n,
    )


def _fix(z, n):
    z = int(z)
    sg = "-" if z < 0 else ""
    z = abs(z)
    if n == 0:
        return "%s%d" % (sg, z)
    return "%s%d.%0*d" % (sg, z // 10**n, n, z % 10**n)


def dec(x, n=12):
    """decimal string of a ball"""
    return x.str(n)


class Dual:
    """v + d eps, eps^2 = 0: a value and its derivative with respect to one parameter; v, d are arb or acb"""

    __slots__ = ("v", "d")

    def __init__(self, v, d=0):
        self.v = v if isinstance(v, (arb, acb)) else arb(v)
        self.d = d if isinstance(d, (arb, acb)) else arb(d)

    @staticmethod
    def of(x):
        return x if isinstance(x, Dual) else Dual(x)

    def __add__(self, o):
        o = Dual.of(o)
        return Dual(self.v + o.v, self.d + o.d)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.v, -self.d)

    def __sub__(self, o):
        o = Dual.of(o)
        return Dual(self.v - o.v, self.d - o.d)

    def __rsub__(self, o):
        o = Dual.of(o)
        return Dual(o.v - self.v, o.d - self.d)

    def __mul__(self, o):
        o = Dual.of(o)
        return Dual(self.v * o.v, self.v * o.d + self.d * o.v)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Dual.of(o)
        q = self.v / o.v
        return Dual(q, (self.d - q * o.d) / o.v)

    def __rtruediv__(self, o):
        return Dual.of(o) / self

    def __pow__(self, n):
        r = Dual(1)
        for _ in range(n):
            r = r * self
        return r

    def sin(self):
        return Dual(self.v.sin(), self.v.cos() * self.d)

    def cos(self):
        return Dual(self.v.cos(), -self.v.sin() * self.d)

    def sqrt(self):
        r = self.v.sqrt()
        return Dual(r, self.d / (2 * r))

    def asin(self):
        return Dual(self.v.asin(), self.d / (1 - self.v * self.v).sqrt())

    def acos(self):
        return Dual(self.v.acos(), -self.d / (1 - self.v * self.v).sqrt())

    def contains(self, x):
        return self.v.contains(x)

    def __gt__(self, x):
        return self.v > x

    def __lt__(self, x):
        return self.v < x

    def __abs__(self):
        return abs(self.v)

    def conjugate(self):
        return Dual(self.v.conjugate(), self.d.conjugate() if isinstance(self.d, acb) else self.d)

    @property
    def real(self):
        return Dual(self.v.real, self.d.real)

    @property
    def imag(self):
        return Dual(self.v.imag, self.d.imag)


def num(x):
    return x if isinstance(x, Dual) else arb(x)


def val(x):
    return x.v if isinstance(x, Dual) else x


def cplx(a, b):
    """a + i b for real balls or duals"""
    if isinstance(a, Dual) or isinstance(b, Dual):
        a = Dual.of(a)
        b = Dual.of(b)
        return Dual(acb(a.v, b.v), acb(a.d, b.d))
    return acb(a, b)


class Jet:
    N = 5
    __slots__ = ("c",)

    def __init__(self, c=None):
        self.c = c if c is not None else {}

    @staticmethod
    def const(a):
        return Jet({(0, 0): num(a)})

    @staticmethod
    def var(k, a=0):
        return Jet({(0, 0): num(a), ((1, 0) if k == 0 else (0, 1)): arb(1)})

    def __getitem__(self, k):
        return self.c.get(k, arb(0))

    def a0(self):
        return self.c.get((0, 0), arb(0))

    def tail(self):
        return Jet({k: v for k, v in self.c.items() if k != (0, 0)})

    def __add__(self, o):
        if not isinstance(o, Jet):
            o = Jet.const(o)
        d = dict(self.c)
        for k, v in o.c.items():
            d[k] = d[k] + v if k in d else v
        return Jet(d)

    __radd__ = __add__

    def __neg__(self):
        return Jet({k: -v for k, v in self.c.items()})

    def __sub__(self, o):
        if not isinstance(o, Jet):
            o = Jet.const(o)
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if not isinstance(o, Jet):
            o = num(o)
            return Jet({k: v * o for k, v in self.c.items()})
        N = Jet.N
        d = {}
        for (a, b), x in self.c.items():
            for (p, q), y in o.c.items():
                if a + b + p + q <= N:
                    k = (a + p, b + q)
                    d[k] = d[k] + x * y if k in d else x * y
        return Jet(d)

    __rmul__ = __mul__

    def __truediv__(self, o):
        if not isinstance(o, Jet):
            return self * (1 / num(o))
        return self * jrecip(o)

    def __rtruediv__(self, o):
        return jrecip(self) * o

    def homog(self, d):
        return Jet({k: v for k, v in self.c.items() if k[0] + k[1] == d})


def _series(t, coeffs):
    """sum_k coeffs[k] t^k for a jet t without constant term"""
    r = Jet.const(coeffs[0])
    p = Jet.const(1)
    for k in range(1, Jet.N + 1):
        p = p * t
        r = r + p * coeffs[k]
    return r


def _fact(k):
    f = 1
    for i in range(2, k + 1):
        f *= i
    return f


def _cs(t):
    n = Jet.N + 1
    C = _series(t, [arb(fmpq((-1) ** (k // 2), _fact(k))) if k % 2 == 0 else arb(0) for k in range(n)])
    S = _series(t, [arb(fmpq((-1) ** ((k - 1) // 2), _fact(k))) if k % 2 == 1 else arb(0) for k in range(n)])
    return C, S


def jsin(x):
    a = x.a0()
    C, S = _cs(x.tail())
    return C * a.sin() + S * a.cos()


def jcos(x):
    a = x.a0()
    C, S = _cs(x.tail())
    return C * a.cos() - S * a.sin()


def jrecip(x):
    a = x.a0()
    if a.contains(0):
        raise ZeroDivisionError("constant term contains zero")
    r = x.tail() * (1 / a)
    return _series(r, [arb((-1) ** k) for k in range(Jet.N + 1)]) * (1 / a)


def jsqrt(x):
    a = x.a0()
    if not a > 0:
        raise ValueError("square root of a jet whose constant term is not positive")
    co = []
    b = fmpq(1)
    for k in range(Jet.N + 1):
        co.append(arb(b))
        b = b * (fmpq(1, 2) - k) / (k + 1)
    return _series(x.tail() * (1 / a), co) * a.sqrt()


def implicit_time(Fun, dFun, t0):
    """The jet t = t0 + tau, tau(0) = 0, with Fun(t) = 0 to degree N, where the ball t0 contains the root at every
    base point.  If tau is known below degree n, the part of degree n of Fun(t0 + tau) is (known terms) +
    dFun(t0) tau_n, so that tau_n = -[Fun(t0 + tau)]_n / dFun(t0)."""
    d0 = dFun(Jet.const(t0)).a0()
    if d0.contains(0):
        raise ZeroDivisionError("velocity at the impact not bounded away from zero")
    tau = Jet()
    for n in range(1, Jet.N + 1):
        tau = tau - Fun(tau + t0).homog(n) * (1 / d0)
    return tau + t0


# ------------------------------------------------------- polynomials in (z, zbar) with complex ball coefficients
def padd(p, q):
    r = dict(p)
    for k, v in q.items():
        r[k] = r[k] + v if k in r else v
    return r


def pscale(p, s):
    return {k: v * s for k, v in p.items()}


def pmul(p, q):
    N = Jet.N
    r = {}
    for (a1, b1), x in p.items():
        for (a2, b2), y in q.items():
            if a1 + b1 + a2 + b2 <= N:
                k = (a1 + a2, b1 + b2)
                r[k] = r[k] + x * y if k in r else x * y
    return r


def pconj(p):
    """conjugate polynomial: conj(sum p_jk z^j zb^k) = sum conj(p_jk) zb^j z^k"""
    return {(k, j): v.conjugate() for (j, k), v in p.items()}


def pcompose(F, P):
    """F(z, zb) with z = P(w, wb) and zb the conjugate of P, truncated; no constant terms"""
    N = Jet.N
    Pb = pconj(P)
    one = {(0, 0): acb(1)}
    pw = [one]
    pwb = [one]
    for _ in range(N):
        pw.append(pmul(pw[-1], P))
        pwb.append(pmul(pwb[-1], Pb))
    r = {}
    for (j, k), v in F.items():
        if j + k:
            r = padd(r, pscale(pmul(pw[j], pwb[k]), v))
    return r


def pinverse(Phi):
    """inverse of the near-identity change w -> w + h(w), truncated at degree N"""
    h = {k: v for k, v in Phi.items() if k != (1, 0)}
    w = {(1, 0): acb(1)}
    for _ in range(Jet.N):
        w = padd({(1, 0): acb(1)}, pscale(pcompose(h, w), acb(-1)))
    return w


def absmax(z):
    z = val(z)
    if isinstance(z, arb):
        z = acb(z)
    return max(
        abs(float(z.real.upper())), abs(float(z.real.lower())), abs(float(z.imag.upper())), abs(float(z.imag.lower()))
    )


def birkhoff5(G):
    """G = (G1, G2): jets of degree <= 5 of a real analytic area-preserving map in canonical coordinates, centred at
    an elliptic fixed point (the constant terms are the displacement of the base point and are dropped: they
    contain zero, because the ball base point contains the fixed point).

    Linear normalization of Appendix A, complex form, then near-identity changes w -> w + h(w) that remove all
    nonresonant terms of degrees 2 to 5.  Returns a dict with the angle theta, lambda, the resonant coefficients
    c1 (of z^2 zb) and c2 (of z^3 zb^2), and
        b1 = 2 Im(conj(lambda) c1),   b2 = 4 Im(conj(lambda) c2) - (|h20|^2 - |h02|^2) b1,
    the Birkhoff coefficients in area-preserving coordinates, where the normal form is
    z -> lambda z exp(i(b1 I + b2 I^2)) + O(|z|^6), I = |z|^2/2.  The second term of b2 corrects for the changes of
    coordinates used here, which do not preserve area: with z = w + h20 w^2/2 + h11 w wb + h02 wb^2/2 + ... the area
    form is multiplied by 1 + (|h20|^2 - |h02|^2)|w|^2 + O(|w|^4), so that the disc |w| <= r has the area 2 pi I with
    I = x + (|h20|^2 - |h02|^2) x^2 + O(x^3), x = r^2/2 (Appendix F.1).  Preservation of area implies
    Re(conj(lambda) c1) = 0, Re(conj(lambda) c2) = -|c1|^2/2 and h20 + conj(h11) = 0; all three are returned as checks.
    """
    N = Jet.N
    assert N == 5
    G = [G[0].tail(), G[1].tail()]
    a, b = G[0][(1, 0)], G[0][(0, 1)]
    c, d = G[1][(1, 0)], G[1][(0, 1)]
    flipped = False
    if c < 0:
        G = [
            Jet({(i, j): v * (-1) ** j for (i, j), v in G[0].c.items()}),
            Jet({(i, j): v * (-1) ** (j + 1) for (i, j), v in G[1].c.items()}),
        ]
        a, b = G[0][(1, 0)], G[0][(0, 1)]
        c, d = G[1][(1, 0)], G[1][(0, 1)]
        flipped = True
    if not c > 0:
        raise ValueError("orientation not decided")
    det = a * d - b * c
    ct = (a + d) / 2
    if not (ct < 1 and ct > -1):
        raise ValueError("not elliptic")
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
            r = r + p1[i] * p2[j] * v
        H.append(r)
    Psi = [H[0] * Pi[0][0] + H[1] * Pi[0][1], H[1] * Pi[1][1]]
    # complex form, y1 = (z + zb)/2, y2 = (z - zb)/(2i)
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
    lam = cplx(ct, st)
    lamb = lam.conjugate()
    lincheck = max(absmax(F[(1, 0)] - lam), absmax(F.get((0, 1), acb(0))))
    F[(1, 0)] = lam
    F.pop((0, 1), None)  # the exact linear part is lambda z
    mindiv = None
    for n in range(2, N + 1):
        h = {}
        for (j, k), v in F.items():
            if j + k != n or j - k == 1:
                continue
            den = lam**j * lamb**k - lam
            m = float(abs(den).lower())
            mindiv = m if mindiv is None else min(mindiv, m)
            h[(j, k)] = v / den
        if n == 2:
            zero = F[(1, 0)] * 0
            h20 = h.get((2, 0), zero) * 2
            h11 = h.get((1, 1), zero)
            h02 = h.get((0, 2), zero) * 2
        Ph = padd({(1, 0): acb(1)}, h)
        F = pcompose(pinverse(Ph), pcompose(F, Ph))
        F[(1, 0)] = lam
        F.pop((0, 1), None)
    c1 = F.get((2, 1), acb(0))
    c2 = F.get((3, 2), acb(0))
    d1 = lamb * c1
    d2 = lamb * c2
    b1 = 2 * d1.imag
    area = (h20 * h20.conjugate()).real - (h02 * h02.conjugate()).real
    e3 = h20 + h11.conjugate()
    check3 = (e3 * e3.conjugate()).real
    nonres = {m: abs(lam**m - 1) for m in range(1, 7)}
    rest = max([absmax(v) for k, v in F.items() if k[0] - k[1] != 1] + [0.0])
    return dict(
        theta=ct.acos(),
        cos=ct,
        lam=lam,
        c1=c1,
        c2=c2,
        b1=b1,
        b2=4 * d2.imag - area * b1,
        area=area,
        check3=check3,
        check1=d1.real,
        check2=d2.real + (c1 * c1.conjugate()).real / 2,
        det=det,
        flipped=flipped,
        lincheck=lincheck,
        nonres=nonres,
        mindiv=mindiv,
        rest=rest,
    )


def report(name, r, n=14):
    print("  %s: theta in %s, cos(theta) in %s" % (name, dec(r["theta"], 16), dec(r["cos"], 14)))
    print("     b1 in %s" % dec(r["b1"], n))
    print("     b2 in %s" % dec(r["b2"], n))
    print(
        "     area preservation: det - 1 in %s, Re(lb c1) in %s, Re(lb c2) + |c1|^2/2 in %s, |h20 + conj(h11)|^2 in %s"
        % (dec(r["det"] - 1, 3), dec(r["check1"], 3), dec(r["check2"], 3), dec(r["check3"], 3))
    )
    print("     |h20|^2 - |h02|^2 in %s" % dec(r["area"], 12))
    print(
        "     |lambda^m - 1| >= %.6f for m = 1,...,6; smallest divisor used >= %.6f; nonresonant terms left <= %.1e"
        % (min(float(v.lower()) for v in r["nonres"].values()), r["mindiv"], r["rest"])
    )
