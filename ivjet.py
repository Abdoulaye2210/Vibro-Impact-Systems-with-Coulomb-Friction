"""Interval tools for validated_twist.py, on top of the interval context of mpmath (45 decimal digits).

1. Jet: truncated Taylor series in two variables, total degree at most 3, with interval coefficients.
2. root: the interval Newton test for a function of one variable (Lemma N.1(a)).
3. arcsin, arccos: enclosures by that test, since the library has no interval inverse sine.
4. Cx: complex numbers as pairs of intervals.
5. both_ends: a decimal number to which both end points of an interval round.
"""

from decimal import ROUND_HALF_EVEN, Decimal, getcontext

import mpmath as mp
from mpmath import iv

iv.dps = 45
mp.mp.dps = 45
getcontext().prec = 60

DEG = 3
IDX = [(i, n - i) for n in range(DEG + 1) for i in range(n, -1, -1)]
POS = {ij: k for k, ij in enumerate(IDX)}
FACT = (1, 1, 2, 6)
ZERO = iv.mpf(0)


def lo(x):
    return mp.mpf(x.a)


def hi(x):
    return mp.mpf(x.b)


def mid(x):
    return (lo(x) + hi(x)) / 2


def rad(x):
    return (hi(x) - lo(x)) / 2


def hull(a, b):
    return iv.mpf([min(a, b), max(a, b)])


def inside(x, y):
    """x lies in the interior of y"""
    return lo(y) < lo(x) and hi(x) < hi(y)


class Jet:
    """sum of c[k] X1^i X2^j over IDX"""

    __slots__ = ("c",)

    def __init__(self, c):
        self.c = c

    @staticmethod
    def const(x):
        return Jet([iv.mpf(x)] + [ZERO] * (len(IDX) - 1))

    @staticmethod
    def var(x, k):
        j = Jet.const(x)
        j.c[POS[(1, 0) if k == 1 else (0, 1)]] = iv.mpf(1)
        return j

    def __add__(self, o):
        o = o if isinstance(o, Jet) else Jet.const(o)
        return Jet([a + b for a, b in zip(self.c, o.c)])

    __radd__ = __add__

    def __neg__(self):
        return Jet([-a for a in self.c])

    def __sub__(self, o):
        return self + (-o if isinstance(o, Jet) else -iv.mpf(o))

    def __rsub__(self, o):
        return -self + o

    def __mul__(self, o):
        if not isinstance(o, Jet):
            return Jet([a * o for a in self.c])
        r = [ZERO] * len(IDX)
        for a, (i, j) in zip(self.c, IDX):
            for b, (k, m) in zip(o.c, IDX):
                if i + j + k + m <= DEG:
                    p = POS[(i + k, j + m)]
                    r[p] = r[p] + a * b
        return Jet(r)

    __rmul__ = __mul__

    def small(self):
        """the series without its constant term"""
        return Jet([ZERO] + self.c[1:])

    def compose(self, d):
        """f(self), where d holds f, f', f'', f''' at the constant term"""
        h = self.small()
        r, p = Jet.const(d[0]), Jet.const(1)
        for k in range(1, DEG + 1):
            p = p * h
            r = r + p * (d[k] / FACT[k])
        return r

    def sin(self):
        s, c = iv.sin(self.c[0]), iv.cos(self.c[0])
        return self.compose((s, c, -s, -c))

    def cos(self):
        s, c = iv.sin(self.c[0]), iv.cos(self.c[0])
        return self.compose((c, -s, -c, s))

    def inv(self):
        a = self.c[0]
        return self.compose((1 / a, -1 / a**2, 2 / a**3, -6 / a**4))

    def sqrt(self):
        a = self.c[0]
        r = iv.sqrt(a)
        return self.compose((r, 1 / (2 * r), -1 / (4 * r * a), 3 / (8 * r * a * a)))

    def with_const(self, x):
        return Jet([iv.mpf(x)] + self.c[1:])


def implicit(value, slope, start, order_steps=2):
    """series theta with value(theta) = 0; start encloses its exact constant term, where value vanishes exactly

    One Newton step doubles the number of correct orders, 1 -> 2 -> 4, so that two steps give the terms up to degree three.
    """
    th = Jet.const(start)
    for _ in range(order_steps):
        r = value(th).with_const(0)
        th = (th - r * slope(th).inv()).with_const(start)
    return th


def root(f, df, U, steps=8):
    """the unique zero of f in the interval U; the inclusion N(U) in the interior of U proves existence and uniqueness"""
    proved = False
    for _ in range(steps):
        m = iv.mpf(mid(U))
        N = m - f(m) / df(U)
        if not proved:
            if not inside(N, U):
                raise ArithmeticError("the interval Newton test failed")
            proved = True
        a, b = max(lo(N), lo(U)), min(hi(N), hi(U))
        U = iv.mpf([a, b])
    return U


def arcsin(y, eps="1e-6"):
    """enclosure of arcsin y for an interval y inside (-1, 1)"""
    a, b = mp.asin(lo(y)), mp.asin(hi(y))
    e = mp.mpf(eps)
    return root(lambda t: iv.sin(t) - y, lambda t: iv.cos(t), iv.mpf([a - e, b + e]))


def arccos(y):
    return iv.pi / 2 - arcsin(y)


class Cx:
    """complex number re + i im with interval parts"""

    __slots__ = ("re", "im")

    def __init__(self, re, im=0):
        self.re, self.im = iv.mpf(re), iv.mpf(im)

    def __add__(self, o):
        o = o if isinstance(o, Cx) else Cx(o)
        return Cx(self.re + o.re, self.im + o.im)

    __radd__ = __add__

    def __neg__(self):
        return Cx(-self.re, -self.im)

    def __sub__(self, o):
        o = o if isinstance(o, Cx) else Cx(o)
        return Cx(self.re - o.re, self.im - o.im)

    def __rsub__(self, o):
        return Cx(o) - self

    def __mul__(self, o):
        o = o if isinstance(o, Cx) else Cx(o)
        return Cx(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    __rmul__ = __mul__

    def bar(self):
        return Cx(self.re, -self.im)

    def abs2(self):
        return self.re**2 + self.im**2

    def __truediv__(self, o):
        o = o if isinstance(o, Cx) else Cx(o)
        d = o.abs2()
        return Cx((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)


def both_ends(x, digits):
    """the number with so many decimals to which both end points of x round, or None"""
    q = Decimal(1).scaleb(-digits)
    a, b = (Decimal(mp.nstr(v, 50)).quantize(q, ROUND_HALF_EVEN) for v in (lo(x), hi(x)))
    return a if a == b else None
