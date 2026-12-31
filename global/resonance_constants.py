"""Exact constants c_q of the resonances of type q=p/r of the reduced map (frictionless case).

The phases of the impacts of an orbit whose numbering can be shifted are phi_i = theta_i + Y(theta_i), theta_{i+1} = theta_i + alpha,
alpha = tau - pi, tau = q pi.  With w = iY, T = i tau and E = exp(i theta) all coefficients lie in Q(zeta)[T,1/T], zeta = exp(i pi/r).
The difference of the arrival and the departure speeds vanishes up to the order m-2 in 1/kappa by the choice of Y; at the order m-1 the
harmonic m cannot be removed, and its coefficient is c_q tau/2 (times i).  The program returns c_q as an exact Laurent polynomial in tau
with coefficients in Q(zeta)."""

import sys
from sympy import (
    ring,
    QQ,
    cyclotomic_poly,
    Symbol,
    Poly,
    exp,
    I,
    pi,
    N as num,
    Rational,
    cos,
    sin,
    sqrt,
    simplify,
    nsimplify,
    expand,
)


def order(p, r):
    return r if (p * r) % 2 else 2 * r


def constant(p, r):
    m = order(p, r)
    R, z = ring("z", QQ)
    x = Symbol("x")
    cyc = Poly(cyclotomic_poly(2 * r, x), x)
    cyc = R.from_dict({k: QQ(int(v)) for k, v in cyc.as_dict().items()})

    def red(a):
        return a.rem(cyc)

    def inv(a):  # inverse in Q(zeta)
        s, t, g = a.gcdex(cyc) if hasattr(a, "gcdex") else (None, None, None)
        return red(s * (1 / g.coeff(1)))

    zp = lambda k: red(z ** (k % (2 * r)))
    # exp(i alpha) = -exp(i pi p/r) = zeta^(r+p)
    ea = lambda l: zp(l * (r + p))

    # element: dict (harmonic l, power of T) -> element of Q(zeta); series in eps: list
    def add(*L):
        o = {}
        for a in L:
            for k, v in a.items():
                w = o.get(k, R(0)) + v
                if w == 0:
                    o.pop(k, None)
                else:
                    o[k] = w
        return o

    def sc(c, a):
        return {k: red(c * v) for k, v in a.items() if c != 0}

    def mul(a, b):
        o = {}
        for (l1, t1), v1 in a.items():
            for (l2, t2), v2 in b.items():
                k = (l1 + l2, t1 + t2)
                w = o.get(k, R(0)) + v1 * v2
                o[k] = w
        return {k: red(v) for k, v in o.items() if red(v) != 0}

    n = m + 1  # orders eps^0..eps^(m)

    def smul(A, B):
        o = [{} for _ in range(n)]
        for i, a in enumerate(A):
            if not a:
                continue
            for j, b in enumerate(B):
                if i + j < n and b:
                    o[i + j] = add(o[i + j], mul(a, b))
        return o

    def sadd(*L):
        return [add(*[a[i] for a in L]) for i in range(n)]

    def ssc(c, A):
        return [sc(c, a) for a in A]

    one = [{(0, 0): R(1)}] + [{} for _ in range(n - 1)]

    def shift(A, s):
        return [{k: red(v * ea(s * k[0])) for k, v in a.items()} for a in A]

    def sexp(A):  # A has no order 0
        o = list(one)
        pw = list(one)
        f = 1
        for j in range(1, n):
            pw = smul(pw, A)
            f *= j
            o = sadd(o, ssc(R(QQ(1, f)), pw))
        return o

    def recip(A):  # 1/(T + A), A of order >=1
        Tinv = [{(0, -1): R(1)}] + [{} for _ in range(n - 1)]
        q_ = ssc(R(-1), smul(Tinv, A))
        o = list(one)
        pw = list(one)
        for j in range(1, n):
            pw = smul(pw, q_)
            o = sadd(o, pw)
        return smul(Tinv, o)

    w = [{} for _ in range(n)]

    def residual(w):
        # returns eps * i (W_arr - W_dep) as a series in eps (order j here is order j-1 of the speed)
        ew = sexp(w)
        em = sexp(ssc(R(-1), w))
        ep = [{(k[0] + 1, k[1]): v for k, v in a.items()} for a in ew]
        en = [{(k[0] - 1, k[1]): v for k, v in a.items()} for a in em]
        c2 = sadd(ep, en)  # 2 cos phi
        s2 = sadd(ep, ssc(R(-1), en))  # 2 i sin phi
        dw = sadd(shift(w, 1), ssc(R(-1), w))
        rc = recip(dw)  # 1/(T+dw_i) = 1/(i tau_i)
        sumc = ssc(R(QQ(1, 2)), sadd(c2, shift(c2, 1)))  # cos phi_i + cos phi_{i+1}
        K = sadd(one, [{}] + sumc[:-1])  # 1 + eps*(...)
        fl = ssc(R(-1), smul(K, rc))  # eps*i*(kappa+cos+cos)/tau_i
        arr = shift(fl, -1)
        r_ = sadd(arr, ssc(R(-1), fl), [{}] + s2[:-1])  # + 2 i sin phi * eps
        return r_

    for j in range(1, m):
        r_ = residual(w)[j]  # order eps^j ; unknown w_j enters as  -(1/T^2)(w(+)+w(-)-2w)
        for (l, t), v in list(r_.items()):
            lam = red(ea(l) + ea(-l) - 2)
            assert lam != 0 and l != 0, (l, "obstruction before the expected order")
            w[j] = add(w[j], {(l, t + 2): red(v * inv(lam))})
    r_ = residual(w)[m]
    top = {t: v for (l, t), v in r_.items() if l == m}
    return m, top  # i(W_arr-W_dep) = sum_t top[t] T^t e^{i m theta}+..., c_q tau/2 = this at T=i tau


def value(p, r, top, dps=30):
    import mpmath as mp

    mp.mp.dps = dps
    tau = mp.pi * p / r
    T = 1j * tau
    ze = mp.expjpi(mp.mpf(1) / r)
    s = mp.mpf(0)
    for t, v in top.items():
        s += sum(mp.mpf(int(c.numerator)) / int(c.denominator) * ze ** k[0] for k, c in v.terms()) * T**t
    return 2 * s / tau


if __name__ == "__main__":
    import mpmath as mp

    for p, r in [(1, 1), (3, 1), (2, 1), (4, 1), (1, 3), (5, 3), (7, 3), (11, 3), (1, 2), (3, 2), (3, 5), (4, 3)]:
        m, top = constant(p, r)
        v = value(p, r, top)
        extra = ""
        if m == 3:
            sg = 1 if p % 6 == 1 else -1
            extra = " formula (tau/12)(2 tau-s sqrt3)^2 = %s" % mp.nstr(
                mp.pi * p / 36 * (2 * mp.pi * p / 3 - sg * mp.sqrt(3)) ** 2, 16
            )
        print(
            "q=%d/%d" % (p, r),
            "m=%d" % m,
            "c_q=",
            mp.nstr(v.real, 16),
            "imag",
            mp.nstr(v.imag, 3),
            "powers of T:",
            {t: str(c) for t, c in sorted(top.items())} if m <= 3 else sorted(top),
            extra,
        )
