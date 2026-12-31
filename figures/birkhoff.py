"""First Birkhoff coefficient of the reduced map g at S1 and of the return map G at A, from formula (8.3), (8.4) of the paper.
The third-order Taylor coefficients are computed with truncated power series in two variables in 40-digit arithmetic (mpmath).
"""

import mpmath as mp

mp.mp.dps = 40
N = 3


class S2(dict):
    """truncated series in (u, v), degree at most 3: {(i, j): coefficient}"""

    def __add__(a, b):
        r = S2(a)
        if not isinstance(b, S2):
            b = S2({(0, 0): mp.mpf(b)})
        for k_, c in b.items():
            r[k_] = r.get(k_, 0) + c
        return r

    __radd__ = __add__

    def __neg__(a):
        return S2({k_: -c for k_, c in a.items()})

    def __sub__(a, b):
        return a + (-b if isinstance(b, S2) else -mp.mpf(b))

    def __rsub__(a, b):
        return (-a) + b

    def __mul__(a, b):
        if not isinstance(b, S2):
            return S2({k_: c * b for k_, c in a.items()})
        r = S2()
        for (i, j), c in a.items():
            for (k_, l), d in b.items():
                if i + j + k_ + l <= N:
                    r[(i + k_, j + l)] = r.get((i + k_, j + l), 0) + c * d
        return r

    __rmul__ = __mul__

    def c0(a):
        return a.get((0, 0), mp.mpf(0))

    def fun(a, der):
        """f(a) for a function with the derivatives der[0..3] at the constant term"""
        d = S2(a)
        d[(0, 0)] = mp.mpf(0)
        r = S2({(0, 0): der[0]})
        p = S2({(0, 0): mp.mpf(1)})
        f = mp.mpf(1)
        for n in range(1, N + 1):
            p = p * d
            f *= n
            r = r + p * (der[n] / f)
        return r


def ssin(a):
    x = a.c0()
    return a.fun([mp.sin(x), mp.cos(x), -mp.sin(x), -mp.cos(x)])


def scos(a):
    x = a.c0()
    return a.fun([mp.cos(x), -mp.sin(x), -mp.cos(x), mp.sin(x)])


def ssqrt(a):
    x = a.c0()
    r = mp.sqrt(x)
    return a.fun([r, 1 / (2 * r), -1 / (4 * r**3), 3 / (8 * r**5)])


def sinv(a):
    x = a.c0()
    return a.fun([1 / x, -1 / x**2, 2 / x**3, -6 / x**4])


def gser(ph, E, b, k, th0):
    """one step of the reduced map on series (phase, energy W^2/2); th0: flight time at the base point"""
    W = ssqrt(2 * E)
    th = S2({(0, 0): mp.mpf(th0)})
    for _ in range(8):
        s = ph + th
        F = W * th + scos(s) - scos(ph) + th * ssin(ph) - (b / 2) * (th * th) - k
        dF = W - ssin(s) + ssin(ph) - b * th
        th = th - F * sinv(dF)
    s = ph + th
    W2 = W - ssin(s) + ssin(ph) - b * th
    return s - mp.pi, (W2 * W2) * mp.mpf("0.5")


def coefficient(steps, ph0, W0, b, k):
    """steps: flight times of the consecutive applications of g; returns theta, b1"""
    E0 = W0**2 / 2
    p, E = S2({(0, 0): ph0, (1, 0): mp.mpf(1)}), S2({(0, 0): E0, (0, 1): mp.mpf(1)})
    for t in steps:
        p, E = gser(p, E, b, k, t)
    a11, a12, a21, a22 = p[(1, 0)], p[(0, 1)], E[(1, 0)], E[(0, 1)]
    c = (a11 + a22) / 2
    th = mp.acos(c)
    res = abs(p.c0() - ph0) + abs(E.c0() - E0)
    # complex coordinate: eigenvector of J for exp(i theta); z = (y1 + i y2) with (u,v) = 2 Re(z qbar...) ; orientation such that the linear part is z -> exp(i theta) z
    lam = mp.mpc(c, mp.sin(th))
    q = (mp.mpc(a12), lam - a11)  # J q = lam q
    # real point X = z q + conj(z q) with z = y1 + i y2; the factor of q makes the map (y1, y2) -> (u, v) area preserving, so I = |z|^2/2
    s = mp.sqrt(1 / abs(4 * (q[0].real * q[1].imag - q[0].imag * q[1].real)))  # now du dv = dy1 dy2
    q = (q[0] * s, q[1] * s)
    D = q[0] * mp.conj(q[1]) - q[1] * mp.conj(q[0])

    # u = z q0 + zb conj q0, v = z q1 + zb conj q1  as series in (z, zb)
    def comp(P):
        r = {}
        U = {(1, 0): q[0], (0, 1): mp.conj(q[0])}
        V = {(1, 0): q[1], (0, 1): mp.conj(q[1])}

        def mul(A, B_):
            o = {}
            for (i, j), x in A.items():
                for (k_, l), y in B_.items():
                    if i + j + k_ + l <= 3:
                        o[(i + k_, j + l)] = o.get((i + k_, j + l), 0) + x * y
            return o

        pw = {0: {(0, 0): mp.mpc(1)}}
        for (i, j), cf in P.items():
            if i + j == 0:
                continue
            t = {(0, 0): mp.mpc(1)}
            for _ in range(i):
                t = mul(t, U)
            for _ in range(j):
                t = mul(t, V)
            for kk, x in t.items():
                r[kk] = r.get(kk, 0) + cf * x
        return r

    PU, PV = comp(p), comp(E)
    z = {
        kk: (PU.get(kk, 0) * mp.conj(q[1]) - PV.get(kk, 0) * mp.conj(q[0])) / D for kk in set(PU) | set(PV)
    }  # image in the coordinate z
    g20, g11, g02, g21 = 2 * z[(2, 0)], z[(1, 1)], 2 * z[(0, 2)], 2 * z[(2, 1)]
    lb = mp.conj(lam)
    c1 = (
        g20 * g11 * (lb - 3 + 2 * lam) / (2 * (lam**2 - lam) * (lb - 1))
        + abs(g11) ** 2 / (1 - lb)
        + abs(g02) ** 2 / (2 * (lam**2 - lb))
        + g21 / 2
    )
    return th, 2 * (lb * c1).imag, (lb * c1).real, res, abs(g02)


def S1(b, k):
    b, k = mp.mpf(b), mp.mpf(k)
    C = mp.sqrt(1 - mp.pi**2 * b**2 / 4)
    return coefficient([mp.pi], mp.asin(mp.pi * b / 2), (k + 2 * C) / mp.pi, b, k)


def A(b, k):
    b, k = mp.mpf(b), mp.mpf(k)
    K = lambda r: mp.pi**2 * mp.sin(r) / (2 * r) - 2 * mp.cos(r) - 2 * r * mp.sin(r)
    kA = lambda r: mp.sqrt(1 - (mp.pi * b / (2 * mp.cos(r))) ** 2) * K(r)
    lo, hi = mp.mpf("1e-30"), mp.acos(mp.pi * b / 2) - mp.mpf("1e-35")
    for _ in range(140):
        m = (lo + hi) / 2
        if kA(m) > k:
            lo = m
        else:
            hi = m
    r = -(lo + hi) / 2
    psi = mp.asin(mp.pi * b / (2 * mp.cos(r)))
    Wh = mp.pi * mp.cos(psi) * mp.sin(r) / (2 * r)
    d = mp.pi + 2 * r
    return coefficient([d, 2 * mp.pi - d], psi - r, Wh + b * r, b, k)
