"""First Birkhoff coefficient of a fixed point, from Taylor coefficients of the return map in canonical variables (phase, energy E = W^2/2).
Written for the audit: the third-order jet of each flight is computed with truncated power series in mpmath, no formula of the paper is used.
"""

import mpmath as mp

ORD = 3


class J2:
    """polynomials in two variables up to order 3"""

    __slots__ = ("c",)

    def __init__(s, c=None):
        s.c = c or {}

    @staticmethod
    def const(a):
        return J2({(0, 0): mp.mpf(a)})

    def __add__(s, o):
        if not isinstance(o, J2):
            o = J2.const(o)
        r = dict(s.c)
        for k, v in o.c.items():
            r[k] = r.get(k, 0) + v
        return J2(r)

    __radd__ = __add__

    def __neg__(s):
        return J2({k: -v for k, v in s.c.items()})

    def __sub__(s, o):
        return s + (-o if isinstance(o, J2) else -mp.mpf(o))

    def __rsub__(s, o):
        return (-s) + o

    def __mul__(s, o):
        if not isinstance(o, J2):
            return J2({k: v * o for k, v in s.c.items()})
        r = {}
        for (a, b), v in s.c.items():
            for (c, d), w in o.c.items():
                if a + b + c + d <= ORD:
                    r[(a + c, b + d)] = r.get((a + c, b + d), 0) + v * w
        return J2(r)

    __rmul__ = __mul__

    def z(s):
        return s.c.get((0, 0), mp.mpf(0))

    def fn(s, d):
        """composition with a function whose derivatives at the constant term are d[0..3]"""
        h = s - s.z()
        h2 = h * h
        return h * d[1] + h2 * (d[2] / 2) + h2 * h * (d[3] / 6) + d[0]

    def sin(s):
        a = s.z()
        return s.fn([mp.sin(a), mp.cos(a), -mp.sin(a), -mp.cos(a)])

    def cos(s):
        a = s.z()
        return s.fn([mp.cos(a), -mp.sin(a), -mp.cos(a), mp.sin(a)])

    def sqrt(s):
        a = s.z()
        r = mp.sqrt(a)
        return s.fn([r, 1 / (2 * r), -1 / (4 * a * r), mp.mpf(3) / (8 * a * a * r)])

    def inv(s):
        a = s.z()
        return s.fn([1 / a, -1 / a**2, 2 / a**3, -6 / a**4])


def flight(sg, b, k, t0, E0, t1num):
    """(phase, energy) at a wall -> (phase, energy) at the other wall; sg = +1 to the right; t1num: arrival phase at the base point"""
    w0 = (E0 * 2).sqrt()
    t1 = J2.const(t1num)
    s0 = t0.sin()
    c0 = t0.cos()
    for _ in range(ORD + 2):  # Newton's method on power series for the arrival
        d = t1 - t0
        g = w0 * d + (-t1.cos() + c0 - d * s0) * sg - d * d * (b / 2) - k
        v = w0 + (t1.sin() - s0) * sg - d * b
        t1 = t1 - g * v.inv()
    d = t1 - t0
    v = w0 + (t1.sin() - s0) * sg - d * b
    return t1, v * v * mp.mpf(".5")


def closed_A(b, k, y0=None):
    """A in high precision by Newton's method on the four flight equations, from a floating-point start"""
    import orb as O

    y = [mp.mpf(float(v)) for v in y0]
    for _ in range(12):
        a, wa, c, wc = y
        F = []

        def fl(s, t0, w0, t1):
            d = t1 - t0
            return (
                w0 * d + s * (-mp.cos(t1) + mp.cos(t0) - d * mp.sin(t0)) - b * d * d / 2 - k,
                w0 + s * (mp.sin(t1) - mp.sin(t0)) - b * d,
                (-w0 - s * d * mp.cos(t0) + b * d, d, w0 + s * (mp.sin(t1) - mp.sin(t0)) - b * d),
                (-s * mp.cos(t0) + b, mp.mpf(1), s * mp.cos(t1) - b),
            )

        g1, w1, (x1, x2, x3), (p1, p2, p3) = fl(-1, a, wa, c)
        g2, w2, (z1, z2, z3), (q1, q2, q3) = fl(1, c, wc, a + 2 * mp.pi)
        M = mp.matrix([[x1, x2, x3, 0], [p1, p2, p3, -1], [z3, 0, z1, z2], [q3, -1, q1, q2]])
        d = mp.lu_solve(M, mp.matrix([g1, w1 - wc, g2, w2 - wa]))
        y = [y[i] - d[i] for i in range(4)]
        if max(abs(v) for v in d) < mp.mpf(10) ** (-mp.mp.dps + 8):
            break
    return y


def b1(b, k, y, half=False):
    """rotation number and first Birkhoff coefficient d(theta)/dI of the return map at the motion y"""
    a, wa, c, wc = y
    X = J2({(0, 0): a, (1, 0): mp.mpf(1)})
    E = J2({(0, 0): wa * wa / 2, (0, 1): mp.mpf(1)})
    t, e = flight(-1, b, k, X, E, c)
    if not half:
        t, e = flight(1, b, k, t, e, a + 2 * mp.pi)
        t = t - 2 * mp.pi
    else:
        t = t - mp.pi
    f, g = (t - a).c, (e - wa * wa / 2).c
    get = lambda h, i, j: h.get((i, j), mp.mpf(0))
    A = mp.matrix([[get(f, 1, 0), get(f, 0, 1)], [get(g, 1, 0), get(g, 0, 1)]])
    tr = A[0, 0] + A[1, 1]
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    if abs(tr) >= 2:
        return None
    # complex eigenvector q of A (A q = lam q), scaled so that z = x-coordinate along q with the form dphi ^ dE = 2 i dz ^ dzbar up to sign
    lam = mp.mpc(tr / 2, mp.sqrt(1 - tr * tr / 4))
    q = [A[0, 1], lam - A[0, 0]]
    om = q[0] * mp.conj(q[1]) - q[1] * mp.conj(q[0])  # = -2 i Im(conj(q0) q1)
    sgn = 1 if (om / mp.mpc(0, 1)).real > 0 else -1
    if sgn < 0:
        lam = mp.conj(lam)
        q = [mp.conj(v) for v in q]
        om = -om
    s = mp.sqrt(abs(om))
    q = [v / s for v in q]  # now q0 conj(q1) - q1 conj(q0) = i
    # (dphi,dE) = z q + zbar qbar ; dphi^dE = i dz^dzbar... action I = |z|^2 up to the factor from the area
    # power series of z -> z' : z' = <p, F(z q + zbar qbar)> with p dual to q
    Q = [[q[0], mp.conj(q[0])], [q[1], mp.conj(q[1])]]
    D = Q[0][0] * Q[1][1] - Q[0][1] * Q[1][0]
    p = [Q[1][1] / D, -Q[0][1] / D]
    co = {}
    for i, j in [(i, j) for i in range(4) for j in range(4) if 1 <= i + j <= 3]:
        v = p[0] * get(f, i, j) + p[1] * get(g, i, j)
        if v == 0:
            continue
        # (z q0 + zb q0b)^i (z q1 + zb q1b)^j
        poly = {(0, 0): mp.mpc(1)}
        for u, w in [(Q[0][0], Q[0][1])] * i + [(Q[1][0], Q[1][1])] * j:
            r = {}
            for (m, n), x in poly.items():
                r[(m + 1, n)] = r.get((m + 1, n), 0) + x * u
                r[(m, n + 1)] = r.get((m, n + 1), 0) + x * w
            poly = r
        for m, x in poly.items():
            co[m] = co.get(m, 0) + v * x
    c = lambda m, n: co.get((m, n), mp.mpc(0))
    # normal form up to order 3: z' = lam z (1 + i b |z|^2); coefficient of z^2 zbar after removing the quadratic terms
    h20, h11, h02 = c(2, 0), c(1, 1), c(0, 2)
    lb = mp.conj(lam)
    # change w = z + a20 z^2 + a11 z zb + a02 zb^2 with  a_mn (lam^m lb^n - lam) = - h_mn  -> w' = lam w + third order
    a20 = -h20 / (lam**2 - lam)
    a11 = -h11 / (lam * lb - lam)
    a02 = -h02 / (lb**2 - lam)

    # third-order coefficient of z^2 zb in w' - lam w expressed in z, then z = w - ...
    def mul(P, Q_):
        r = {}
        for (m, n), x in P.items():
            for (u, v), y_ in Q_.items():
                if m + n + u + v <= 3:
                    r[(m + u, n + v)] = r.get((m + u, n + v), 0) + x * y_
        return r

    Z = {k_: v for k_, v in co.items()}
    Zb = {(n, m): mp.conj(v) for (m, n), v in co.items()}
    W = dict(Z)
    for cf, P in ((a20, mul(Z, Z)), (a11, mul(Z, Zb)), (a02, mul(Zb, Zb))):
        for k_, v in P.items():
            W[k_] = W.get(k_, 0) + cf * v
    # z in terms of w up to third order
    inv = {(1, 0): mp.mpc(1), (2, 0): -a20, (1, 1): -a11, (0, 2): -a02}
    invb = {(n, m): mp.conj(v) for (m, n), v in inv.items()}
    # third-order part of the inverse
    comp = dict(inv)
    for cf, P in ((a20, mul(inv, inv)), (a11, mul(inv, invb)), (a02, mul(invb, invb))):
        for k_, v in P.items():
            comp[k_] = comp.get(k_, 0) + cf * v
    z3 = {k_: -v for k_, v in comp.items() if sum(k_) == 3}
    inv3 = {**inv, **{k_: z3.get(k_, 0) for k_ in z3}}
    invb3 = {(n, m): mp.conj(v) for (m, n), v in inv3.items()}
    out = {}
    for (m, n), v in W.items():
        P = {(0, 0): mp.mpc(1)}
        for _ in range(m):
            P = mul(P, inv3)
        for _ in range(n):
            P = mul(P, invb3)
        for k_, x in P.items():
            out[k_] = out.get(k_, 0) + v * x
    c21 = out.get((2, 1), 0)
    quad = max(abs(out.get(k_, 0)) for k_ in ((2, 0), (1, 1), (0, 2)))
    r = c21 / lam
    th = mp.arg(lam)
    return th / (2 * mp.pi), r.imag, abs(r.real), quad, det
