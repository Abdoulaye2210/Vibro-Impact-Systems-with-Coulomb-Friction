"""Validated evaluation of the stroboscopic map on zero-free states (Appendix N).

Ball arithmetic with 200 bits (Arb, through python-flint).  Units F = omega = 1, friction beta, walls at -kappa/2 and kappa/2.

For a box X of initial states at the time 0 the function evaluate certifies that every solution that starts in X has impacts with
nonzero speed only, always the same sequence of walls, no velocity zero and no event at the final time.  It returns the value of the
map and of its derivative at the center of X, enclosures of the derivative on X, and enclosures of the second derivatives.

A quantity y that depends on the initial state is carried as a triple: a ball with its value at the center, a ball with its values on X
and two balls with its partial derivatives on X (class Q)."""

import math

from flint import arb, ctx

ctx.prec = 200
TINY = arb(2) ** -185
ZERO, ONE = arb(0), arb(1)


class Failure(ArithmeticError):
    """an inequality could not be certified"""


def ball(m, r):
    return arb(m.mid(), r.abs_upper()) if isinstance(m, arb) else arb(m, r.abs_upper())


def sym(r):
    """the ball [-r, r]"""
    return arb(0, r.abs_upper())


def cut(a, b):
    """intersection of two balls that contain the same number"""
    try:
        return a.intersection(b)
    except ValueError as e:
        raise Failure("empty intersection") from e


class System:
    def __init__(self, beta, kappa, half=False):
        self.f, self.R = arb(str(beta)), arb(str(kappa))
        self.r = self.R / 2
        self.l = -self.r
        self.T = arb.pi() if half else 2 * arb.pi()
        self.ff, self.fr, self.fT = float(self.f.mid()), float(self.r.mid()), float(self.T.mid())

    def wall(self, s):
        return self.r if s > 0 else self.l

    # Lemma 3.2: the flight with the sign s and the state (x0, v0) at the time t0
    def v(self, s, t0, v0, t):
        return v0 + (t.sin() - t0.sin()) - (t - t0) * self.f * s

    def x(self, s, t0, x0, v0, t):
        d = t - t0
        return x0 + v0 * d - (t.cos() - t0.cos()) - t0.sin() * d - d * d * self.f * s / 2

    def acc(self, s, t):
        return t.cos() - self.f * s


class Q:
    """triple (value at the center, values on X, partial derivatives on X)"""

    __slots__ = ("c", "b", "g")

    def __init__(self, c, b, g):
        self.c, self.b, self.g = c, b, g

    def narrow(self, w):
        """intersection of the values with the mean value form"""
        self.b = cut(self.b, self.c + self.g[0] * w[0] + self.g[1] * w[1])
        return self


def newton(ell, slope, m):
    """interval Newton test (Lemma N.1(a)) for all data at once, near the point m: enclosure N of the zero"""
    e = ell(m)
    w = (e / slope(m)).abs_upper() * arb(1.0625) + TINY
    for _ in range(80):
        K = arb(m.mid(), w)
        d = slope(K)
        if not (d > 0 or d < 0):
            break
        N = m - e / d
        if K.contains(N):
            return N
        w = (N - m).abs_upper() * arb(1.0625) + TINY
    raise Failure("the interval Newton test failed")


def positive(fun, a, b, pieces=24, depth=14):
    """certifies fun > 0 on [a, b]"""
    h = (b - a) / pieces
    stack = [((a + h * k).mid(), (a + h * (k + 1)).mid(), 0) for k in range(pieces)]
    # the inner end points are binary numbers, the outer ones are the end points of [a, b]
    stack[0] = (a.lower(), stack[0][1], 0)
    stack[-1] = (stack[-1][0], b.upper(), 0)
    for k in range(1, pieces):
        stack[k] = (stack[k - 1][1], stack[k][1], 0)
    while stack:
        p, q, n = stack.pop()
        if fun(p.union(q)) > 0:
            continue
        if n == depth:
            raise Failure("the sign of the velocity could not be certified")
        m = ((p + q) / 2).mid()
        stack += [(p, m, n + 1), (m, q, n + 1)]


def guess_wall(S, s, t0, x0, v0):
    """floating-point time of the first impact after t0, or None if there is none before the final time"""
    f, xw = S.ff, s * S.fr
    X = (
        lambda t: x0
        + v0 * (t - t0)
        - (math.cos(t) - math.cos(t0))
        - math.sin(t0) * (t - t0)
        - 0.5 * s * f * (t - t0) ** 2
    )
    t, h = t0, 0.02
    while t < S.fT:
        q = min(t + h, S.fT)
        if s * (X(q) - xw) >= 0:
            a, b = t, q
            for _ in range(60):
                m = 0.5 * (a + b)
                if s * (X(m) - xw) >= 0:
                    b = m
                else:
                    a = m
            return 0.5 * (a + b)
        t = q
    return None


def improve(ell, slope, m, steps=4):
    """Newton steps with the midpoints, to have a good point for the interval Newton test"""
    for _ in range(steps):
        m = (m - ell(m).mid() / slope(m).mid()).mid()
    return m


class Result:
    pass


def evaluate(S, xc, vc, dx, dv):
    """the map on the box |x - xc| <= dx, |v - vc| <= dv (balls of radius zero for xc, vc)"""
    w = (sym(dx), sym(dv))
    x = Q(xc, xc + w[0], (ONE, ZERO))
    v = Q(vc, vc + w[1], (ZERO, ONE))
    t = Q(ZERO, ZERO, (ZERO, ZERO))
    if not (x.b > S.l and x.b < S.r):
        raise Failure("the box meets a wall")
    if not (v.b > 0 or v.b < 0):
        raise Failure("the velocity vanishes on the box")
    s = 1 if v.b > 0 else -1
    times, speeds, walls, at_wall = [], [], [], False
    while True:
        g = guess_wall(S, s, float(t.c.mid()), float(x.c.mid()), float(v.c.mid()))
        xw = S.wall(s)
        if not at_wall and not (s * (xw - x.b) > 0):
            raise Failure("a flight does not start inside the gap")
        if g is None:
            break
        # (a) the flight ends with an impact: time at the center and on X, then four rounds with the mean value form
        lc, dc = lambda q: S.x(s, t.c, x.c, v.c, q) - xw, lambda q: S.v(s, t.c, v.c, q)
        m = improve(lc, dc, arb(g))
        tc = newton(lc, dc, m)
        tb = newton(lambda q: S.x(s, t.b, x.b, v.b, q) - xw, lambda q: S.v(s, t.b, v.b, q), tc.mid())
        if not (tb < S.T and tb > t.b):
            raise Failure("an impact close to the final time")
        positive(lambda q: S.v(s, t.b, v.b, q) * s, t.b, tb)
        t1 = Q(tc, tb, None)
        a0 = S.acc(s, t.b)
        for _ in range(4):
            v1 = S.v(s, t.b, v.b, t1.b)
            tau = t1.b - t.b
            k = v.b + a0 * tau
            t1.g = tuple(-(x.g[i] + tau * v.g[i] - k * t.g[i]) / v1 for i in (0, 1))
            t1.narrow(w)
        v1 = Q(S.v(s, t.c, v.c, tc), S.v(s, t.b, v.b, t1.b), None)
        a1 = S.acc(s, t1.b)
        v1.g = tuple(v.g[i] - a0 * t.g[i] + a1 * t1.g[i] for i in (0, 1))
        v1.narrow(w)
        if not v1.b * s > 0:
            raise Failure("an impact with speed zero")
        times.append(t1)
        speeds.append(v1)
        walls.append(s)
        t, x, v = t1, Q(xw, xw, (ZERO, ZERO)), Q(-v1.c, -v1.b, (-v1.g[0], -v1.g[1]))
        s, at_wall = -s, True
    # (b) the last flight lasts beyond the final time
    positive(lambda q: S.v(s, t.b, v.b, q) * s, t.b, S.T)
    if not s * (S.wall(s) - S.x(s, t.b, x.b, v.b, S.T)) > 0:
        raise Failure("an event at the final time")
    out = Result()
    out.phi = (S.x(s, t.c, x.c, v.c, S.T), S.v(s, t.c, v.c, S.T))
    out.phib = (S.x(s, t.b, x.b, v.b, S.T), S.v(s, t.b, v.b, S.T))
    out.times, out.speeds, out.walls, out.w = times, speeds, walls, w
    derivative(S, out, w)
    return out


def derivative(S, out, w):
    """D Phi by the product formula (Lemma N.5) at the center (Dc) and on X (D), and its partial derivatives on X (P)"""
    zero = (ZERO, ZERO)
    # entries as triples (center, values on X by plain products, derivatives by the product rule)
    D = [[(ONE, ONE, zero), (ZERO, ZERO, zero)], [(ZERO, ZERO, zero), (ONE, ONE, zero)]]

    def mul(p, q):
        return (p[0] * q[0], p[1] * q[1], tuple(p[2][i] * q[1] + p[1] * q[2][i] for i in (0, 1)))

    def add(p, q):
        return (p[0] + q[0], p[1] + q[1], tuple(p[2][i] + q[2][i] for i in (0, 1)))

    def neg(p):
        return (-p[0], -p[1], tuple(-p[2][i] for i in (0, 1)))

    old = Q(ZERO, ZERO, zero)
    for t1, v1 in zip(out.times + [None], out.speeds + [None]):
        if t1 is None:
            tau = (S.T - old.c, S.T - old.b, tuple(-g for g in old.g))
        else:
            tau = (t1.c - old.c, t1.b - old.b, tuple(t1.g[i] - old.g[i] for i in (0, 1)))
        for j in (0, 1):
            D[0][j] = add(D[0][j], mul(tau, D[1][j]))
        if t1 is None:
            break
        ct, st = t1.b.cos(), t1.b.sin()
        m = (
            2 * t1.c.cos() / v1.c,
            2 * ct / v1.b,
            tuple(-2 * st / v1.b * t1.g[i] - 2 * ct / (v1.b * v1.b) * v1.g[i] for i in (0, 1)),
        )
        for j in (0, 1):
            p = D[0][j]
            D[1][j] = add(mul(m, p), neg(D[1][j]))
            D[0][j] = neg(p)
        old = t1
    out.Dc = [[D[i][j][0] for j in (0, 1)] for i in (0, 1)]
    out.P = [[[D[i][j][2][k] for j in (0, 1)] for i in (0, 1)] for k in (0, 1)]
    out.D = [
        [cut(D[i][j][1], D[i][j][0] + D[i][j][2][0] * w[0] + D[i][j][2][1] * w[1]) for j in (0, 1)] for i in (0, 1)
    ]


# matrices as lists of rows


def matmul(A, B):
    return [[A[i][0] * B[0][j] + A[i][1] * B[1][j] for j in (0, 1)] for i in (0, 1)]


def matvec(A, y):
    return [A[i][0] * y[0] + A[i][1] * y[1] for i in (0, 1)]


def inverse(A):
    d = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    return [[A[1][1] / d, -A[0][1] / d], [-A[1][0] / d, A[0][0] / d]]


def hull(A, B):
    return B if A is None else [[A[i][j].union(B[i][j]) for j in (0, 1)] for i in (0, 1)]


def image(S, A, c, rect, B, d):
    """image of the piece c + A([u0, u1] x [s0, s1]) in the coordinates of the parallelogram d + B[-1, 1]^2

    Returns enclosures of the two coordinates of the image, and of B^{-1} D Phi A on the piece (the matrix L of Appendix N.2).
    """
    u0, u1, s0, s1 = rect
    um, sm, du, ds = (u0 + u1) / 2, (s0 + s1) / 2, (u1 - u0) / 2, (s1 - s0) / 2
    U, V = sym(du), sym(ds)
    p = [c[i] + A[i][0] * um + A[i][1] * sm for i in (0, 1)]
    zm = [q.mid() for q in p]
    e = [p[i] - zm[i] for i in (0, 1)]
    half = [
        A[i][0].abs_upper() * du.abs_upper() + A[i][1].abs_upper() * ds.abs_upper() + e[i].abs_upper() for i in (0, 1)
    ]
    q = evaluate(S, zm[0], zm[1], half[0], half[1])
    Bi = inverse(B)
    # derivatives of D Phi along the columns of A
    G = [[[q.P[0][i][j] * A[0][n] + q.P[1][i][j] * A[1][n] for j in (0, 1)] for i in (0, 1)] for n in (0, 1)]
    Er = [[q.P[0][i][j] * e[0] + q.P[1][i][j] * e[1] for j in (0, 1)] for i in (0, 1)]
    conj = lambda M: matmul(matmul(Bi, M), A)
    L0, L1, L2, L3 = conj(q.Dc), conj(G[0]), conj(G[1]), conj(Er)
    L = [[L0[i][j] + L1[i][j] * U + L2[i][j] * V + L3[i][j] for j in (0, 1)] for i in (0, 1)]
    J = [[q.Dc[i][j] + G[0][i][j] * U + G[1][i][j] * V + Er[i][j] for j in (0, 1)] for i in (0, 1)]
    y = matvec(Bi, [q.phi[0] - d[0], q.phi[1] - d[1]])
    r = matvec(Bi, matvec(J, e))
    z = [y[i] + L[i][0] * U + L[i][1] * V + r[i] for i in (0, 1)]
    return z, L, q


def krawczyk(S, zc, half_side, iterate=1, sign=1):
    """Krawczyk test (Lemma N.1(b)) for a zero of T(z) - z in the box of the given half-side about zc

    T is the iterate of the map, or, for sign = -1, of the map followed by the reflection (x, v) -> (-x, -v).  Returns an enclosure of
    D T on the box, the enclosure of the fixed point given by the test, and the evaluations of the map on the box."""
    h = arb(half_side)
    z, evs = [q.mid() for q in zc], []
    box, rad = list(z), [h, h]
    val = list(z)
    Dc = [[ONE, ZERO], [ZERO, ONE]]
    J = [[ONE, ZERO], [ZERO, ONE]]
    neg = lambda M: [[e * sign for e in row] for row in M]
    for _ in range(iterate):
        # the image of the center is a small ball; its derivative is taken on that ball
        c = evaluate(S, val[0].mid(), val[1].mid(), val[0].rad(), val[1].rad())
        q = evaluate(S, box[0], box[1], rad[0], rad[1])
        evs.append(q)
        r = matvec(c.D, [val[0] - val[0].mid(), val[1] - val[1].mid()])
        val = [(c.phi[0] + r[0]) * sign, (c.phi[1] + r[1]) * sign]
        Dc = matmul(neg(c.D), Dc)
        J = matmul(neg(q.D), J)
        w = matvec(q.D, [sym(rad[0]), sym(rad[1])])
        nb = [(q.phi[0] + w[0]) * sign, (q.phi[1] + w[1]) * sign]
        box, rad = [nb[0].mid(), nb[1].mid()], [nb[0].rad(), nb[1].rad()]
    M = [[Dc[0][0] - 1, Dc[0][1]], [Dc[1][0], Dc[1][1] - 1]]
    Y = [[y.mid() for y in row] for row in inverse(M)]
    YJ = matmul(Y, [[J[0][0] - 1, J[0][1]], [J[1][0], J[1][1] - 1]])
    N = [[1 - YJ[0][0], -YJ[0][1]], [-YJ[1][0], 1 - YJ[1][1]]]
    YF, NW = matvec(Y, [val[0] - z[0], val[1] - z[1]]), matvec(N, [sym(h), sym(h)])
    fix = []
    for i in (0, 1):
        k = -YF[i] + NW[i]
        if not k.abs_upper() < h:
            raise Failure("the Krawczyk test failed")
        fix.append(z[i] + k)
    return J, fix, evs


def approx_fixed(S, z, iterate=1, steps=12, sign=1):
    """Newton iteration with midpoints of 200 bits, starting from floating-point numbers"""
    z = [arb(z[0]), arb(z[1])]
    for _ in range(steps):
        y, D = z, [[ONE, ZERO], [ZERO, ONE]]
        for _ in range(iterate):
            q = evaluate(S, y[0], y[1], ZERO, ZERO)
            y, D = [q.phi[0].mid() * sign, q.phi[1].mid() * sign], matmul(
                [[e * sign for e in row] for row in q.Dc], D
            )
        d = matvec(inverse([[D[0][0] - 1, D[0][1]], [D[1][0], D[1][1] - 1]]), [y[0] - z[0], y[1] - z[1]])
        z = [(z[0] - d[0]).mid(), (z[1] - d[1]).mid()]
        if max(abs(float(d[0].mid())), abs(float(d[1].mid()))) < 1e-56:
            break
    return z


def symmetric_state(beta, kappa, j=1):
    """floating-point state at the time 0 of the motion S_j from its closed form"""
    b, k = float(beta), float(kappa)
    ph = math.asin(math.pi * b / 2)
    ph = ph if j == 1 else math.pi - ph
    W = (k + 2 * math.cos(ph)) / math.pi
    return (k / 2 - W * ph - 1 + math.cos(ph) + ph * math.sin(ph) - b * ph * ph / 2, W - math.sin(ph) + b * ph)


def trace(D):
    return D[0][0] + D[1][1]
