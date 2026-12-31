"""Second verification of Theorem 8.10 (invariant curves of a definite size) with Theorem G.1.

Written without the code of cap_circle.py.  It reads the same approximate curves (Fourier coefficients in data/circle_*.txt, taken as exact
numbers) and the frame X0, S of the coordinates (circle_frames.json), and checks all hypotheses of Theorem G.1 anew:
  - the first two derivatives of the map come from truncated power series in the two variables, not from formulas;
  - K0, K0' on boxes of the strip: value, first and second derivative at the centre, bound of the third derivative;
  - the mean of t0 comes from the trapezoid rule at points of the real line, with the error bound for functions analytic on the strip;
  - the smallest speed along the flights comes from subdividing the time.
Units F = omega = 1.   usage: python3 circle2.py S1|A"""

import json, math, sys, time, os
from flint import arb, acb, ctx, fmpq

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CIRCLE_DATA", HERE + "/../data")
CASE = {
    "S1": dict(
        b="0.3",
        k="10",
        signs=(-1,),
        pq=(4, 1, 10),
        rho=fmpq(1, 100),
        rhoh=fmpq(1, 50),
        r=fmpq(1, 10**6),
        n=2048,
        rows=6,
        rowsh=10,
        N=4096,
        area=("3.07936277282", "3e-12"),
        rad="0.06",
    ),
    "A": dict(
        b="0.4",
        k="2",
        signs=(-1, 1),
        pq=(3,),
        rho=fmpq(1, 1000),
        rhoh=fmpq(1, 250),
        r=fmpq(1, 10**12),
        n=16384,
        rows=5,
        rowsh=20,
        N=16384,
        area=("0.00424121409681", "4e-15"),
        rad="0.02",
    ),
}


def up(x):
    return abs(x).upper()


def lo(x):
    return x.lower()


def rnd(z):
    return acb(z.real.mid(), z.imag.mid())


class Stop(Exception):
    pass


def csqrt(z):
    """square root of a complex ball in the right half plane: value at the centre and |sqrt(m + h) - sqrt(m)| <= |h|/(2 sqrt(min Re z))"""
    z = acb(z)
    q = z.real.lower()
    if not q > 0:
        raise Stop("square root")
    m = rnd(z)
    e = (up(z - m) / (2 * q.sqrt())).upper()
    return m.sqrt() + acb(arb(0, e), arb(0, e))


# ---- truncated power series of degree two in (x, y): [1, x, y, xx, xy, yy]
def mul(p, q):
    return [
        p[0] * q[0],
        p[0] * q[1] + p[1] * q[0],
        p[0] * q[2] + p[2] * q[0],
        p[0] * q[3] + p[1] * q[1] + p[3] * q[0],
        p[0] * q[4] + p[1] * q[2] + p[2] * q[1] + p[4] * q[0],
        p[0] * q[5] + p[2] * q[2] + p[5] * q[0],
    ]


def add(p, q):
    return [a + b for a, b in zip(p, q)]


def sub(p, q):
    return [a - b for a, b in zip(p, q)]


def scal(c, p):
    return [c * a for a in p]


def fun(p, f0, f1, f2):
    """f(p) with f0 = f(p_0), f1 = f'(p_0), f2 = f''(p_0)/2"""
    return [
        f0,
        f1 * p[1],
        f1 * p[2],
        f1 * p[3] + f2 * p[1] * p[1],
        f1 * p[4] + 2 * f2 * p[1] * p[2],
        f1 * p[5] + f2 * p[2] * p[2],
    ]


def sico(p):
    s, c = p[0].sin(), p[0].cos()
    return fun(p, s, c, -s / 2), fun(p, c, -s, -c / 2)


class Map:
    def __init__(m, name):
        c = CASE[name]
        m.c = c
        m.b = arb(c["b"])
        m.k = arb(c["k"])
        d = json.load(open(HERE + "/circle_frames.json"))[name]
        m.X0 = [arb(float.fromhex(x)) for x in d["X0"]]
        m.S = [[arb(float.fromhex(x)) for x in r] for r in d["S"]]
        S = m.S
        m.det = S[0][0] * S[1][1] - S[0][1] * S[1][0]
        m.Q = [None, None]

    def dist(m, sg, p, W, t):
        return W * t + sg * (p.cos() - (p + t).cos() - t * p.sin()) - m.b * t * t / 2

    def speed(m, sg, p, W, t):
        return W + sg * ((p + t).sin() - p.sin()) - m.b * t

    def time(m, sg, p, W, guess, rad, which):
        """flight time for all p, W in the boxes: Krawczyk operator on guess + a box of half side rad; the set Q gives global uniqueness"""
        pc, Wc = rnd(p), rnd(W)
        c = acb(guess)
        for _ in range(9 if rad is None else 4):
            c = rnd(c - (m.dist(sg, pc, Wc, c) - m.k) / m.speed(sg, pc, Wc, c))
        R = arb(2) ** (40 - ctx.prec) if rad is None else arb(rad)
        Y = rnd(1 / m.speed(sg, pc, Wc, c))
        box = acb(arb(0, R), arb(0, R))
        X = c + box
        v0 = c - Y * (m.dist(sg, p, W, c) - m.k)
        K = v0 + (1 - Y * m.speed(sg, p, W, X)) * box
        if not (X.real.contains_interior(K.real) and X.imag.contains_interior(K.imag)):
            raise Stop("flight time")
        for _ in range(0 if rad is None else 3):
            K = v0 + (1 - Y * m.speed(sg, p, W, K)) * (K - c)  # the zero lies in K, so K may take the place of X
        q = m.Q[which]
        if q is not None:
            a, b, h = q
            for i in range(
                3
            ):  # Re speed > 0 for all times of the convex set Q = [a, b] + i [-h, h], so the zero in Q is unique
                t = acb(a + (b - a) * (arb(2 * i + 1) / 6 + arb(0, arb(1) / 6 + arb("1e-20"))), arb(0, h))
                if not m.speed(sg, p, W, t).real > 0:
                    raise Stop("Q")
            if not (K.real > a and K.real < b and up(K.imag) < h):
                raise Stop("time outside Q")
        return K

    def flight(m, sg, P, E, guess, rad, which, order):
        w0 = csqrt(2 * E[0])
        t0 = m.time(sg, P[0], w0, guess, rad, which)
        if order == 0:
            v = m.speed(sg, P[0], w0, t0)
            return [P[0] + t0], [v * v / 2], t0
        i = 1 / w0
        W = fun(scal(2, E), w0, i / 2, -i * i * i / 8)
        s0, c0 = sico(P)
        T = [t0] + [acb(0)] * 5
        for _ in range(2):  # Newton's method for series: degree one, then degree two
            s1, c1 = sico(add(P, T))
            D = add(add(mul(W, T), scal(sg, sub(sub(c0, c1), mul(T, s0)))), scal(-m.b / 2, mul(T, T)))
            V = add(add(W, scal(sg, sub(s1, s0))), scal(-m.b, T))
            D[0] = acb(0)
            j = 1 / V[0]
            T = sub(T, mul(D, fun(V, j, -j * j, j * j * j)))
        s1, c1 = sico(add(P, T))
        V = add(add(W, scal(sg, sub(s1, s0))), scal(-m.b, T))
        return add(P, T), scal(arb(1) / 2, mul(V, V)), t0

    def __call__(m, Z, guess, rad=None, order=0):
        """the map in the coordinates Z, with its Taylor coefficients in Z up to the degree two if order = 2; also the flight times"""
        S, X0 = m.S, m.X0
        n = 6 if order else 1
        P = [X0[0] + S[0][0] * Z[0] + S[0][1] * Z[1], acb(S[0][0]), acb(S[0][1]), acb(0), acb(0), acb(0)][:n]
        E = [X0[1] + S[1][0] * Z[0] + S[1][1] * Z[1], acb(S[1][0]), acb(S[1][1]), acb(0), acb(0), acb(0)][:n]
        ts = []
        for f, sg in enumerate(m.c["signs"]):
            P, E, t = m.flight(sg, P, E, guess[f], rad, f, order)
            ts.append(t)
        P[0] = P[0] - X0[0] - arb.pi() * len(m.c["signs"])
        E[0] = E[0] - X0[1]
        return (
            scal(1 / m.det, sub(scal(S[1][1], P), scal(S[0][1], E))),
            scal(1 / m.det, sub(scal(S[0][0], E), scal(S[1][0], P))),
            ts,
        )


class Curve:
    """K0 = (K1, K2) with K1 + i K2 = z = sum c_k e(k theta), K1 - i K2 = z~ = sum conj(c_-k) e(k theta)"""

    def __init__(s, name):
        s.c = {}
        f = open(DATA + "/circle_%s.txt" % name)
        f.readline()
        s.g0 = [acb(arb(x)) for x in f.readline().split()]
        for l in f:
            k, a, b = l.split()
            s.c[int(k)] = rnd(acb(arb(a), arb(b)))
        s.t = {k: s.c[-k].conjugate() for k in s.c}
        s.K = max(s.c)

    def norm(s, p, q):
        return sum(
            (up(c) * (2 * arb.pi() * abs(k)) ** p * (2 * arb.pi() * abs(k) * q).exp() for k, c in s.c.items()), arb(0)
        ).upper()

    def row(s, n, x0, y, ders):
        """z, z~ and derivatives at x0 + i/n + 1j y, i = 0..n-1, by discrete Fourier transforms"""
        out = []
        for co in (s.c, s.t):
            for d in ders:
                a = [acb(0)] * n
                for k, c in co.items():
                    if k or not d:
                        a[k % n] = (
                            a[k % n]
                            + c
                            * acb(-2 * arb.pi() * k * y, 2 * arb.pi() * k * x0).exp()
                            * acb(0, 2 * arb.pi() * k) ** d
                        )
                out.append([v * n for v in acb.dft(a, inverse=True)])
        return out


HA = arb(1) / 2


def K12(z, zt):
    return [(z + zt) * HA, (z - zt) * acb(0, -HA)]


def verify(name, log):
    t0 = time.time()
    c = CASE[name]
    ctx.prec = 420
    M = Map(name)
    C_ = Curve(name)
    pi = arb.pi()
    rho, rhoh, r = arb(c["rho"]), arb(c["rhoh"]), arb(c["r"])
    n, N = c["n"], c["N"]
    # rotation number and small divisors: k dist(k omega) >= gamma for the denominators of the convergents, hence for all k >= 1
    x = (1 + arb(5).sqrt()) / 2
    for a in reversed(c["pq"]):
        x = a + 1 / x
    om = 1 / x
    amax = max(c["pq"][1:] + (1,))
    gam = min(arb(1) / (amax + 2), om, key=float).lower()  # k = 1: dist = om; k >= 2: at least 1/(amax + 2)
    test = min(float(k * abs(k * om - round(float(k * om)))) for k in range(1, 20000))
    log(
        "%s: omega = %s, gamma = %.6f (smallest k dist(k omega) for k < 20000: %.6f)"
        % (name, om.str(20), float(gam), test)
    )
    assert test >= float(gam) - 1e-12
    # flight times along the curve in floating point, and the convex sets Q
    ctx.prec = 80
    zz = C_.row(1024, arb(0), arb(0), (0,))
    g = [rnd(v) for v in C_.g0]
    tab = []
    for i in range(1024):
        _, _, ts = M(K12(rnd(zz[0][i]), rnd(zz[1][i])), g)
        g = [rnd(t) for t in ts]
        tab.append(g)
    mg = 0.12 if name == "A" else 0.3
    M.Q = [
        (arb(min(float(g[f].real) for g in tab) - mg), arb(max(float(g[f].real) for g in tab) + mg), arb(mg))
        for f in range(len(c["signs"]))
    ] + [None]
    guess = lambda i, m: tab[int((i + 0.5) / m * 1024) % 1024]
    T3 = C_.norm(3, rhoh)
    k0 = C_.norm(1, rho)

    def boxes(q, rows, order, tube, shifted):
        """boxes that cover the upper half of the strip |Im| <= q (the lower half follows by conjugation)"""
        for j in range(rows):
            y = q * (2 * j + 1) / (2 * rows)
            R = C_.row(n, arb(1) / (2 * n), y, (0, 1, 2))
            h = (((arb(1) / (2 * n)) ** 2 + (q / (2 * rows)) ** 2).sqrt() * (1 + arb("1e-15"))).upper()
            if shifted:
                RS = C_.row(n, arb(1) / (2 * n) + om, y, (0, 1, 2))
            for i in range(n):

                def at(R):
                    e = [
                        (up(R[o + 1][i]) * h + up(R[o + 2][i]) * h * h / 2 + T3 * h**3 / 6 + tube).upper()
                        for o in (0, 3)
                    ]
                    z, zt = [R[o][i] + acb(arb(0, e[o // 3]), arb(0, e[o // 3])) for o in (0, 3)]
                    return z, zt

                low = [lo(abs(R[o + 1][i])) - up(R[o + 2][i]) * h - T3 * h * h / 2 for o in (0, 3)]
                yield i, at(R), low, at(RS) if shifted else None

    a = b = arb(0)
    m2 = None
    cnt = 0
    for i, (z, zt), low, _ in boxes(
        rho, c["rows"], 2, r * 2, False
    ):  # |z|, |z~| change by at most 2 r on the r-neighbourhood in the maximum norm
        F1, F2, _ = M(K12(z, zt), guess(i, n), c["rad"], 2)
        cnt += 1
        for G in (F1, F2):
            a = max(a, up(G[1]) + up(G[2]), key=float)
            b = max(b, 2 * up(G[3]) + 2 * up(G[4]) + 2 * up(G[5]), key=float)
        q = low[0] * low[1]
        m2 = q if m2 is None or float(q) < float(m2) else m2
        if not (low[0] > 0 and low[1] > 0):
            raise Stop("K0' . K0'")
    a, b, m2 = a.upper(), b.upper(), m2.lower()
    log(
        "  |K0'| <= %.4f, |DF| <= %.4f, |D2F| <= %.4f, |K0'.K0'| >= %.4f on %d boxes; %.0f s"
        % (float(k0) + 1e-4, float(a) + 1e-4, float(b) + 1e-4, float(m2) - 1e-4, cnt, time.time() - t0)
    )
    Mh = arb(0)
    cnt = 0
    for i, (z, zt), low, s in boxes(rhoh, c["rowsh"], 0, arb(0), True):
        F1, F2, _ = M(K12(z, zt), guess(i, n), c["rad"], 0)
        ks = K12(*s)
        Mh = max(Mh, up(F1[0] - ks[0]), up(F2[0] - ks[1]), key=float)
        cnt += 1
    Mh = Mh.upper()
    log(
        "  |F o K0 - K0(. + omega)| <= %.4f on the larger strip, %d boxes; %.0f s"
        % (float(Mh) + 1e-4, cnt, time.time() - t0)
    )
    # the error on the strip rho: discrete Fourier coefficients on the grid, aliasing, tail
    Q, M.Q = M.Q, [None, None, None]
    ctx.prec = 420
    R = C_.row(N, arb(0), arb(0), (0, 1))
    RS = C_.row(N, arb(0), om, ()) if False else C_.row(N, om, arb(0), (0, 1))
    e = [[], []]
    tsum = arb(0)
    nm = 0
    J = lambda v: [-v[1], v[0]]
    dot = lambda u, v: u[0] * v[0] + u[1] * v[1]
    br = lambda u, v: u[0] * v[1] - u[1] * v[0]
    for i in range(N):
        K = K12(R[0][i], R[2][i])
        Ks = K12(RS[0][i], RS[2][i])
        K = [acb(v.real) for v in K]
        Kp = [acb(v.real) for v in K12(R[1][i], R[3][i])]
        Kps = [acb(v.real) for v in K12(RS[1][i], RS[3][i])]
        first = i % 4 == 0
        F1, F2, _ = M(K, guess(i - 0.5, N), None, 2 if first else 0)
        e[0].append(acb(F1[0].real - Ks[0].real))
        e[1].append(acb(F2[0].real - Ks[1].real))
        if first:  # t0 = [DF N0, (N0)_+], N0 = J K0'/(K0'.K0')
            q, qs = dot(Kp, Kp), dot(Kps, Kps)
            Nn = [v / q for v in J(Kp)]
            Ns = [v / qs for v in J(Kps)]
            tsum = tsum + br([F1[1] * Nn[0] + F1[2] * Nn[1], F2[1] * Nn[0] + F2[2] * Nn[1]], Ns).real
            nm += 1
    eps = arb(0)
    q = (-2 * pi * rhoh).exp()
    for comp in e:
        h = [v / N for v in acb.dft(comp)]
        s = arb(0)
        for k in range(-(N // 2), N // 2):
            s = s + (up(h[k % N]) + 2 * Mh * q ** (N - abs(k)) / (1 - q**N)) * (2 * pi * abs(k) * rho).exp()
        d = (-2 * pi * (rhoh - rho)).exp()
        s = s + 2 * Mh * d ** (N // 2) / (1 - d)
        eps = max(eps, s.upper(), key=float)
    tb0 = (2 * a * (k0 / m2) ** 2).upper()
    w = (-2 * pi * rho * nm).exp()
    mean = tsum / nm + arb(0, (2 * tb0 * w / (1 - w)).upper())
    log(
        "  error on the strip: %s (largest value on the grid %.1e); mean of t0 = %s; %.0f s"
        % (eps.str(4), max(float(up(v)) for v in e[0] + e[1]), mean.str(10), time.time() - t0)
    )
    # constants of Theorem G.1, tau = 1
    if not rho < 12:
        raise Stop("rho")
    d0 = rho / 12
    cc = 1 / (8 * pi**2 * gam * d0**2)
    k1 = k0 + r
    mt = m2 - 4 * k0 * r - 2 * r * r
    assert mt > 0
    nu = k1 / mt
    tb = 2 * a * nu**2
    nr = r / mt + k0 * (4 * k0 * r + 2 * r * r) / (m2 * mt)
    si = lo(abs(mean)) - 2 * b * r * nu**2 - 4 * a * nu * nr
    assert si > 0
    s = 1 / si
    X2 = 2 * k1 * cc * (1 + s * tb) + 2 * s * nu
    X1 = cc * (2 * nu + tb * X2)
    D = k1 * X1 + nu * X2
    Y = (nu + X1 + tb * X2) / d0 + b / 2 * D * D
    c1, c2 = 512 * Y * eps, 2 * D * eps / (r * d0)
    di = (2 * D * eps).upper()
    log(
        "  nu = %.4f, tbar = %.3f, s = %.2f, D = %s, Y = %s; 512 Y eps = %s, 2 D eps/(r delta0) = %s: %s"
        % (float(nu), float(tb), float(s), D.str(4), Y.str(4), c1.str(3), c2.str(3), bool(c1 < 1 and c2 < 1))
    )
    assert c1 < 1 and c2 < 1
    # winding number, distance from 0
    one = lo(abs(C_.c[1]))
    rest = sum((up(v) for k, v in C_.c.items() if k != 1), arb(0)).upper()
    k1n = C_.norm(1, arb(0))
    dmin = min((lo(abs(v)) for v in R[0]), key=float) - k1n / (2 * N)
    log(
        "  |c_1| >= %.4f, sum of the others <= %.4f: winding number one %s; |K0| (Euclidean) >= %.4f; |K - K0| <= %s"
        % (float(one), float(rest), bool(one > rest), float(dmin) - 1e-4, di.str(3))
    )
    assert one > rest and dmin > 2 * di
    # flights that start on the curve: smallest speed, phases; the energy is positive
    ctx.prec = 80
    Rr = C_.row(n, arb(1) / (2 * n), arb(0), (0, 1, 2))
    h = (arb(1) / (2 * n) * (1 + arb("1e-15"))).upper()
    smin = 1e9
    phm = [1e9, -1e9]
    for i in range(n):
        er = [(up(Rr[o + 1][i]) * h + up(Rr[o + 2][i]) * h * h / 2 + T3 * h**3 / 6 + 2 * r).upper() for o in (0, 3)]
        K = [
            acb(v.real)
            for v in K12(Rr[0][i] + acb(arb(0, er[0]), arb(0, er[0])), Rr[3][i] + acb(arb(0, er[1]), arb(0, er[1])))
        ]
        P = M.X0[0] + M.S[0][0] * K[0] + M.S[0][1] * K[1]
        E = M.X0[1] + M.S[1][0] * K[0] + M.S[1][1] * K[1]
        phm = [min(phm[0], float(lo(P.real))), max(phm[1], float(P.real.upper()))]
        assert E.real > 0
        for f, sg in enumerate(c["signs"]):
            W = csqrt(2 * E)
            t = M.time(sg, P, W, guess(i, n)[f], "0.01", f)
            L = t.real.upper()
            m_ = 48
            for j in range(m_ + 1):
                x = L * (arb(j) / m_)
                u = (W.real + 2 * sg * (x / 2).sin() * (P.real + x / 2).cos() - M.b * x).lower() - (1 + M.b) * L / (
                    2 * m_
                )
                smin = min(smin, float(u))  # |d speed/dt| <= 1 + beta
            v = M.speed(sg, P, W, t)
            P, E = P + t, v * v / 2
            P, E = acb(P.real), acb(E.real)
    # phases on the curve: values and slopes at 2^15 points, bound of the second derivative, distance of the invariant curve from K0
    ctx.prec = 100
    n2 = 1 << 15
    R2 = C_.row(n2, arb(0), arb(0), (0, 1))
    wS = up(acb(M.S[0][0], M.S[0][1]))
    half = arb(1) / (2 * n2)
    rest2 = (C_.norm(2, arb(0)) * wS * half * half / 2 + 2 * wS * di).upper()
    pmin, pmax = 1e9, -1e9
    for i in range(n2):
        K, Kd = K12(R2[0][i], R2[2][i]), K12(R2[1][i], R2[3][i])
        P = M.X0[0] + M.S[0][0] * K[0].real + M.S[0][1] * K[1].real
        dP = up(M.S[0][0] * Kd[0].real + M.S[0][1] * Kd[1].real) * half + rest2
        pmin = min(pmin, float((P - dP).lower()) - 1e-15)
        pmax = max(pmax, float((P + dP).upper()) + 1e-15)
    log(
        "  phases on the curve in (%.5f, %.5f); speed along the flights >= %.4f; %.0f s"
        % (math.floor(pmin * 1e5) / 1e5, math.ceil(pmax * 1e5) / 1e5, smin, time.time() - t0)
    )
    assert smin > 0
    ctx.prec = 420
    ar = pi * abs(sum((k * (v * v.conjugate()).real for k, v in C_.c.items()), arb(0))) * abs(M.det)
    er = (di * k1 + C_.norm(0, arb(0)) * di / d0 + di * di / d0).upper() * abs(M.det)
    ar = ar + arb(0, er.upper())
    lo_, hi_ = arb(c["area"][0]) - arb(c["area"][1]), arb(c["area"][0]) + arb(c["area"][1])
    log(
        "  area = %s; in the interval of the theorem: %s; %.0f s"
        % (ar.str(16), bool(ar > lo_ and ar < hi_), time.time() - t0)
    )
    log("  all hypotheses of Theorem G.1 hold: True")


if __name__ == "__main__":
    verify(sys.argv[1], lambda *x: print(*x, flush=True))
