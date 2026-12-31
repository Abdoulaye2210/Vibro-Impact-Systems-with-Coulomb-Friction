#!/usr/bin/env python3
"""Second proofs, in ball arithmetic, of the statements that rest on the programs of the folder cap and on validated_twist.py.
Written from the statements of the paper; shares no code with those programs.

part hom    Theorem 14.1, Theorem O.1 (a): for each of the eleven parameter points the hypotheses of Lemma L.1 on a box B around S1
            and those of Proposition L.4 for a chain of parallelograms N_0, ..., N_n; Propositions L.5 and L.6: the same for the
            box and the homoclinic orbit that the paper prints
part seven  Proposition O.4: three periodic points of period seven, and Proposition 6.4: the motion with three crossings
part stick  Theorem 12.4 (a) to (e) and Theorem O.2 (a) to (d): invariant interval, fixed point, orbit of period 3, 5 or 7
part twist  Theorem 8.5 (b): the first Birkhoff coefficient of S1 at (0.55, 2); Theorem 8.6: those of A; the trace of A
The parts hom, seven and stick also compare the numbers printed in the statements and in Tables 24 and 25 with the enclosures.
usage: python3 a39_proofs2.py [hom] [seven] [stick] [twist] (all parts without an argument); needs python-flint and numpy,
and, for the last two parts, cap_entropy.py and balljet.py of the folder kam (directory given in the variable KAM)"""

import sys, os, math, time
import numpy as np
from flint import arb, ctx

ctx.prec = 200
ONE = arb(0, 1)  # the interval [-1, 1]


def mag(x):
    return arb(x.abs_upper())


def low(x):
    return arb(x.abs_lower())


def mul(A, B):
    return [[A[i][0] * B[0][j] + A[i][1] * B[1][j] for j in (0, 1)] for i in (0, 1)]


def app(A, v):
    return [A[0][0] * v[0] + A[0][1] * v[1], A[1][0] * v[0] + A[1][1] * v[1]]


def inv(A):
    d = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    return [[A[1][1] / d, -A[0][1] / d], [-A[1][0] / d, A[0][0] / d]]


def mid(x):
    return arb(x.mid())


def add(A, B):
    return [[A[i][j] + B[i][j] for j in (0, 1)] for i in (0, 1)]


def scal(A, c):
    return [[A[i][j] * c for j in (0, 1)] for i in (0, 1)]


def deriv(res, L, R, P, h, e):
    """L D R for the derivative D of the map at all points c + P (p, q) + r with |p| <= h_1, |q| <= h_2, |r_i| <= e_i (mean value
    form; the multiplications by L and R are made before the intervals are added)"""
    _, D, G = res
    Q = mul(L, mul(D, R))
    C = [mul(L, mul(G[i], R)) for i in (0, 1)]
    for j in (0, 1):
        if h[j] > 0:
            Q = add(Q, scal(add(scal(C[0], P[0][j]), scal(C[1], P[1][j])), ONE * h[j]))
        Q = add(Q, scal(C[j], ONE * e[j]))
    return Q


class Fail(Exception):
    pass


def need(c, s):
    if not c:
        raise Fail(s)


class Map:
    """The stroboscopic map (F = omega = 1, walls at -kappa/2 and kappa/2) on states with v > 0 whose motion hits the right wall
    once, then the left wall once, and has no velocity zero on [0, 2 pi] and no event at the times 0 and 2 pi."""

    def __init__(s, beta, kappa):
        s.b, s.k = arb(beta), arb(kappa)
        s.r = s.k / 2
        s.T = 2 * arb.pi()
        s.a = s.b.acos()
        s.top = arb.pi() - s.a
        s.bot = s.T - s.a
        s.fb, s.fr = float(beta), float(kappa) / 2
        s.count = 0

    def flo(s, x, v):
        """floating point, vectors: states at 2 pi and the impact times; nan where the motion is not of the kind above"""
        b, r = s.fb, s.fr
        x, v = np.asarray(x, float), np.asarray(v, float)
        h = np.linspace(0, 2 * np.pi, 90)[:, None]

        def first(xf, vf, wall, sg, t0):
            t = t0 + h
            bad = sg * vf(t) <= 0
            hit = sg * (xf(t) - wall) >= 0
            hit[0] = False
            bad[0] = False
            i = np.argmax(hit, 0)
            ok = hit.any(0) & ~((np.argmax(bad, 0) <= i) & bad.any(0))
            u = np.take_along_axis(t, i[None], 0)[0]
            for _ in range(8):
                u = u - (xf(u) - wall) / vf(u)
            return np.where(ok, u, np.nan)

        with np.errstate(all="ignore"):
            v1f = lambda t: v + np.sin(t) - b * t
            x1f = lambda t: x + v * t + 1 - np.cos(t) - b * t * t / 2
            t1 = first(x1f, v1f, r, 1, np.zeros_like(x))
            w = v1f(t1)
            v2f = lambda t: -w + np.sin(t) - np.sin(t1) + b * (t - t1)
            x2f = lambda t: r - w * (t - t1) - np.cos(t) + np.cos(t1) - np.sin(t1) * (t - t1) + b * (t - t1) ** 2 / 2
            t2 = first(x2f, v2f, -r, -1, t1)
            u = -v2f(t2)
            T = 2 * np.pi
            d = T - t2
            X = -r + u * d - 1 + np.cos(t2) - np.sin(t2) * d - b * d * d / 2
            V = u - np.sin(t2) - b * d
            m = T - math.acos(b)
            ok = (t2 < T) & (V > 0) & (X < r) & ((m < t2) | (u + np.sin(m) - np.sin(t2) - b * (m - t2) > 0))
            q = np.where(ok, 1.0, np.nan)
        return X * q, V * q, t1, t2

    def newton(s, l, dl, g):
        """the zero of l near g at the centre: interval Newton test on an interval of radius 2^-150"""
        m = arb(g)
        for _ in range(9):
            m = mid(m - l(m) / dl(m))
        t = m + ONE * arb(2) ** -150
        n = m - l(m) / dl(t)
        need(t.contains_interior(n), "Newton test at the centre")
        return n

    def ev(s, c, w):
        """image of the exact point c, derivative D at c, and enclosures of the derivatives of D with respect to x and v on the box
        |x - c_x| <= w_x, |v - c_v| <= w_v; certifies for every state of the box the sequence of events of the class
        """
        s.count += 1
        b, r, T = s.b, s.r, s.T
        cx, cv = c
        Wx, Wv = ONE * w[0], ONE * w[1]
        g = s.flo([float(cx)], [float(cv)])
        need(g[0][0] == g[0][0], "floating-point motion")
        g1, g2 = float(g[2][0]), float(g[3][0])
        # centre
        X1 = lambda t: cx + cv * t + 1 - t.cos() - b * t * t / 2 - r
        V1 = lambda t: cv + t.sin() - b * t
        t1 = s.newton(X1, V1, g1)
        v1 = V1(t1)
        s1, c1 = t1.sin(), t1.cos()
        X2 = lambda t: 2 * r - v1 * (t - t1) - t.cos() + c1 - s1 * (t - t1) + b * (t - t1) ** 2 / 2
        V2 = lambda t: -v1 + t.sin() - s1 + b * (t - t1)
        t2 = s.newton(X2, V2, g2)
        v2 = V2(t2)
        d = T - t2
        im = [-r - v2 * d - 1 + t2.cos() - t2.sin() * d - b * d * d / 2, -v2 - t2.sin() - b * d]
        # box, first flight: for every state of the box one zero of the position minus the wall in T1
        x0, v0 = cx + Wx, cv + Wv
        need(x0 > -r and x0 < r and v0 > 0, "start")
        m = mid(t1)
        L = X1(m) + Wx + m * Wv
        R = 2 * (w[0] + w[1] * m) / mid(v1) + arb(2) ** -140
        for _ in range(12):
            T1 = m + ONE * R
            D = v0 + T1.sin() - b * T1
            if D > 0:
                N = m - L / D
                if T1.contains_interior(N):
                    break
            R = 2 * R
        else:
            raise Fail("first impact")
        T1 = N
        S1, C1 = T1.sin(), T1.cos()
        U = v0 + S1 - b * T1
        need(U > 0 and T1 < s.bot and T1 > 0, "speed on the first flight")
        gx, gv = -1 / U, -T1 / U
        hx, hv = (C1 - b) * gx, 1 + (C1 - b) * gv
        W1 = v1 + hx * Wx + hv * Wv
        W1 = W1.intersection(U) if W1.overlaps(U) else W1
        # second flight
        m = mid(t2)
        q = m - T1
        D1 = W1 - (C1 + b) * q
        L = X2(m) + (D1 * gx - q * hx) * Wx + (D1 * gv - q * hv) * Wv
        R = 2 * mag(L) / low(v2) + arb(2) ** -140
        for _ in range(12):
            T2 = m + ONE * R
            D = -W1 + T2.sin() - S1 + b * (T2 - T1)
            if D < 0:
                N = m - L / D
                if T2.contains_interior(N):
                    break
            R = 2 * R
        else:
            raise Fail("second impact")
        T2 = N
        S2, C2 = T2.sin(), T2.cos()
        U = -W1 + S2 - S1 + b * (T2 - T1)
        need(W1 > 0 and U < 0 and T2 < T and T2 > T1, "speed on the second flight")
        need(T1 > s.top or -W1 + s.top.sin() - S1 + b * (s.top - T1) < 0, "velocity zero on the second flight")
        q = T2 - T1
        e = -W1 + (C1 + b) * q
        kx, kv = (q * hx + e * gx) / U, (q * hv + e * gv) / U
        lx, lv = -hx - (C1 + b) * gx + (C2 + b) * kx, -hv - (C1 + b) * gv + (C2 + b) * kv
        W2 = v2 + lx * Wx + lv * Wv
        W2 = W2.intersection(U) if W2.overlaps(U) else W2
        # third flight
        d = T - T2
        u = -W2
        need(u > 0 and u - S2 - b * d > 0, "speed on the third flight")
        need(T2 > s.bot or u + s.bot.sin() - S2 - b * (s.bot - T2) > 0, "velocity zero on the third flight")
        need(-r + u * d - 1 + C2 - S2 * d - b * d * d / 2 < r, "third impact")
        # derivative: product of the flight matrices and of the impact matrices at the centre, plus the mean value form with the
        # derivatives of the factors on the box
        F = lambda t: [[arb(1), t], [arb(0), arb(1)]]
        I = lambda c, v: [[arb(-1), arb(0)], [2 * c / v, arb(-1)]]
        O = arb(0)
        prod = lambda q: mul(q[0], mul(q[1], mul(q[2], mul(q[3], q[4]))))
        D = prod([F(T - t2), I(t2.cos(), v2), F(t2 - t1), I(c1, v1), F(t1)])
        A = [F(d), I(C2, W2), F(T2 - T1), I(C1, W1), F(T1)]
        G = []
        for dt1, dv1, dt2, dv2 in ((gx, hx, kx, lx), (gv, hv, kv, lv)):
            B = [
                [[O, -dt2], [O, O]],
                [[O, O], [-2 * S2 / W2 * dt2 - 2 * C2 / W2**2 * dv2, O]],
                [[O, dt2 - dt1], [O, O]],
                [[O, O], [-2 * S1 / W1 * dt1 - 2 * C1 / W1**2 * dv1, O]],
                [[O, dt1], [O, O]],
            ]
            g = [[O, O], [O, O]]
            for j in range(5):
                g = add(g, prod(A[:j] + [B[j]] + A[j + 1 :]))
            G.append(g)
        return im, D, G

    def S1(s):
        """closed form of Theorem 6.1"""
        f = (arb.pi() * s.b / 2).asin()
        C = (1 - (arb.pi() * s.b / 2) ** 2).sqrt()
        W = (s.k + 2 * C) / arb.pi()
        d = arb.pi() - f
        return [
            -(s.r - W * d + f.cos() + 1 - f.sin() * d + s.b * d * d / 2),
            W + f.sin() - s.b * d,
        ], 2 - 2 * arb.pi() ** 2 * C / (s.k + 2 * C)


def frame(P, h):
    """half widths of the smallest box that contains P [-h_1, h_1] x [-h_2, h_2]"""
    return [mag(P[0][0]) * h[0] + mag(P[0][1]) * h[1], mag(P[1][0]) * h[0] + mag(P[1][1]) * h[1]]


def dec(x, n=6):
    return x.str(n, radius=False)


def hom(beta, kappa, eps0=None, given=None):
    t0 = time.time()
    M = Map(beta, kappa)
    S, trs = M.S1()
    tr = trs * trs - 2
    lu = (tr + (tr * tr - 4).sqrt()) / 2
    k = arb(1) / 50
    rho = arb(1) / 1000
    Z = arb(0)
    E = [[arb(1), Z], [Z, arb(1)]]

    def at(z):  # exact centre close to the point z, and the bounds of the offset
        c = [mid(z[0]), mid(z[1])]
        return c, [mag(z[0] - c[0]), mag(z[1] - c[1])]

    def piece(z, P, h):  # the piece z + P [-h_1, h_1] x [-h_2, h_2]
        c, e = at(z)
        w = frame(P, h)
        return M.ev(c, [w[0] + e[0], w[1] + e[1]]), e

    c, e = at(S)
    res = M.ev(c, [q + arb(2) ** -150 for q in e])
    err = max(float(mag(res[0][i] - S[i])) for i in (0, 1))
    D = res[1]
    ew, evec = np.linalg.eig(np.array([[float(D[i][j]) for j in (0, 1)] for i in (0, 1)]))
    ew, evec = np.real(ew), np.real(evec)
    i = int(np.argmax(abs(ew)))
    eu, es = evec[:, i], evec[:, 1 - i]
    eu = eu * np.sign(eu[0])
    es = es * np.sign(es[0])
    if given:
        eu, es = np.array(given["eu"]), np.array(given["es"])
    P = [[arb(float(eu[0])), arb(float(es[0]))], [arb(float(eu[1])), arb(float(es[1]))]]
    Pi = inv(P)
    ls = min(arb("2.5"), arb(math.floor(0.8 * float(lu) * 100)) / 100, key=float) if not given else arb(given["ls"])
    # ---- hypotheses (H1), (H2), (H3) of Lemma L.1 on B
    n = 16
    h = rho / n
    H = None
    bmax = arb(0)
    for i in range(n):
        for j in range(n):
            y = app(P, [-rho + (2 * i + 1) * h, -rho + (2 * j + 1) * h])
            res, e = piece([S[0] + y[0], S[1] + y[1]], P, [h, h])
            Q = deriv(res, Pi, P, P, [h, h], e)
            H = Q if H is None else [[H[a][b].union(Q[a][b]) for b in (0, 1)] for a in (0, 1)]
            X = deriv(res, Pi, E, P, [h, h], e)
            y = (
                app(Pi, [res[0][0] - S[0], res[0][1] - S[1]])[1]
                + Q[1][0] * ONE * h
                + Q[1][1] * ONE * h
                + X[1][0] * ONE * e[0]
                + X[1][1] * ONE * e[1]
            )
            need(mag(y) < rho, "H3, b")
            bmax = max(bmax, mag(y) / rho, key=float)
    a11, a12, a21, a22 = [low(H[0][0]), mag(H[0][1]), mag(H[1][0]), mag(H[1][1])]
    det = H[0][0] * H[1][1] - H[0][1] * H[1][0]
    need(a21 + a22 * k < k * (a11 - a12 * k) and a11 - a12 / k > ls, "H1 strict")
    need(det > 0 and a22 * k + a12 < k * (a11 - a21 * k) and (a11 - a21 / k) / mag(det) > ls, "H2 strict")
    print("     (H1) and (H2) hold with strict inequalities")
    edge = []
    for sg in (-1, 1):
        for j in range(n):
            y = app(P, [sg * rho, -rho + (2 * j + 1) * h])
            res, e = piece([S[0] + y[0], S[1] + y[1]], P, [Z, h])
            Q = deriv(res, Pi, P, P, [Z, h], e)
            X = deriv(res, Pi, E, P, [Z, h], e)
            y = (
                (
                    app(Pi, [res[0][0] - S[0], res[0][1] - S[1]])[0]
                    + Q[0][1] * ONE * h
                    + X[0][0] * ONE * e[0]
                    + X[0][1] * ONE * e[1]
                )
                * sg
                / rho
            )
            need(y > 1, "H3, a")
            edge.append((sg, arb(y.lower())))
    # ---- a homoclinic orbit in floating point
    Pf = np.array([[float(q) for q in r] for r in P])
    Pfi = np.linalg.inv(Pf)
    Sf = np.array([float(S[0]), float(S[1])])
    lam = float(lu)
    r0 = float(rho)
    best = None

    def fl(s, eps, j):  # coordinates (a, b) of the j-th iterate of S1 + eps s e_u
        X, V = Sf[:, None] + eps * Pf[:, :1] * s
        for _ in range(j):
            X, V, _, _ = M.flo(X, V)
        return Pfi @ np.array([X - Sf[0], V - Sf[1]])

    for eps in ((-1, 1) if eps0 is None else (eps0,)) if not given else ():
        s = 1e-8 * lam ** (np.arange(8001) / 8000)
        X, V = Sf[:, None] + eps * Pf[:, :1] * s
        left = np.zeros(s.size, bool)
        found = False
        for j in range(1, 41):
            if found or (best is not None and j >= best[0]):
                break
            X, V, _, _ = M.flo(X, V)
            y = Pfi @ np.array([X - Sf[0], V - Sf[1]])
            left |= abs(y[0]) > 20 * r0
            i = np.flatnonzero(
                left[:-1] & left[1:] & (y[0][:-1] * y[0][1:] < 0) & (abs(y[1][:-1]) < 0.2) & (abs(y[1][1:]) < 0.2)
            )
            if not i.size:
                continue
            p, q, sg = s[i].copy(), s[i + 1].copy(), np.sign(y[0][i])
            for _ in range(48):
                m = (p + q) / 2
                ym = fl(m, eps, j)
                up = np.sign(ym[0]) == sg
                p, q = np.where(up, m, p), np.where(up, q, m)
            ym = fl(p, eps, j)
            good = np.flatnonzero((abs(ym[1]) < 0.85 * r0) & (abs(ym[0]) < 0.3 * r0))
            if good.size:
                g = good[0]
                best = (j, eps, p[g] * (1 - 1e-7), q[g] * (1 + 1e-7))
                found = True
    if given:
        best = given["start"]
    need(best is not None, "no homoclinic orbit found")
    jr, eps, sa, sb = best

    def orbit(s):
        z = [mid(S[0] + eps * P[0][0] * s), mid(S[1] + eps * P[1][0] * s)]
        o = [z]
        Ds = []
        for _ in range(jr):
            im, D, _ = M.ev(z, [Z, Z])
            z = [mid(im[0]), mid(im[1])]
            o.append(z)
            Ds.append(D)
        return o, Ds, app(Pi, [z[0] - S[0], z[1] - S[1]])

    s1, s2 = arb(float(sa)), arb(float(sb))
    y1, y2 = mid(orbit(s1)[2][0]), mid(orbit(s2)[2][0])
    need(float(y1) * float(y2) < 0, "bracket")
    for _ in range(80):  # regula falsi with halving
        s3 = mid(s1 - (s2 - s1) * y1 / (y2 - y1))
        o, Ds, y = orbit(s3)
        q = mid(y[0])
        if abs(float(q)) < 1e-20:
            break
        if float(q) * float(y1) > 0:
            s1, y1 = s3, q
            y2 = y2 / 2
        else:
            s2, y2 = s3, q
            y1 = y1 / 2
    co = [app(Pi, [z[0] - S[0], z[1] - S[1]]) for z in o]
    a = [eps * float(q[0]) / r0 for q in co]
    j0 = max(
        (j for j in range(jr) if 0.21 < a[j] < 0.95 and all(0 < a[i] < 1 for i in range(j + 1))),
        key=lambda j: min(a[j] - 0.2, 1 - a[j]),
    )
    # ---- the chain N_0, N_1, ..., N_n, B
    n = jr - j0 - 1
    tg = [np.array([float(P[0][0]), float(P[1][0])])]
    gr = []
    for j in range(j0, jr):
        q = np.array([[float(Ds[j][a_][b_]) for b_ in (0, 1)] for a_ in (0, 1)]) @ tg[-1]
        gr.append(np.linalg.norm(q))
        tg.append(q / gr[-1])
    ell = [None, min(6e-4, 0.85 * gr[0] * min(a[j0] - 0.2, 1 - a[j0]) * r0)]
    for i in range(1, n):
        ell.append(min(6e-4, ell[i] * gr[i] / 1.15))
    ell[n] = max(ell[n], 1.15 * r0 / (gr[n] * abs((Pfi @ tg[-1])[0])))
    for i in range(n - 1, 0, -1):
        ell[i] = max(ell[i], 1.12 * ell[i + 1] / gr[i])
    cen = (
        [[S[0] + eps * P[0][0] * rho * arb("0.6"), S[1] + eps * P[1][0] * rho * arb("0.6")]]
        + [o[j0 + i] for i in range(1, n + 1)]
        + [S]
    )
    fr = [[[P[0][0] * rho * arb("0.4"), P[0][1] * k * rho], [P[1][0] * rho * arb("0.4"), P[1][1] * k * rho]]]
    gam = arb("0.4")
    K = 64
    rows = []
    for i in range(0, n + 1):
        A = fr[i]
        if i < n:
            t = [arb(float(q)) for q in tg[i + 1]]
            el = arb(ell[i + 1])
            B0 = [[t[0] * el, -t[1] * el], [t[1] * el, t[0] * el]]
        else:
            B0 = [[P[0][0] * rho, P[0][1] * rho], [P[1][0] * rho, P[1][1] * rho]]

        def image(Bi, u, hu):  # image of the piece |u' - u| <= hu, |s'| <= 1 of N_i in the frame of the next set
            res, e = piece([cen[i][0] + A[0][0] * u, cen[i][1] + A[1][0] * u], A, [hu, arb(1)])
            Q = deriv(res, Bi, A, A, [hu, arb(1)], e)
            X = deriv(res, Bi, E, A, [hu, arb(1)], e)
            y = app(Bi, [res[0][0] - cen[i + 1][0], res[0][1] - cen[i + 1][1]])
            return [
                y[a_] + Q[a_][0] * ONE * hu + Q[a_][1] * ONE + X[a_][0] * ONE * e[0] + X[a_][1] * ONE * e[1]
                for a_ in (0, 1)
            ], Q

        Bi = inv(B0)
        hu = arb(1) / K
        img = [image(Bi, -1 + (2 * p + 1) * hu, hu) for p in range(K)]
        inside = [q for q, _ in img if not (q[0] > 1 or q[0] < -1)]
        need(len(inside) > 0, "no image")
        th = max((mag(q[1]) for q in inside), key=float)
        dd = arb(float(th) * 1.25) if i < n else arb(1)
        smax = th / dd
        need(all(mag(q[1]) < dd for q in inside), "C2")
        if i < n:
            fr.append([[B0[0][0], B0[0][1] * dd], [B0[1][0], B0[1][1] * dd]])
        ends = [image(Bi, arb(sg), Z)[0][0] for sg in (-1, 1)]
        need((ends[0] < -1 and ends[1] > 1) or (ends[0] > 1 and ends[1] < -1), "C1")
        need(all(low(q[0][0]) > mag(q[0][1]) * gam for _, q in img), "cone")
        sl = [mag((mag(q[1][0]) + mag(q[1][1]) * gam) / dd / (low(q[0][0]) - mag(q[0][1]) * gam)) for _, q in img]
        slope = max(sl, key=float)
        gam = arb(float(slope) * (1.05 if i < n else 1.0001))
        need(all(q < gam for q in sl), "slope")
        rows.append((float(ends[0]), float(ends[1]), float(mag(smax)), float(mag(slope))))
    y = app(inv(fr[1]), [S[0] - cen[1][0], S[1] - cen[1][1]])
    need(y[0] > 1 or y[0] < -1, "S1 in N_1")
    need(gam * k < 1, "transversality")
    print(
        "  beta = %s, kappa = %s: S1 = (%s, %s), closed form against the map %.0e; lambda_u = %s; lambda_* = %s"
        % (beta, kappa, dec(S[0], 9), dec(S[1], 9), err, dec(lu, 8), dec(ls, 3))
    )
    print(
        "     (H1) to (H3) on B: matrices within [[%s, %s], [%s, %s]]; |b| <= %.4f rho, |a| >= %.4f rho on the edges"
        % (
            H[0][0].str(5),
            H[0][1].str(3),
            H[1][0].str(3),
            H[1][1].str(4),
            float(bmax),
            min(float(q[1]) for q in edge),
        )
    )
    print(
        "     homoclinic orbit: side %+d, s_* = %s; sets N_0 to N_%d, back in B after %d iterates; smallest |u'| at the edges %.3f, largest |s'| %.3f; |u| of S1 in the frame of N_1 %.1e; last slope %.4f; %d boxes, %.1f s"
        % (
            eps,
            dec(s3, 10),
            n,
            jr - j0,
            min(min(abs(q[0]), abs(q[1])) for q in rows),
            max(q[2] for q in rows),
            abs(float(y[0])),
            float(gam),
            M.count,
            time.time() - t0,
        ),
        flush=True,
    )
    return dict(
        S=S,
        lu=lu,
        H=H,
        b=bmax,
        left=min((q[1] for q in edge if q[0] < 0), key=float),
        right=min((q[1] for q in edge if q[0] > 0), key=float),
        cen=cen[:-1],
        j0=j0,
        jr=jr,
        last=arb(rows[-1][2]),
        co=co,
    )


POINTS = [
    ("0.40", "2"),
    ("0.36", "2.2"),
    ("0.38", "2"),
    ("0.38", "2.1"),
    ("0.38", "2.2"),
    ("0.39", "2"),
    ("0.39", "2.1"),
    ("0.41", "2"),
    ("0.42", "2"),
    ("0.44", "1.8"),
    ("0.44", "2"),
]


TAB9 = {
    ("0.36", "2.2"): ("0.46314988", "0.87622032", "2.581621"),
    ("0.38", "2"): ("0.37246841", "0.79354722", "3.438129"),
    ("0.38", "2.1"): ("0.40210819", "0.82537821", "2.820818"),
    ("0.38", "2.2"): ("0.43174798", "0.85720920", "2.227859"),
    ("0.39", "2"): ("0.35800417", "0.78433398", "3.247753"),
    ("0.39", "2.1"): ("0.38701611", "0.81616497", "2.631660"),
    ("0.40", "2"): ("0.34352606", "0.77531950", "3.047328"),
    ("0.41", "2"): ("0.32901819", "0.76650695", "2.835577"),
    ("0.42", "2"): ("0.31446305", "0.75789976", "2.610642"),
    ("0.44", "1.8"): ("0.23371052", "0.67765453", "3.449224"),
    ("0.44", "2"): ("0.28513137", "0.74131651", "2.107127"),
}


def digits(x, d, unit=1):
    """the enclosure x lies within one unit (or a half) of the last printed digit of d"""
    return abs(x - arb(d)) <= arb(unit) * arb(10) ** (-len(d.split(".")[1]))


def within(x, a, b):
    return x >= arb(a) and x <= arb(b)


def reference():
    """Propositions L.5 and L.6: the vectors, the box and the orbit of the paper"""
    r = hom(
        "0.40",
        "2",
        given=dict(
            eu=(0.79665101227305635, 0.60443954589711846),
            es=(0.42150486203375798, 0.90682614170628251),
            ls="2.5",
            start=(22, -1, 3.0420e-8, 3.0424e-8),
        ),
    )
    H, S, lu = r["H"], r["S"], r["lu"]
    need(
        digits(S[0], "0.343526059342073371030615820942") and digits(S[1], "0.775319501010618814900840913014"),
        "L.5 (a), point",
    )
    need(digits(lu, "3.047327584538") and digits(1 / lu, "0.328156383670"), "L.5 (a), multipliers")
    M = [("3.04022", "3.05438"), ("-0.00209081", "0.00205786"), ("-0.00726490", "0.00739835"), ("0.32730", "0.32903")]
    h = [H[0][0], H[0][1], H[1][0], H[1][1]]
    need(all(within(x, *q) for x, q in zip(h, M)), "L.5 (b), matrices")
    I = [arb(a).union(arb(b)) for a, b in M]
    p = I[1] * I[2]
    det = arb(M[0][0]) * arb(M[3][0]) - mag(p)  # smallest determinant of the matrices
    J = [
        1 / (I[0] - p / I[3]),
        (-arb(M[1][1]) / det).union(-arb(M[1][0]) / det),
        (-arb(M[2][1]) / det).union(-arb(M[2][0]) / det),
        1 / (I[3] - p / I[0]),
    ]
    need(
        all(
            within(x, *q)
            for x, q in zip(
                J,
                [
                    ("0.325672", "0.330672"),
                    ("-0.00206813", "0.00210124"),
                    ("-0.00743526", "0.00730115"),
                    ("3.02510", "3.06962"),
                ],
            )
        )
        and det > arb("0.99"),
        "L.5 (b), inverses",
    )
    need(r["b"] <= arb("0.332122") and r["left"] >= arb("3.049297") and r["right"] >= arb("3.042906"), "L.5 (c)")
    need(r["last"] <= arb("0.342") and (r["j0"], r["jr"], len(r["cen"])) == (9, 22, 13), "L.6")
    T8 = [
        (0.3430481, 0.7749568),
        (0.3418515, 0.7740499),
        (0.3384176, 0.7714524),
        (0.3279097, 0.7635514),
        (0.2955697, 0.7396501),
        (0.1965061, 0.6695078),
        (-0.0466363, 0.5052146),
        (0.2365571, 0.5714195),
        (0.3073065, 0.6974625),
        (0.3313094, 0.7489541),
        (0.3394751, 0.7665942),
        (0.3421885, 0.7724462),
        (0.3430755, 0.7743674),
    ]
    dev = [max(abs(float(c[0]) - t[0]), abs(float(c[1]) - t[1])) for c, t in zip(r["cen"], T8)]
    need(max(dev[:8]) < 3e-7 and max(dev) < 1.3e-5, "Table 23")
    print(
        "     Proposition L.5: all printed numbers and intervals confirmed; Proposition L.6: |b(zeta)| <= %.5f rho; the centres differ from those of Table 23 by at most %.0e (j <= 7) and %.0e (j >= 8)"
        % (float(r["last"]), max(dev[:8]), max(dev))
    )


def periodic(M, z, m, R):
    """Krawczyk test for Phi^m - id on the box of radius R around a point close to z: centre, radii of the enclosure of the only zero
    in the box, enclosures of the orbit of the box and of D Phi^m on it"""
    I2 = [[arb(1), arb(0)], [arb(0), arb(1)]]
    c = [arb(z[0]), arb(z[1])]
    O = [arb(0), arb(0)]
    for _ in range(5):  # Newton's method in 200 bits with the derivative at the point
        c = [mid(c[0]), mid(c[1])]
        q = c
        J = I2
        for _ in range(m):
            im, D, _ = M.ev([mid(q[0]), mid(q[1])], O)
            q = im
            J = mul(D, J)
        G = inv([[J[0][0] - 1, J[0][1]], [J[1][0], J[1][1] - 1]])
        d = app(G, [q[0] - c[0], q[1] - c[1]])
        c = [c[0] - d[0], c[1] - d[1]]
    c = [mid(c[0]), mid(c[1])]
    Y = [[mid(G[i][j]) for j in (0, 1)] for i in (0, 1)]
    J = I2
    pts = [[c[0] + ONE * R, c[1] + ONE * R]]
    ctr = c
    er = O
    for _ in range(m):
        w = [mag(J[i][0]) * R + mag(J[i][1]) * R + er[i] for i in (0, 1)]
        res = M.ev(ctr, w)
        im = res[0]
        D = deriv(res, I2, I2, I2, O, w)
        e2 = app([[ONE * mag(D[i][j]) for j in (0, 1)] for i in (0, 1)], er)
        J = mul(D, J)
        n = [mid(im[0]), mid(im[1])]
        er = [mag(e2[0]) + mag(im[0] - n[0]), mag(e2[1]) + mag(im[1] - n[1])]
        ctr = n
        pts.append([n[i] + ONE * (mag(J[i][0]) * R + mag(J[i][1]) * R + er[i]) for i in (0, 1)])
    F0 = [ctr[0] - c[0] + ONE * er[0], ctr[1] - c[1] + ONE * er[1]]
    I = [
        [1 - Y[0][0] * (J[0][0] - 1) - Y[0][1] * J[1][0], -Y[0][0] * J[0][1] - Y[0][1] * (J[1][1] - 1)],
        [-Y[1][0] * (J[0][0] - 1) - Y[1][1] * J[1][0], 1 - Y[1][0] * J[0][1] - Y[1][1] * (J[1][1] - 1)],
    ]
    d = app(Y, F0)
    e = app(I, [ONE * R, ONE * R])
    K = [mag(-d[0] + e[0]), mag(-d[1] + e[1])]
    need(K[0] < R and K[1] < R, "Krawczyk")
    return c, K, pts, J


PR7 = {
    "z_e": (
        (("0.082555859139701", "0.082555859141301"), ("0.52592339775774", "0.52592339775816")),
        ("1.99397450", "1.99406737"),
        "A",
        "0.024",
    ),
    "z_h": (
        (("0.066912833517017", "0.066912833517532"), ("0.52414247334397", "0.52414247334405")),
        ("2.00516410", "2.00525117"),
        "A",
        "0.038",
    ),
    "z_e'": (
        (("0.55521346584362", "0.55521346584524"), ("1.0826121760801", "1.0826121760832")),
        ("1.99392187", "1.99412001"),
        "A'",
        "0.016",
    ),
}


def seven():
    """Krawczyk test for Phi^7(z) = z on boxes of radius 1e-10 around the printed points"""
    M = Map("0.4", "2")
    Z = {
        "z_e": ("0.0825558591405", "0.5259233977579"),
        "z_h": ("0.0669128335172", "0.524142473344"),
        "z_e'": ("0.555213465844", "1.0826121760817"),
    }
    orb = {}
    fix = {}
    for nm, z in (("A", ("0.1002798898", "0.5419433067")), ("A'", Z["z_e'"])):
        c, K, _, J = periodic(M, z, 1, arb("1e-8"))
        c, K, _, J = periodic(M, c, 1, 2 * max(K, key=float))
        need(abs(J[0][0] + J[1][1]) < 2, "elliptic")
        fix[nm] = [c[i] + ONE * K[i] for i in (0, 1)]
    need(digits(fix["A"][0], "0.10027988984419672") and digits(fix["A"][1], "0.54194330676645946"), "A")
    print("  fixed points A = (%s, %s), A' = (%s, %s)" % tuple(dec(q, 12) for q in fix["A"] + fix["A'"]))
    for nm, z in Z.items():
        c, K, pts, J = periodic(M, z, 7, arb("1e-10"))
        t = J[0][0] + J[1][1]
        bx, tb, fp, dist = PR7[nm]
        need(not (pts[1][0].overlaps(pts[0][0]) and pts[1][1].overlaps(pts[0][1])), "fixed point")
        need(abs(t) < 2 if nm != "z_h" else t > 2, "type")
        orb[nm] = pts[:7]
        need(all(within(c[i] + ONE * K[i], *bx[i]) for i in (0, 1)), "printed box")
        r = max(K, key=float)
        t = periodic(M, c, 7, 2 * r)[3]
        t = t[0][0] + t[1][1]
        need(within(t, *tb), "printed trace")
        q = ((c[0] + ONE * K[0] - fix[fp][0]) ** 2 + (c[1] + ONE * K[1] - fix[fp][1]) ** 2).sqrt()
        need(digits(q, dist, 0.5), "printed distance")
        print(
            "  %-4s one zero of Phi^7 - id in the box of radius 1e-10 about (%s, %s); it lies within %.1e of the centre; trace of D Phi^7 in %s; not a fixed point; distance %s from %s; the printed numbers agree"
            % (nm, dec(c[0], 14), dec(c[1], 14), float(r), t.str(9), dec(q, 4), fp)
        )
    need(all(not (p[0].overlaps(q[0]) and p[1].overlaps(q[1])) for p in orb["z_e"] for q in orb["z_e'"]), "disjoint")
    print("  the orbits of z_e and z_e' are disjoint (49 pairs of boxes)")


def stick():
    """fixed point, periodic orbit and absence of period three for the stick map, with the certified evaluation of cap_entropy.py"""
    import cap_entropy as ce
    from flint import arb_series

    data = [
        (
            "0.4",
            "2",
            "-0.7640",
            "-0.4379",
            "-0.684323137518",
            5,
            ("-0.755883385559", "-0.659669548324"),
            "-0.7639777",
            "-0.4379226",
            "-2.014437",
        ),
        (
            "0.38",
            "2",
            "-0.886071",
            "-0.513632",
            "-0.800412544544",
            3,
            ("-0.878017161289",),
            "-0.8860647",
            "-0.5136358",
            "-2.165838",
        ),
        (
            "0.39",
            "2",
            "-0.821159",
            "-0.488277",
            "-0.741250290443",
            3,
            ("-0.821144494362",),
            "-0.8211549",
            "-0.4882806",
            "-2.062065",
        ),
        (
            "0.4",
            "2",
            "-0.763929",
            "-0.438241",
            "-0.684323137518",
            5,
            ("-0.759164093578",),
            "-0.7639250",
            "-0.4382449",
            "-2.014437",
        ),
        (
            "0.41",
            "2",
            "-0.714274",
            "-0.366859",
            "-0.629747969286",
            7,
            ("-0.711339936272",),
            "-0.7142695",
            "-0.3668629",
            "-2.018301",
        ),
        (
            "0.38",
            "2.1",
            "-0.844098",
            "-0.364473",
            "-0.732563990108",
            3,
            ("-0.844037097528",),
            "-0.8440938",
            "-0.3644785",
            "-2.171505",
        ),
        (
            "0.39",
            "2.1",
            "-0.785754",
            "-0.325336",
            "-0.676031715852",
            5,
            ("-0.778207399300",),
            "-0.7857489",
            "-0.3253410",
            "-2.111754",
        ),
    ]
    for be, ka, l, r, p, n, ys, gl, gr, dq in data:
        ctx.prec = 300
        ctx.cap = 3
        S = ce.Stick(be, ka)
        t0 = time.time()

        def G(x):  # value and derivative on a ball
            ctx.cap = 3
            q = S.gamma(arb_series([x, 1], 3), rad=arb(x.rad()) * 8 + arb(2) ** -200)[0]
            return q[0], q[1]

        def P(x):  # value at a point (thin ball)
            return S.gamma(arb_series([x, 1], 3))[0][0]

        L, R = arb(l), arb(r)
        # the fixed point: interval Newton test for Gamma - id
        m = arb(p)
        m = mid(m)
        for _ in range(6):
            v, d = G(m)
            m = mid(m - (v - m) / (d - 1))
        U = m + ONE * arb("1e-12")
        v, _ = G(m)
        _, dp = G(U)
        N = m - (v - m) / (dp - 1)
        need(
            U.contains_interior(N) and abs(N - arb(p)) < arb("1e-12") and abs(dp - arb(dq)) < arb("1e-6"),
            "fixed point",
        )
        # it is the only one, and Gamma maps I into its interior: on every interval J of a cover Gamma(J) lies in the printed interval and
        # either Gamma(J) does not meet J or Gamma' < 1 on J; the intervals of the second kind that are not of the first kind lie in a
        # connected union of intervals on which Gamma' < 1, so that Gamma - id has one zero there
        todo = [(L, R)]
        cov = []
        gl, gr = arb(gl), arb(gr)
        need(gl > L and gr < R, "interior")
        ts = None
        while todo:
            a, b = todo.pop()
            x = (a + b) / 2
            J = mid(x) + ONE * mag(b - x) * arb("1.0000001")
            v = None
            try:
                ctx.cap = 3
                q, ev = S.gamma(arb_series([J, 1], 3), rad=arb(J.rad()) * 8 + arb(2) ** -200)
                v, d = q[0], q[1]
            except ValueError:
                pass
            if (
                v is not None
                and v >= gl
                and v <= gr
                and (v < J or v > J or d < 1)
                and (len(ys) == 1 or within(ev[4], "7.6516", "8.0453"))
            ):
                cov.append((float(a), bool(v < J or v > J), bool(d < 1)))
                ts = ev[4] if ts is None else ts.union(ev[4])
                continue
            need(float(b - a) > 1e-9, "cover")
            todo += [(a, x), (x, b)]
        cov.sort()
        cnt = len(cov)
        q = [i for i, c in enumerate(cov) if not c[1]]
        need(len(q) > 0 and all(c[2] for c in cov[q[0] : q[-1] + 1]), "uniqueness of the fixed point")
        # periodic orbit of period n through a point close to y: change of the sign of Gamma^n - id
        out = []
        for y in ys:
            e = arb("1e-9")
            sg = []
            for x in (arb(y) - e, arb(y) + e):
                q = x
                for _ in range(n):
                    q = P(q)
                sg.append(q - x)
            need((sg[0] < 0 and sg[1] > 0) or (sg[0] > 0 and sg[1] < 0), "sign")
            v, _ = G(arb(y) + ONE * e)
            need(not v.overlaps(arb(y) + ONE * e), "period one")
            out.append("%s: Gamma^%d - id = %s, %s at y -+ 1e-9" % (y, n, sg[0].str(4), sg[1].str(4)))
        print(
            "  beta = %s, kappa = %s, I = [%s, %s]: Gamma(I) in [%s, %s] and one fixed point in I (%d intervals): p_* = %s, Gamma'(p_*) = %s"
            % (be, ka, l, r, dec(gl, 7), dec(gr, 7), cnt, dec(N, 14), dec(dp, 8))
        )
        if len(ys) == 2:  # Theorem 12.4: the numbers of (a), (b), (c), and the two orbits are different
            need(within(ts, "7.6516", "8.0453"), "time of the stick")
            need(
                within(N, "-0.684323137518015", "-0.684323137518014") and within(dp, "-2.0144368", "-2.0144367"),
                "10.4 (b)",
            )
            o = []
            for y in ys:
                q = arb(y) + ONE * arb("1e-9")
                o.append([q])
                for _ in range(n - 1):
                    q = G(q)[0]
                    o[-1].append(q)
            need(
                all(
                    abs(u - arb(w)) <= arb("1e-6")
                    for u, w in zip(
                        o[0], ("-0.755883386", "-0.470513336", "-0.671359746", "-0.708158312", "-0.628506866")
                    )
                ),
                "points of the first orbit",
            )
            gap = min((arb(abs(u - w).abs_lower()) for u in o[0] for w in o[1]), key=float)
            need(gap > arb("3e-3"), "two orbits")
            print(
                "     the sticks begin at times in [%.4f, %.4f]; the first orbit lies within 1e-6 of the printed points; the two orbits are at least %.4f apart"
                % (float(ts.lower()), float(ts.upper()), float(gap))
            )
        for q in out:
            print("     orbit of minimal period %d through a point within 1e-9 of %s" % (n, q))
        print("     %.1f s" % (time.time() - t0), flush=True)
    ctx.prec = 200


if __name__ == "__main__":
    parts = sys.argv[1:] or ["hom", "seven", "stick", "twist"]
    kam = os.environ.get("KAM", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kam"))
    sys.path.insert(0, kam)
    if "hom" in parts:
        print(
            "Theorem 14.1 with the box and the orbit of Propositions L.5 and L.6: ball arithmetic with %d bits, B of half-side 1e-3, k = 1/50"
            % ctx.prec
        )
        reference()
        print("Theorem 14.1 and Theorem O.1 (a) with boxes and orbits of this program")
        for q in POINTS:
            r = hom(*q)
            d = TAB9[q]
            need(
                digits(r["S"][0], d[0], 0.5000001)
                and digits(r["S"][1], d[1], 0.5000001)
                and digits(r["lu"], d[2], 0.5000001),
                "Table 24",
            )
        print("  the fixed points and the multipliers printed in Table 24 agree with the enclosures")
    if "seven" in parts:
        print("Proposition O.4")
        seven()
    if "stick" in parts:
        print("Theorem 12.4 and Theorem O.2 (the program certifies the sequence of events on every interval)")
        stick()
    if "twist" in parts:
        import a39_twist

        a39_twist.main()
    print("all checks passed")
