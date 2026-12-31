"""Largest friction beta_q(kappa) of the locked motions of type q=p/r for wide gaps, by Newton's method for the periodic orbits
of the reduced map with prescribed mean phase s (the friction is the unknown), in 30-digit arithmetic, and the exact limits from
resonance_constants.py.  Prints the table of the paper and the smallest speed on the motion with the largest friction.
"""

import mpmath as mp, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resonance_constants import constant, value, order

mp.mp.dps = 30


def orbit(p, r, kappa, s, x0=None):
    m = order(p, r)
    k = mp.mpf(kappa)
    al = mp.pi * p / r - mp.pi
    c, si = mp.cos, mp.sin

    def F(x):
        ph = x[:m]
        b = x[m]
        P = lambda i: ph[i % m] + (i // m) * m * al
        t = lambda i: P(i + 1) - P(i) + mp.pi
        o = [
            (k + c(P(i)) + c(P(i - 1))) / t(i - 1)
            + 2 * si(P(i))
            - b * t(i - 1) / 2
            - (k + c(P(i + 1)) + c(P(i))) / t(i)
            - b * t(i) / 2
            for i in range(m)
        ]
        return o + [sum(ph) / m - (s + al * (m - 1) / 2)]

    x = mp.matrix(x0 or [s + i * al for i in range(m)] + [mp.mpf(0)])
    for it in range(40):
        f = mp.matrix(F(list(x)))
        J = mp.matrix(m + 1, m + 1)
        h = mp.mpf(10) ** (-12)
        for j in range(m + 1):
            y = list(x)
            y[j] += h
            fj = F(y)
            for i in range(m + 1):
                J[i, j] = (fj[i] - f[i]) / h
        d = mp.lu_solve(J, f)
        x = x - d
        if mp.norm(d) < mp.mpf(10) ** (-22):
            break
    return x, m, al


def minspeed(x, m, al, k):
    ph = list(x[:m])
    b = x[m]
    P = lambda i: ph[i % m] + (i // m) * m * al
    mn = None
    for i in range(m):
        t = P(i + 1) - P(i) + mp.pi
        W = (k + mp.cos(P(i)) + mp.cos(P(i + 1))) / t - mp.sin(P(i)) + b * t / 2
        for j in range(400):
            s = t * j / 399
            u = W - mp.sin(P(i) + s) + mp.sin(P(i)) - b * s
            mn = u if mn is None else min(mn, u)
    return mn


def largest(p, r, kappa):
    m = order(p, r)
    f = lambda s: orbit(p, r, kappa, s)[0][m]
    n = 24
    S = [2 * mp.pi * j / (n * m) for j in range(n)]
    v = [f(s) for s in S]
    i = max(range(n), key=lambda j: v[j])
    w = 2 * mp.pi / (n * m)
    a, b = S[i] - w, S[i] + w
    g = (mp.sqrt(5) - 1) / 2
    x1 = b - g * (b - a)
    x2 = a + g * (b - a)
    f1, f2 = f(x1), f(x2)
    for _ in range(45):
        if f1 < f2:
            a, x1, f1 = x1, x2, f2
            x2 = a + g * (b - a)
            f2 = f(x2)
        else:
            b, x2, f2 = x2, x1, f1
            x1 = b - g * (b - a)
            f1 = f(x1)
    s = (a + b) / 2
    x, m, al = orbit(p, r, kappa, s)
    return x[m], minspeed(x, m, al, kappa), m


if __name__ == "__main__":
    for p, r in [(2, 1), (4, 1), (1, 3), (5, 3), (7, 3), (1, 2), (3, 2), (3, 5)]:
        out = []
        for K in (50, 100, 200, 400):
            b, u, m = largest(p, r, K)
            out.append("%s (%s)" % (mp.nstr(b * mp.mpf(K) ** (m - 1), 6), mp.nstr(u, 3)))
        m, top = constant(p, r)
        print("q=%d/%d m=%d" % (p, r, m), " ".join(out), "limit", mp.nstr(abs(value(p, r, top).real), 8), flush=True)
