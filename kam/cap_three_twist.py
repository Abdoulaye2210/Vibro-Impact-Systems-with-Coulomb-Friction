"""Computer-assisted proof that the symmetric motion z3 with three crossings of the gap per half period
(Proposition 6.4) is an elliptic periodic motion with twist (Proposition 8.9): at (beta, kappa) = (0.005, 0.8) the
half-period map sigma has a fixed point z3 in a box of width 2e-12, its motion has three impacts in (0, pi) and no
velocity zero, and the first Birkhoff coefficient of sigma at z3 is not zero.

Units F = omega = 1, f = 0.005, walls at -0.4 and 0.4.  Ball arithmetic of python-flint, 300 bits, module balljet.
sigma(x, v) = -(state at the time pi of the motion that starts from (x, v) at the time 0), Section 6.
The fixed point is proved to exist and to be unique in the box by the interval Newton method for sigma - id, whose
derivative is the linear part of the jets.

Run:  python3 cap_three_twist.py > ../logs/cap_three_twist.log
"""

from flint import arb, fmpq
from balljet import *

PI = arb.pi()
f = arb("0.005")
H = arb("0.4")


class _B:  # elementary functions for plain balls
    sin = staticmethod(lambda x: x.sin())
    cos = staticmethod(lambda x: x.cos())


class _T:  # and for jets
    sin = staticmethod(jsin)
    cos = staticmethod(jcos)


def state(t, t0, x0, v0, s, E):
    """position and velocity at the time t on a flight with velocity of sign s that starts from (x0, v0) at t0"""
    h = t - t0
    x = x0 + v0 * h - E.cos(t) + E.cos(t0) - h * E.sin(t0) - h * h * (s * f / 2)
    v = v0 + E.sin(t) - E.sin(t0) - h * (s * f)
    return x, v


def impact_time(t0, x0, v0, s, wall, guess, rad):
    """enclosure of the impact time in [guess - rad, guess + rad] for all data in the balls (interval Newton),
    and whether existence and uniqueness are proved"""
    T = arb(guess, rad)
    proved = False
    for _ in range(60):
        m = arb(T.mid())
        xm = state(m, t0, x0, v0, s, _B)[0]
        vT = state(T, t0, x0, v0, s, _B)[1]
        if vT.contains(0):
            raise ValueError("velocity not bounded away from zero")
        Y = m - (xm - wall) / vT
        if T.contains_interior(Y):
            proved = True
        Z = T.intersection(Y)
        if float(Z.rad()) > 0.999 * float(T.rad()):
            return Z, proved
        T = Z
    return T, proved


def positive_speed(t0, x0, v0, s, t1, nmax=4096):
    """rigorous lower bound of s*v on [t0, t1] (hull of the balls) by subdivision"""
    a = lo(t0)
    b = hi(t1)
    n = 32
    while n <= nmax:
        m = None
        for k in range(n):
            t = ball(a + (b - a) * k / n, a + (b - a) * (k + 1) / n)
            v = lo(state(t, t0, x0, v0, s, _B)[1] * s)
            m = v if m is None else m.min(v)
        if m > 0:
            return m
        n *= 4
    return m


def sigma_jet(X, V, times):
    """jets of sigma - (base point) in the coordinates (x, v) at the balls X, V; times: enclosures of the impacts"""
    x0 = Jet.var(0, X)
    v0 = Jet.var(1, V)
    t = Jet.const(0)
    x = x0
    v = v0
    s = 1
    for T in times:
        wall = H * s
        F = lambda q, t=t, x=x, v=v, s=s, wall=wall: state(q, t, x, v, s, _T)[0] - wall
        D = lambda q, t=t, x=x, v=v, s=s: state(q, t, x, v, s, _T)[1]
        t1 = implicit_time(F, D, T)
        v1 = -D(t1)
        t, x, v, s = t1, Jet.const(wall), v1, -s
    xe, ve = state(Jet.const(PI), t, x, v, s, _T)
    return [-xe - X, -ve - V]


def certify(X, V, verbose=True):
    """impact times of all motions from the box and positivity of the speed on the four flights; with positive speed
    the position is monotone on a flight, so that the enclosed zero of (position - wall) is the first impact"""
    guess = ("0.11593", "1.02005", "2.30208")
    t, x, v, s = arb(0), X, V, 1
    times = []
    ok = True
    mins = []
    for g in guess:
        T, proved = impact_time(t, x, v, s, H * s, arb(g), 1e-4)
        m = positive_speed(t, x, v, s, T)
        ok = ok and proved and m > 0
        mins.append(m)
        ve = state(T, t, x, v, s, _B)[1]
        times.append(T)
        t, x, v, s = T, H * s, -ve, -s
    m = positive_speed(t, x, v, s, PI)
    mins.append(m)
    ok = ok and m > 0
    xe = state(PI, t, x, v, s, _B)[0]
    ok = ok and (xe * s < H)  # the particle has not reached the next wall at the time pi
    if verbose:
        print("  impacts at %s; proved: %s" % (", ".join(dec(T, 14) for T in times), ok))
        print("  speed on the four flights >= %s" % ", ".join(down(q, 5) for q in mins))
    return times, ok


if __name__ == "__main__":
    print("ball arithmetic with %d bits; Taylor degree %d" % (ctx.prec, Jet.N))
    # floating-point approximation of the fixed point, refined by Newton's method in high precision
    X = arb("0.2569718048135")
    V = arb("1.176138184335")
    for _ in range(8):
        X = arb(X.mid())
        V = arb(V.mid())
        times, ok = certify(X, V, verbose=False)
        G = sigma_jet(X, V, times)
        a = G[0][(1, 0)] - 1
        b = G[0][(0, 1)]
        c = G[1][(1, 0)]
        d = G[1][(0, 1)] - 1
        e1, e2 = G[0].a0(), G[1].a0()
        det = a * d - b * c
        X = X - (d * e1 - b * e2) / det
        V = V - (a * e2 - c * e1) / det
    xm = arb(X.mid())
    vm = arb(V.mid())
    print("approximate fixed point: x = %s, v = %s" % (dec(xm, 30), dec(vm, 30)))
    # interval Newton on a box of radius 1e-12, and then on the image box
    BX = xm + arb(0, 1e-12)
    BV = vm + arb(0, 1e-12)
    print("box of radius 1e-12 around it:")
    times, ok = certify(BX, BV)
    G = sigma_jet(BX, BV, times)
    tm, okm = certify(xm, vm, verbose=False)
    G0 = sigma_jet(xm, vm, tm)
    a = G[0][(1, 0)] - 1
    b = G[0][(0, 1)]
    c = G[1][(1, 0)]
    d = G[1][(0, 1)] - 1
    det = a * d - b * c
    NX = xm - (d * G0[0].a0() - b * G0[1].a0()) / det
    NV = vm - (a * G0[1].a0() - c * G0[0].a0()) / det
    exists = BX.contains_interior(NX) and BV.contains_interior(NV) and ok
    print("  Newton image: x in %s, v in %s" % (dec(NX, 25), dec(NV, 25)))
    print("  sigma has exactly one fixed point z3 in the box: %s" % exists)
    # jets on the Newton image, which contains z3
    times, ok = certify(NX, NV, verbose=False)
    G = sigma_jet(NX, NV, times)
    r = birkhoff5(G)
    print("half-period map sigma at z3:")
    report("z3", r)
    print(
        "  trace of D sigma(z3) in %s, theta/(2 pi) in %s" % (dec(2 * r["cos"], 14), dec(r["theta"] / (2 * PI), 12))
    )
    print(
        "  |lambda^3 - 1| >= %s, |lambda^4 - 1| >= %s, b1 != 0: %s"
        % (down(r["nonres"][3], 5), down(r["nonres"][4], 5), not r["b1"].contains(0))
    )
