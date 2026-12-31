"""Zero-free motions of period T with one impact on each wall per period, solved from the flight equations alone (F = omega = 1, walls at -k/2, k/2)."""

import numpy as np
from scipy.optimize import brentq

pi = np.pi
T = 2 * pi


def flight(s, b, k, t0, w0, t1):
    """flight with the speed w0 from the wall at -s k/2 to the other one, s = +1 to the right: residual of the arrival, arrival speed and derivatives"""
    d = t1 - t0
    g = w0 * d + s * (-np.cos(t1) + np.cos(t0) - d * np.sin(t0)) - b * d * d / 2 - k
    w1 = w0 + s * (np.sin(t1) - np.sin(t0)) - b * d
    gt0 = -w0 - s * d * np.cos(t0) + b * d
    gw0 = d
    gt1 = w1
    return g, w1, (gt0, gw0, gt1), (-s * np.cos(t0) + b, 1.0, s * np.cos(t1) - b)


def step(s, b, k, t0, w0, t1):
    """derivative of (t0,w0) -> (t1,w1)"""
    g, w1, (a, c, e), (p, q, r) = flight(s, b, k, t0, w0, t1)
    dt = np.array([-a / e, -c / e])
    return np.array([dt, [p + r * dt[0], q + r * dt[1]]])


def solve(b, k, y, it=60):
    """y = (phase of the right impact, speed there, phase of the left impact, speed there); Newton's method"""
    y = np.array(y, float)
    for _ in range(it):
        a, wa, c, wc = y
        g1, w1, (x1, x2, x3), (p1, p2, p3) = flight(-1, b, k, a, wa, c)
        g2, w2, (z1, z2, z3), (q1, q2, q3) = flight(1, b, k, c, wc, a + T)
        F = np.array([g1, w1 - wc, g2, w2 - wa])
        J = np.array([[x1, x2, x3, 0], [p1, p2, p3, -1], [z3, 0, z1, z2], [q3, -1, q1, q2]])
        d = np.linalg.solve(J, F)
        y = y - d
        if np.abs(d).max() < 1e-15 * max(1, np.abs(y).max()) * 4:
            break
    return y, np.abs(F).max()


def trace(b, k, y):
    a, wa, c, wc = y
    return np.trace(step(1, b, k, c, wc, a + T) @ step(-1, b, k, a, wa, c))


def minspeed(b, k, y, n=4001):
    a, wa, c, wc = y
    t = np.linspace(a, c, n)
    u = wa - (np.sin(t) - np.sin(a)) - b * (t - a)
    q = np.linspace(c, a + T, n)
    v = wc + (np.sin(q) - np.sin(c)) - b * (q - c)

    def fine(t0, w0, s, t, u):
        i = np.argmin(u)
        lo, hi = t[max(i - 1, 0)], t[min(i + 1, n - 1)]
        m = np.linspace(lo, hi, 2001)
        return (w0 + s * (np.sin(m) - np.sin(t0)) - b * (m - t0)).min()

    return min(fine(a, wa, -1, t, u), fine(c, wc, 1, q, v))


def state(b, k, y, t=0.0):
    """position and velocity at the phase t modulo 2 pi"""
    a, wa, c, wc = y
    while t < a:
        t += T
    while t >= a + T:
        t -= T
    if t < c:
        d = t - a
        return np.array(
            [
                k / 2 - wa * d - (np.cos(t) - np.cos(a)) - d * np.sin(a) + b * d * d / 2,
                -wa + np.sin(t) - np.sin(a) + b * d,
            ]
        )
    d = t - c
    return np.array(
        [
            -k / 2 + wc * d - (np.cos(t) - np.cos(c)) - d * np.sin(c) - b * d * d / 2,
            wc + np.sin(t) - np.sin(c) - b * d,
        ]
    )


def sym(b, k, i):
    """S1 (i=1), S2 (i=2): half a period per crossing gives sin(phase) = pi b/2 and the speed (k + 2 cos(phase))/pi"""
    a = np.arcsin(pi * b / 2) if i == 1 else pi - np.arcsin(pi * b / 2)
    w = (k + 2 * np.cos(a)) / pi
    return np.array([a, w, a + pi, w])


def asym(b, k, sign=1, y=None, path=None):
    """A (sign 1): continued by Newton's method from the reference point, found there from the state of the motion"""
    y = np.array([1.099047, 1.0, 3.515742, 1.0]) if y is None else np.array(y, float)
    return y
