"""Closed forms of the paper, written again from the statements of the theorems (scaled variables F = omega = 1)."""

import numpy as np
from numpy import pi, sin, cos, arcsin, arccos, sqrt
from scipy.optimize import brentq
from scipy.integrate import quad

TP = 2 * pi


def C(b):
    return sqrt(np.maximum(0, 1 - pi**2 * b**2 / 4))


BS = 1 / sqrt(1 + pi**2 / 4)  # beta_s


def kpf(b):
    return (pi**2 - 4) / 2 * C(b)


def k1(b):
    return pi * sqrt(1 - b * b) + pi * b * (arcsin(b) - arcsin(np.minimum(1, pi * b / 2))) - 2 * C(b)


def k2(b):
    b = np.asarray(b, float)
    s = np.minimum(1, pi * b / 2)
    br = sqrt(1 - b * b) - pi * b / 2 + b * (arcsin(s) - arccos(b))
    return 2 * C(b) + np.where(b > BS, pi * br, 0)


def bpf(k):
    return 2 / pi * sqrt(1 - (2 * k / (pi**2 - 4)) ** 2)


# symmetric motions: (phase of the right impact, speed after it)
def S1(b, k):
    return arcsin(pi * b / 2), (k + 2 * C(b)) / pi


def S2(b, k):
    return pi - arcsin(pi * b / 2), (k - 2 * C(b)) / pi


def trS_sigma(b, k, j):
    c = C(b) if j == 1 else -C(b)
    return 2 - 2 * pi**2 * c / (k + 2 * c)


def trS(b, k, j):
    return trS_sigma(b, k, j) ** 2 - 2


# asymmetric pair
def K(r):
    r = np.asarray(r, float)
    q = np.where(np.abs(r) < 1e-8, 1 - r * r / 6, sin(r) / np.where(r == 0, 1, r))
    return pi**2 / 2 * q - 2 * cos(r) - 2 * r * sin(r)


def kA(b, r):
    s = pi * b / (2 * cos(r))
    return sqrt(1 - s * s) * K(r)


def rho(b, k):
    rm = arccos(pi * b / 2)
    return brentq(lambda r: kA(b, r) - k, 1e-12, rm - 1e-13, xtol=1e-15, rtol=8.9e-16)


def asym(b, r):
    """phase of the right impact, length of the flight to the left wall, speeds after the right and the left impact"""
    psi = arcsin(pi * b / (2 * cos(r)))
    Wh = pi * cos(psi) * sin(r) / (2 * r)
    return psi - r, pi + 2 * r, Wh + b * r, Wh - b * r


def A(b, k):
    return asym(b, -rho(b, k))


def Ap(b, k):
    return asym(b, rho(b, k))


def trA(b, r):
    ph, d, W, WL = asym(b, r)
    aR, aL = 2 * cos(ph) / W, -2 * cos(ph + d) / WL
    return 2 - 2 * pi * (aL + aR) + aL * aR * d * (2 * pi - d)


def mspeed(b, r):
    psi = arcsin(pi * b / (2 * cos(r)))
    return cos(psi) * sin(r) * (pi / (2 * r) - 1) - sqrt(1 - b * b) + b * (psi - arcsin(b))


BX = brentq(lambda b: kpf(b) - k1(b), 0.5, 0.63, xtol=1e-15)  # beta_x


def rend(b):
    f = lambda r: mspeed(b, r)
    return brentq(f, 1e-9, arccos(pi * b / 2) - 1e-12, xtol=1e-15)


def kend(b):
    return kA(b, rend(b)) if b > 0 else 4 * pi / 3 - sqrt(3)


def kpd(b):
    """gap of the period doubling, or None"""
    r1 = rend(b)
    if trA(b, r1) > -2:
        return None
    r = brentq(lambda r: trA(b, r) + 2, 1e-6, r1, xtol=1e-15)
    return kA(b, r)


def flightpos(phi, W, t, h, b, s):
    """position and velocity at the time t of the flight that leaves the wall -s*h at the phase phi with the speed W in the direction s"""
    u = t - phi
    return (
        -s * h + (s * W - sin(phi)) * u - cos(t) + cos(phi) - s * b * u * u / 2,
        s * W + sin(t) - sin(phi) - s * b * u,
    )


def state0(b, k, ph, d, W, WL):
    """state at t = 0 (mod 2 pi) of a motion with one impact on each wall per period (right impact at the phase ph)"""
    h = k / 2
    ph = ph % TP
    pl = ph + d
    if pl > TP:
        x, v = flightpos(ph, W, TP, h, b, -1)  # still on the way to the left wall at 2 pi
    else:
        x, v = flightpos(pl, WL, TP, h, b, 1)
    return np.array([x, v])


def zS1(b, k):
    ph, W = S1(b, k)
    return state0(b, k, ph, pi, W, W)


def zS2(b, k):
    ph, W = S2(b, k)
    return state0(b, k, ph, pi, W, W)


def zA(b, k):
    return state0(b, k, *A(b, k))


def zAp(b, k):
    return state0(b, k, *Ap(b, k))


# sliding family
def rhos(b):
    return ((C(b) - b) / (C(b) + b)) ** 2


def vslide(b):
    return b * (pi / 2 - arcsin(pi * b / 2))


def slide_shift(b):
    """x(0) - centre of the oscillation"""
    p1 = arcsin(pi * b / 2)
    w = lambda s: sin(s) + sin(p1) - b * (s + p1)
    return -C(b) + quad(w, -p1, 0, epsabs=1e-14)[0]


# pendulum
def Iwell(bb):
    ph = arcsin(bb)
    f = lambda p: cos(ph) + bb * ph - cos(p) - bb * p
    # the second root: f>0 after ph (hilltop), find where it returns to zero
    ps = np.linspace(ph + 1e-3, ph + TP, 4000)
    v = f(ps)
    i = np.where((v[:-1] > 0) & (v[1:] <= 0))[0][0]
    pt = brentq(f, ps[i], ps[i + 1], xtol=1e-15)
    m = (ph + pt) / 2
    g = lambda q: sqrt(max(0, f(m + (pt - ph) / 2 * sin(q)))) * (pt - ph) / 2 * cos(q)
    return quad(g, -pi / 2, pi / 2, epsabs=1e-13, limit=400)[0], pt


def area(b, k):
    return 4 / pi**2 * k**1.5 * Iwell(pi * b / 2)[0]
