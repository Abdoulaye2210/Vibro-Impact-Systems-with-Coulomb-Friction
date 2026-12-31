"""The reduced map g in floating point arithmetic (gmap.c) and the integrals of the tilted pendulum.
gmap.c is compiled when it is first used."""

import ctypes, os, subprocess
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))


def library(name, *flags):
    """compiles name.c into a shared library, if this has not been done, and loads it"""
    c, so = os.path.join(HERE, name + ".c"), os.path.join(HERE, name + ".so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(c):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", so, c, "-lm", *flags], check=True
        )
    return ctypes.CDLL(so)


def program(name, *args):
    """compiles name.cpp, if this has not been done, runs it and returns what it prints"""
    c, x = os.path.join(HERE, name + ".cpp"), os.path.join(HERE, name)
    if not os.path.exists(x) or os.path.getmtime(x) < os.path.getmtime(c):
        subprocess.run(["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-w", "-o", x, c], check=True)
    return subprocess.run([x, *[str(a) for a in args]], check=True, capture_output=True, text=True).stdout


L = library("gmap")
D = ctypes.c_double
L.grid.argtypes = [D, D, ctypes.c_int, D, D, ctypes.c_int, D, D, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
L.life.argtypes = [D] * 4 + [ctypes.c_long, ctypes.c_void_p]
L.life.restype = ctypes.c_long
L.gstep.argtypes = [ctypes.POINTER(D)] * 2 + [D] * 2 + [ctypes.POINTER(D)]
L.orbit.argtypes = [D] * 4 + [ctypes.c_long, ctypes.c_void_p]


def g(ph, W, b, k):
    """one flight: (1 if the velocity does not vanish, reduced phase, speed after the impact, duration)"""
    p, w, t = D(ph), D(W), D(0)
    ok = L.gstep(p, w, b, k, t)
    return ok, p.value, w.value, t.value


def orbit(ph, W, b, k, n):
    """n departures (phase, speed, duration of the flight) from the pair (ph, W)"""
    o = np.zeros(3 * n)
    L.orbit(ph, W, b, k, n, o.ctypes.data)
    return o.reshape(n, 3)


def life(ph, W, b, k, nmax):
    return L.life(ph, W, b, k, nmax, None)


def grid(ph0, dph, np_, E0, dE, ne, b, k, nmax):
    """numbers of flights without velocity zero (at most nmax) on a grid of the plane (phase, energy), and durations of the first flights"""
    out, th = np.zeros(np_ * ne, np.int64), np.zeros(np_ * ne)
    L.grid(ph0, dph, np_, E0, dE, ne, b, k, nmax, out.ctypes.data, th.ctypes.data)
    return out.reshape(ne, np_), th.reshape(ne, np_)


def _well(bb, fac):
    ph = np.arcsin(bb)
    F = lambda s: np.cos(ph) + bb * ph - np.cos(s) - bb * s
    x0 = np.pi - ph
    pt = brentq(F, x0, ph + 2 * np.pi + 1e-9)
    f = lambda s: np.sqrt(max(F(s), 0.0)) * fac(s)
    return (
        quad(f, ph, x0, epsabs=1e-13, epsrel=1e-12)[0]
        + quad(lambda t: 2 * t * f(pt - t * t), 0, np.sqrt(pt - x0), epsabs=1e-13, epsrel=1e-12)[0]
    )


def I(bb):
    """the integral I(b) of the well of the pendulum with the tilt b"""
    return 0.0 if bb >= 1 else _well(bb, lambda s: 1.0)


def meancos(bb):
    return _well(bb, lambda s: -np.cos(s)) / I(bb)


def c(k, b):
    """the constant c_k(beta) of the first correction"""
    return (12 - (k * np.pi) ** 2) / 12 * meancos(k * np.pi * b / 2)


def loop_area(b, k, N=400, d=1e-5):
    """area, in the plane (phase, energy), inside the loop that the unstable manifold of S2 forms around the well, and the distance at which the
    loop comes back to S2.  It is meaningful where the splitting of the manifolds is exponentially small.  The loop is a polygon through N points
    of a fundamental interval and their images; the error of the polygon is removed by extrapolation from N/2 and N points.
    """
    p2 = np.pi - np.arcsin(np.pi * b / 2)
    W2 = (k + 2 * np.cos(p2)) / np.pi
    h = 1e-5
    f = lambda p, w: np.array(g(p, w, b, k)[1:3])
    J = np.column_stack([(f(p2 + h, W2) - f(p2 - h, W2)) / (2 * h), (f(p2, W2 + h) - f(p2, W2 - h)) / (2 * h)])
    mu, V = np.linalg.eig(J)
    i = int(np.argmax(np.abs(mu)))
    lam, v = float(mu[i].real), V[:, i].real
    v = v / np.abs(v[0])
    v = v * (-1 if v[0] > 0 else 1)
    n = int(2.2 * np.log(1 / d) / np.log(lam)) + 60  # to smaller phases: into the well

    def once(N):
        O = np.array(
            [orbit(p2 + d * lam**s * v[0], W2 + d * lam**s * v[1], b, k, n)[:, :2] for s in np.arange(N) / N]
        )
        P = O.transpose(1, 0, 2).reshape(-1, 2)  # (step, start) in the order of the curve
        r = np.hypot(P[:, 0] - p2, (P[:, 1] - W2) / np.sqrt(k))
        q = r[::N]  # distance from S2 along the orbit of the first point
        j1 = next(j for j in range(1, n - 1) if q[j] > q[j - 1] and q[j + 1] < q[j])
        j2 = next(
            (j for j in range(j1 + 1, n - 1) if not q[j + 1] < q[j]), n - 2
        )  # far end of the loop; first return
        w = r[(j2 - 1) * N : (j2 + 1) * N]
        e = (j2 - 1) * N + int(np.nanargmin(w))
        x, y = np.r_[p2, P[: e + 1, 0]] - p2, np.r_[W2, P[: e + 1, 1]]
        y = (y - W2) * (y + W2) / 2
        return 0.5 * abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))), r[e]

    a1, _ = once(N // 2)
    a2, close = once(N)
    return (4 * a2 - a1) / 3, close
