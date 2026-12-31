"""Checks of the graphs that were added or extended in this version, with the integrator of this folder (aud.c), orb.py and birk.py, which
share no code with the programs that drew the graphs.  Numbers that are compared are read from the data of those programs.

Run: python3 a62_new.py > logs/a62_new.txt        (a few minutes)
"""

import json
import os
import sys

import numpy as np

import aud
import birk
import orb

HERE = os.path.dirname(os.path.abspath(__file__))
G, F_ = os.path.join(HERE, "..", "global"), os.path.join(HERE, "..", "figures")
sys.path += [G, F_]
T = 2 * np.pi
rng = np.random.default_rng(20261231)


def head(s):
    print("\n" + s, flush=True)


def starts(z, J, radii, F=1.0):
    """states on the long axis of the ellipses of the linear map J around z"""
    V = np.linalg.eig(J)[1][:, 0]
    X = np.array([V.real, V.imag]).T
    u = np.linalg.eigh(X @ X.T)[1][:, 1]
    return z + np.outer(np.asarray(radii) / F, u * np.sign(u[0]))


head("1. Orbits in the islands of the graph on the threshold, F = 0.95 (A) and F = 0.85 (S1), 4,000 periods")
for F, radii, y in (
    (0.95, (0.012, 0.028, 0.044, 0.060, 0.075, 0.089, 0.099, 0.105, -0.086, -0.088, -0.090, -0.095), None),
    (
        0.85,
        (
            0.012,
            0.030,
            0.048,
            0.066,
            0.084,
            0.102,
            0.120,
            0.138,
            0.154,
            0.168,
            0.180,
            -0.172,
            -0.180,
            0.190,
            0.195,
            -0.193,
        ),
        1,
    ),
):
    b, k = 0.4 / F, 2.0 / F
    p = aud.par(b, k)
    z, err = aud.fixed(p, orb.state(b, k, orb.sym(b, k, 1)) if y else np.array([0.2, 0.62]) / F)
    first = aud.first_zero_many(p, starts(z, aud.jac(p, z), radii, F), 4000)
    print(
        "   F = %.2f: motion at (%.6f, %.6f), closure %.0e; orbits without velocity zero: %d of %d; the others stop after %s periods"
        % (F, *(z * F), err, (first >= 4000).sum(), len(radii), ", ".join("%.1f" % q for q in first[first < 4000]))
    )

head("2. The nine orbits in the island of the display point (0.3, 10), 4,000 periods")
p = aud.par(0.3, 10.0)
z = orb.state(0.3, 10.0, orb.sym(0.3, 10.0, 1))
c5, err = aud.fixed(p, np.array([0.694, 3.1048]), n=5)
S = [z + r * np.array([-1.0, -0.30]) for r in (0.14, 0.36, 0.60, 0.84, 1.08, 1.30)] + [
    c5 + r * np.array([1.0, 0.0]) for r in (0.10, 0.25, 0.42)
]
print(
    "   center of the chain of five at (%.4f, %.4f), closure %.0e; orbits without velocity zero: %d of 9"
    % (*c5, err, (aud.first_zero_many(p, S, 4000) >= 4000).sum())
)

head("3. Numbers of flights before the first velocity zero at (0.1, 200), 4,000 pixels of the map chosen at random")
q = np.load(os.path.join(F_, "data", "allres.npz"))
i, j = rng.integers(0, len(q["lw"]), 4000), rng.integers(0, len(q["ph"]), 4000)
n = aud.wall_many(aud.par(0.1, 200.0), np.column_stack([q["ph"][j], np.exp(q["lw"][i])]), 3000)[0]
m = q["M"][i, j]
c = lambda a: np.digitize(a, [10, 30, 100, 3000])
print(
    "   the same number for %.2f%% of all pixels and for %.2f%% of those with fewer than 100 flights; the same shade for %.2f%%"
    % (100 * (n == m).mean(), 100 * (n == m)[m < 100].mean(), 100 * (c(n) == c(m)).mean())
)

head("4. Measure of the states without velocity zero for n periods, against 4,000,000 random states")
L = json.load(open(os.path.join(G, "lifetimes.json")))
for key, (b, k) in {"0.4 2": (0.4, 2.0), "0.3 10": (0.3, 10.0)}.items():
    V, N = L[key]["V2"], 4000000
    u, w = rng.uniform(0, 2 * k, N), rng.uniform(0, V, N)
    x = np.where(u < k, u - k / 2, 1.5 * k - u)
    t = aud.first_zero_many(aud.par(b, k), np.column_stack([x, np.where(u < k, w, -w)]), 100)
    out = []
    for n in (1, 2, 5, 10, 20, 50, 100):
        s = (t >= n).mean()
        a, d = 2 * k * V * s, 2 * k * V * np.sqrt(s * (1 - s) / N)
        out.append("n = %d: %.4f, %.4f +- %.4f" % (n, L[key]["first"][n], a, d))
    print("   (%s)  " % key + ";  ".join(out))

head(
    "5. Locked motions of the types q = p/r at a friction below the largest one: the orbit of the wall map closes after m flights"
)
import betaq_finite as bf

for p_, r_ in ((3, 1), (2, 1), (5, 3), (4, 3), (3, 2), (1, 3), (1, 2), (2, 3), (3, 5)):
    m_, line = bf.order(p_, r_), []
    for K in ((15.0, 30.0, 60.0) if p_ > r_ else (3.0, 10.0, 60.0)):
        al = np.pi * p_ / r_ - np.pi
        s = 0.35 * np.pi / m_
        x = np.r_[s + np.arange(m_) * al, 0.0]
        kk = 1000.0
        for k1 in np.geomspace(1000.0, K, 40)[1:]:
            x = bf.follow(p_, r_, kk, k1, s, x)
            kk = k1
        ph, b = x[:m_], x[m_]
        if b < 0:
            s = -s
            x = np.r_[s + np.arange(m_) * al, 0.0]
            kk = 1000.0
            for k1 in np.geomspace(1000.0, K, 40)[1:]:
                x = bf.follow(p_, r_, kk, k1, s, x)
                kk = k1
            ph, b = x[:m_], x[m_]
        t0 = ph[1] - ph[0] + np.pi if m_ > 1 else np.pi * p_
        W = (K + np.cos(ph[0]) + np.cos(ph[1] if m_ > 1 else ph[0] + al)) / t0 - np.sin(ph[0]) + b * t0 / 2
        o = aud.wall_orbit(aud.par(b, K), ph[0], W, m_)
        e = np.abs(np.exp(1j * o[-1, 0]) - np.exp(1j * ph[0])) + abs(o[-1, 1] - W) if len(o) == m_ else np.nan
        line.append("kappa %g: beta %.3g, defect %.0e" % (K, b, e))
    print("   q = %d/%d, m = %d:  " % (p_, r_, m_) + ";  ".join(line))

head("6. Above the threshold: the bound kappa_g, by the ends of all motions released from rest")


def s1(b):
    a = np.arccos(b)
    from scipy.optimize import brentq

    return brentq(lambda t: np.sin(t) + np.sin(a) - b * (t + a), a, np.pi - a + 1e-12)


def kappa_g(b):
    from scipy.optimize import brentq

    a = np.arccos(b)
    t = brentq(lambda t: 2 + np.sqrt(1 - b * b) - np.sin(t) - b * (t + a), np.pi / 2, np.pi - a + 1e-12)
    return b + np.cos(t) + 2 * t - np.pi + (t + a) * np.sqrt(1 - b * b) - b * (t + a) ** 2 / 2


for b in (0.64, 0.66, 0.68, 0.70):
    kg, res = kappa_g(b), []
    for d in (-2e-3, 2e-3):
        k = kg * (1 + d)
        x = np.linspace(-k / 2, k / 2, 4001)[1:-1]
        g, last = aud.fate_many(aud.par(b, k), np.column_stack([x, np.zeros_like(x)]), 5, 400)
        speed = np.zeros(
            len(x)
        )  # fastest impact in the next two periods; a contact with the speed zero is not an impact
        for i in np.where(g == 0)[0]:
            e = np.asarray(aud.events(aud.par(b, k), last[i], 4 * np.pi), float)
            speed[i] = np.abs(e[np.isin(e[:, 1], (1, 2)), 3]).max()
        res.append("%.2f%% of the motions keep their impacts at kappa_g (1 %+.0e)" % (100 * (speed > 1e-6).mean(), d))
        if d > 0:
            res.append("largest speed at a contact %.0e" % speed.max())
    print("   beta = %.2f, kappa_g = %.6f: " % (b, kg) + ", ".join(res))

head(
    "7. Zero curves of the first Birkhoff coefficient: b1 at the gaps kappa (1 -+ 1e-4) for five values of the friction on each curve"
)
q = np.load(os.path.join(F_, "data", "twistcurves.npz"))
for name in ("S1", "A"):
    M, out = q[name], []
    y = np.array([1.099047, 0.9931, 3.515742, 1.2830])
    mid = int(np.argmin(np.abs(M[:, 0] - 0.4)))
    for i in (40, 100, 160, 220, 270):
        b = M[i, 0]
        if name == "S1":
            Y = lambda k: orb.sym(b, k, 1)
        else:  # A: followed along the curve from the friction 0.4
            w = y.copy()
            for j in range(mid, i + (1 if i > mid else -1), 1 if i > mid else -1):
                w = orb.solve(M[j, 0], M[j, 1], w)[0]
            Y = lambda k: orb.solve(b, k, w)[0]
        v = []
        for d in (-1e-4, 1e-4):
            k = M[i, 1] * (1 + d)
            v.append(float(birk.b1(b, k, [birk.mp.mpf(float(a)) for a in Y(k)], half=name == "S1")[1]))
        out.append("beta %.3f, kappa %.5f: %.3g and %.3g" % (b, M[i, 1], *v))
    print("   " + name + ":  " + ";  ".join(out))

head("8. Two particles with slightly different masses: time of the first velocity zero, against particles.py")
import ctypes
import subprocess
import tempfile
import particles as pa

so = os.path.join(tempfile.mkdtemp(), "pair_life.so")
subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", so, os.path.join(G, "pair_life.c"), "-lm"], check=True)
D = ctypes.c_double
life = ctypes.CDLL(so).life
life.argtypes, life.restype = [ctypes.POINTER(D), D, D, D, ctypes.c_int, ctypes.c_int], ctypes.c_int
A, B = np.array([0.1002798898441967, 0.5419433067664595]), np.array([0.5591632549609548, 1.066970026898795])
for mu in (0.02, 0.05):
    line = []
    for _ in range(3):
        z = np.r_[A + rng.uniform(-0.004, 0.004, 2), B + rng.uniform(-0.004, 0.004, 2)]
        n = life((D * 4)(*z), mu, 0.4, 2.0, 0, 100000)
        ev = pa.simulate([z[0], z[2]], [z[1], z[3]], [1 + mu, 1 - mu], 0.4, 2.0, min(n + 2, 60) * T, maxev=100000)[1]
        t = [e[0] for e in ev if e[1] in (3, 4)]
        line.append(
            "%d whole periods, first zero at %s"
            % (n, "%.2f T" % (t[0] / T) if t else "more than %d T" % min(n + 2, 60))
        )
    print("   mass difference %.2f:  " % mu + ";  ".join(line))
