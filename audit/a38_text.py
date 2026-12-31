"""Numbers in the text of Sections 10.1, 10.2, 12.3 and 15.3 (audit of 24 December 2026).
python3 a38_text.py        about ten seconds
python3 a38_text.py long   also the areas in the stroboscopic plane of Section 10.2 (about four minutes on two cores)
"""

import sys, os, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aud as A
from scipy.optimize import brentq
from scipy.integrate import quad

pi = np.pi


def S12(b, k):
    p1 = np.arcsin(pi * b / 2)
    p2 = pi - p1
    return p1, (k + 2 * np.cos(p1)) / pi, p2, (k + 2 * np.cos(p2)) / pi


def g(ph, W, b, k):  # the reduced map, for flights without velocity zero
    th = k / W
    for _ in range(60):
        u = W - np.sin(ph + th) + np.sin(ph) - b * th
        d = (W * th + np.cos(ph + th) - np.cos(ph) + th * np.sin(ph) - b * th * th / 2 - k) / u
        th = th - d
        if np.max(np.abs(d)) < 4e-16 * max(1, float(np.max(np.abs(th)))):
            break
    return ph + th - pi, W - np.sin(ph + th) + np.sin(ph) - b * th


V = lambda ph, b: -2 * np.cos(ph) - pi * b * ph
H = lambda ph, P, b: pi**2 / 2 * P * P + V(ph, b)

# Section 10.1: orders of the two variables P and P0, and the variation of the pendulum energy along an orbit
b = 0.3
p1 = S12(b, 50.0)[0]
print("Section 10.1, change of the energy in one step, exponent of h between kappa = 3200 and 12800")
for d, P in ((0.0, 0.3), (-0.5, 0.2), (0.3, -0.3), (-0.8, -0.1)):
    ph = p1 + d
    r = []
    r0 = []
    for k in (3200, 12800):
        h = k**-0.5
        q, w = g(ph, k / pi + 2 / pi * np.cos(ph) - k**0.5 * P, b, k)
        r.append(abs(H(q, (k / pi + 2 / pi * np.cos(q) - w) * h, b) - H(ph, P, b)))
        q, w = g(ph, k / pi - k**0.5 * P, b, k)
        r0.append(abs(H(q, (k / pi - w) * h, b) - H(ph, P, b)))
    print(
        "  phi1%+.1f, P=%+.1f: %.2f with P, %.2f with P0"
        % (d, P, np.log(r[0] / r[1]) / np.log(2), np.log(r0[0] / r0[1]) / np.log(2))
    )
print("Section 10.1, variation along 3000 iterates from (phi1+1, 0)")
for k in (50, 200, 800):
    h = k**-0.5
    ph = p1 + 1.0
    W = k / pi + 2 / pi * np.cos(ph)
    a = []
    a0 = []
    for i in range(3000):
        a.append(H(ph, (k / pi + 2 / pi * np.cos(ph) - W) * h, b))
        a0.append(H(ph, (k / pi - W) * h, b))
        ph, W = g(ph, W, b, k)
    print("  kappa %d: %.4f with P, %.3f with P0" % (k, np.ptp(a), np.ptp(a0)))


# Section 10.2: kappa times (area inside the loop of the unstable manifold of S2, divided by the area of the well, minus 1)
def well(b_):
    B = pi * b_ / 2
    ph = np.arcsin(B)
    f = lambda s: np.cos(ph) + B * ph - np.cos(s) - B * s
    s = np.linspace(ph + 1e-3, ph + 2 * pi, 20000)
    v = f(s)
    i = np.where((v[:-1] > 0) & (v[1:] <= 0))[0][0]
    pt = brentq(f, s[i], s[i + 1], xtol=1e-15)
    G = lambda x: np.sqrt(max(f(ph + (pt - ph) * np.sin(x) ** 2), 0)) * (pt - ph) * 2 * np.sin(x) * np.cos(x)
    return 4 / pi**2 * quad(G, 0, pi / 2, epsabs=1e-13, epsrel=1e-13, limit=400)[0]


def loop(b_, k, Ms):
    p1, W1, p2, W2 = S12(b_, k)
    dph = -(2 * np.sin(p2) + pi * np.cos(p2)) / W2
    dW = -pi / W2
    du = np.cos(p2) - b_
    w, Q = np.linalg.eig(np.array([[1 + dph, dW], [2 * np.cos(p2) + du * dph, 1 + du * dW]]))
    i = np.argmax(abs(w))
    lam = w[i].real
    e = Q[:, i].real
    e = e * np.sign(-e[0]) / np.hypot(e[0], e[1] / k**0.5)
    eps = 1e-6
    dist = lambda a, c: np.hypot(a - p2, (c - W2) / k**0.5)
    a, c = p2 + eps * e[0], W2 + eps * e[1]
    r = [dist(a, c)]
    while True:
        a, c = g(a, c, b_, k)
        r.append(dist(a, c))
        if max(r) > 0.5 and r[-1] < 0.02 and r[-1] > r[-2]:
            break
    out = []
    for M in Ms:
        s = lam ** (np.arange(M) / M) * eps
        a = p2 + s * e[0]
        c = W2 + s * e[1]
        X = [a]
        Y = [c]
        for _ in range(len(r) - 1):
            a, c = g(a, c, b_, k)
            X.append(a)
            Y.append(c)
        a = np.concatenate(X)
        c = np.concatenate(Y)
        d = dist(a, c)
        h = np.argmax(d)
        j = h + np.argmin(d[h:])
        a = np.r_[p2, a[: j + 1], p2]
        c = np.r_[W2, c[: j + 1], W2]
        E = c * c / 2
        out.append(abs(np.sum(np.diff(a) * (E[1:] + E[:-1]) / 2)))
    return (4 * out[-1] - out[-2]) / 3


print("Section 10.2, kappa (ratio - 1)")
for b_ in (0.1, 0.3, 0.5):
    print(
        "  beta %.1f: %s"
        % (
            b_,
            ", ".join(
                "%.4f at kappa %d" % (k * (loop(b_, k, (64, 128)) / (well(b_) * k**1.5) - 1), k)
                for k in (320.0, 2000.0)
            ),
        )
    )

# Section 12.3: states without velocity zero at the reference point, in the plane of the impact data
p = A.par(b=0.4, k=2.0)
ph = (np.arange(2000) + 0.5) * 2 * pi / 2000
E = (np.arange(1400) + 0.5) * 3.2 / 1400
n = A.wall_many(p, np.stack(np.meshgrid(ph, np.sqrt(2 * E), indexing="ij"), -1).reshape(-1, 2), 10000)[0]
cell = 2 * pi * 3.2 / 2.8e6
print(
    "Section 12.3, area without velocity zero during n flights:",
    ", ".join("%d: %.4f" % (m, np.sum(n >= m) * cell) for m in (6, 20, 63, 1000, 10000)),
)
m = np.arange(20, 61)
for name, f in (("n flights at least", lambda j: np.sum(n >= j)), ("more than n flights", lambda j: np.sum(n > j))):
    c = np.polyfit(m, np.log([float(f(j) - f(1000)) for j in m]), 1)
    print("  %s: rate %.4f per flight, a factor e in %.2f periods" % (name, -c[0], -1 / c[0] / 2))

# Section 15.3: the outermost invariant curve around S1 at the display point and the estimate of the life time under noise
b, k = 0.3, 10.0
p = A.par(b=b, k=k)
p1, W1 = S12(b, k)[:2]
C = np.cos(p1)
ct = 1 - pi**2 * C / (k + 2 * C)
st = np.sqrt(1 - ct * ct)
cN = st / (pi * W1) ** 2
du = np.cos(p1) - b
dph = -(2 * np.sin(p1) + pi * np.cos(p1)) / W1
J = np.array([[1 + dph, -pi / W1**2], [W1 * (2 * np.cos(p1) + du * dph), 1 - pi * du / W1]])
S = np.array([[J[1, 0], (J[1, 1] - J[0, 0]) / 2], [(J[1, 1] - J[0, 0]) / 2, -J[0, 1]]]) / st
S = S * np.sign(S[1, 1])
L = np.linalg.cholesky(S)
print("Section 15.3, sin(theta_N)/(pi W1)^2 = %.4f" % cN)
for d in (0.45, 0.48, 0.50, 0.505, 0.51):
    o = A.wall_orbit(p, p1 - d, W1, 200000)
    if len(o) < 200000:
        print("  start (phi1-%.3f, W1): velocity zero after %d impacts" % (d, len(o)))
        continue
    u = L.T @ np.vstack([(o[:, 0] - p1 + pi) % (2 * pi) - pi, o[:, 1] ** 2 / 2 - W1**2 / 2])
    q = np.argsort(np.arctan2(u[1], u[0]))
    x, y = u[0][q], u[1][q]
    a = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    print(
        "  start (phi1-%.3f, W1): 200000 impacts on a closed curve of area %.3f, estimate %.4f / sigma^2"
        % (d, a, a * cN)
    )

if "long" in sys.argv:
    b = 0.3
    p1 = np.arcsin(pi * b / 2)
    dV = V(pi - p1, b) - V(p1, b)
    print("Section 10.2, areas in the stroboscopic plane, 1500 periods")
    for k in (20.0, 50.0, 100.0):
        p = A.par(b=b, k=k)
        W1 = S12(b, k)[1]
        dv = 1.25 * k**0.5 * np.sqrt(2 * dV) / pi + 1
        N = 600
        x = -k / 2 + (np.arange(N) + 0.5) * k / N
        w = W1 - dv + (np.arange(N) + 0.5) * 2 * dv / N
        t = 0
        for sg in (1, -1):
            z = A.first_zero_many(p, np.stack(np.meshgrid(x, sg * w, indexing="ij"), -1).reshape(-1, 2), 1500)
            t += np.sum(z >= 1500) * (k / N) * (2 * dv / N)
        print("  kappa %d: ratio to the well %.4f" % (k, t / (well(b) * k**1.5)), flush=True)
