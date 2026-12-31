"""Table 7 and Figure 20(b), (c)."""

import numpy as np, aud as A, readfig as R, orb as O, os, time
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.spatial import cKDTree

pi = np.pi
T = 2 * pi


def well(b):
    B = pi * b / 2
    h = np.arcsin(B)
    g = lambda s: np.cos(h) + B * h - np.cos(s) - B * s
    t = brentq(g, h + 1e-3 + 1.5 * (pi / 2 - h), 4 * pi) if True else None
    # other root: beyond the bottom at pi - h
    t = brentq(g, pi - h, 2 * pi + 1)
    I = quad(lambda s: np.sqrt(max(g(s), 0)), h, t, limit=400, epsabs=1e-12)[0]
    return I, h, t


for b in (0.1, 0.3, 0.5):
    print("I(%.1f) = %.8f" % (b, well(b)[0]))


def rays(b, k, n=540, N=3000):
    """outermost state without zero on rays from S1 in the scaled plane (phase, P), by bisection"""
    I, h, t = well(b)
    Ar = 4 / pi**2 * k**1.5 * I
    p = A.par(b, k)
    V = lambda f: -2 * np.cos(f) - pi * b * f
    an = 2 * pi * (np.arange(n)) / n
    sq = np.sqrt(k)
    f2 = pi - h
    pt = lambda r: np.c_[h + r * np.cos(an), k / pi + 2 / pi * np.cos(h + r * np.cos(an)) - sq * r * np.sin(an)]
    r0 = np.empty(n)
    for i, q in enumerate(an):
        g = np.linspace(1e-3, 8, 8001)
        v = pi**2 / 2 * (g * np.sin(q)) ** 2 + V(h + g * np.cos(q)) - V(f2)
        j = np.where((v > 0) | (h + g * np.cos(q) > f2))[0]
        r0[i] = g[j[0]]
    ok = lambda r: A.wall_many(p, pt(r), N)[0] >= N
    lo, hi = 0.82 * r0, 1.1 * r0
    a, c = ok(lo), ok(hi)
    bad = (~a).sum() + c.sum()
    for _ in range(20):
        m = (lo + hi) / 2
        q = ok(m)
        lo, hi = np.where(q, m, lo), np.where(q, hi, m)
    P = pt(lo)
    E = P[:, 1] ** 2 / 2
    return 0.5 * abs(np.sum(P[:, 0] * np.roll(E, -1) - E * np.roll(P[:, 0], -1))) / Ar, ([True] if bad else [False])


def ratio(b, k, n=600, N=3000):
    if k > 50:
        return rays(b, k)
    I, h, t = well(b)
    Ar = 4 / pi**2 * k**1.5 * I
    p = A.par(b, k)
    f2 = pi - h
    ft = pi - t
    w = f2 - ft
    a, c = ft - 0.13 * w, f2 + 0.11 * w
    V = lambda f: -2 * np.cos(f) - pi * b * f
    P = np.sqrt(2 * (V(f2) - V(h))) / pi
    lo, hi = max(k / pi - 1.3 * np.sqrt(k) * P - 0.8, 0.02), k / pi + 1.3 * np.sqrt(k) * P + 0.8
    E0, E1 = lo**2 / 2, hi**2 / 2
    X = a + (c - a) * (np.arange(n) + 0.5) / n
    E = E0 + (E1 - E0) * (np.arange(n) + 0.5) / n
    XX, EE = np.meshgrid(X, E)
    s, _ = A.wall_many(p, np.c_[XX.ravel(), np.sqrt(2 * EE.ravel())], N)
    M = (s >= N).reshape(n, n)
    touch = [bool(M[0].any()), bool(M[-1].any()), bool(M[:, 0].any()), bool(M[:, -1].any())]
    return M.mean() * (c - a) * (E1 - E0) / Ar, touch


TAB = {
    8: (0.190, 0.318, 0.575),
    12: (0.307, 0.434, 0.806),
    16: (0.402, 0.563, 0.931),
    20: (0.496, 0.712, 0.977),
    30: (0.691, 0.906, 1.0),
    50: (0.937, 0.995, 1.001),
    80: (0.997, 1.001, 1.001),
    130: (1.001,) * 3,
    200: (1.0,) * 3,
}
t0 = time.time()
for k, row in (TAB.items() if not os.environ.get("SKIP") else ()):
    r = [ratio(b, float(k), n=400, N=3000) for b in (0.1, 0.3, 0.5)]
    print(
        "k = %3d  recomputed %s  table %s  differences %s  touches the box %s"
        % (
            k,
            ["%.4f" % x[0] for x in r],
            row,
            ["%+.4f" % (x[0] - v) for x, v in zip(r, row)],
            [x[1] for x in r if any(x[1])],
        ),
        "%.0f s" % (time.time() - t0),
        flush=True,
    )
f = R.Fig("washboard.pdf")
k = 1
a = f.axes[k]
sy = R.scale(f, k, "y")
X_, _ = f.ticks(k)
print(
    "(b) ticks",
    X_,
    "words",
    [(w[0], round(w[1], 1), round(w[2], 1)) for w in f.words if a[0] - 3 < w[1] < a[1] + 3 and 0 < w[2] - a[3] < 16],
)
big = [t for t, l in X_ if l > 3.4]
sx = lambda q: 10 ** (1 + (np.asarray(q) - big[0]) / (big[1] - big[0]))
for j, (c, m) in enumerate((("blue", "squares"), ("red", "circles"), ("green", "triangles"))):
    mk = sorted([(float(sx(R.center(q)[0])), float(sy(R.center(q)[1]))) for q in R.marks(f, k, c, "white")])
    print(
        "   %s %s" % (c, m),
        [(round(x), round(y, 3)) for x, y in mk],
        "largest difference from the table %.4f" % max(abs(y - TAB[int(round(x))][j]) for x, y in mk),
    )
print("   dashed line at", [round(float(sy(l["sub"][0][0, 1])), 4) for l in R.lines(f, k, "black", dash=True)])
# ---- (c)
k = 2
b, kap = 0.3, 50.0
p = A.par(b, kap)
a = f.axes[k]
X_, _ = f.ticks(k)
xt = [t for t, _ in X_]
sx = lambda q: -pi + (np.asarray(q) - xt[0]) / (xt[-1] - xt[0]) * 2 * pi
sy = R.scale(f, k, "y")
print("(c) ticks of the phase in units of pi", np.round([sx(t) / pi for t in xt], 3))
s1, s2 = O.sym(b, kap, 1), O.sym(b, kap, 2)
print(
    "   S1 (%.4f, %.4f), S2 (%.4f, %.4f); marks" % (s1[0], s1[1], s2[0], s2[1]),
    [(q["stroke"], round(float(sx(R.center(q)[0])), 4), round(float(sy(R.center(q)[1])), 4)) for q in R.marks(f, k)],
)
im, _, _ = R.picture(f, len(f.images) - 1)
print("   pictures", [(i["width"], i["height"]) for i in f.images])
px, py = R.pixel_xy(f, len(f.images) - 1, sx, sy, im.shape)
on = im[:, :, 3] > 200
col = im[:, :, :3].astype(int)
sc = np.array([px[1] - px[0], abs(py[1] - py[0])])
cyc = [(0, 0, 255), (255, 0, 0), (0, 128, 0), (191, 0, 191), (0, 191, 191), (191, 191, 0)]
rr = np.linspace(0.06, 0.955, 18)
ph = s1[0] + rr * (s2[0] - s1[0])
W0 = s1[1] + (s2[1] - s1[1]) * (ph - s1[0]) / (s2[0] - s1[0])
orb = [A.wall_orbit(p, q, w, 3000) for q, w in zip(ph, W0)]
print("   lengths of the eighteen orbits", sorted(set(len(o) for o in orb)))
for j, cc in enumerate(cyc):
    iy, ix = np.where(on & (np.abs(col - np.array(cc)).max(2) <= 8))
    D = np.c_[px[ix], py[iy]]
    S = np.vstack([orb[i] for i in range(j, 18, 6)])
    print(
        "   color",
        cc,
        "pixels",
        len(D),
        "farthest from its orbits %.1f pixels, orbits farthest from its pixels %.1f"
        % (cKDTree(S / sc).query(D / sc)[0].max(), np.quantile(cKDTree(D / sc).query(S / sc)[0], 0.999)),
    )
G = []
for q, w in (
    (-2.6, 16.4),
    (-2.2, 18.5),
    (-1.2, 21.5),
    (0.3, 22.3),
    (2.9, 15.6),
    (1.9, 12.4),
    (0.6, 11.6),
    (-1.0, 12.4),
    (-2.9, 14.6),
    (-1.7, 20.2),
):
    o = A.wall_orbit(p, q, w, 3000)
    G.append(np.vstack([[q, w], o]))
    G[-1][:, 0] = (G[-1][:, 0] + pi) % T - pi
print("   gray orbits, points until the velocity vanishes", [len(g) for g in G])
G = np.vstack(G)
m = (G[:, 1] > 9) & (G[:, 1] < 23.5)
iy, ix = np.where(on & (np.ptp(col, 2) < 4) & (col[:, :, 0] > 100) & (col[:, :, 0] < 200))
D = np.c_[px[ix], py[iy]]
print(
    "   gray pixels farthest from these orbits %.1f, points farthest from a gray pixel %.1f"
    % (cKDTree(G / sc).query(D / sc)[0].max(), cKDTree(D / sc).query(G[m] / sc)[0].max())
)
I, h, t = well(b)
V = lambda f_: -2 * np.cos(f_) - pi * b * f_
for l in f.paths:
    if (
        l["stroke"] != "black"
        or l["fill"] is not None
        or not R.inside(f, k, l, 2)
        or R.is_tick(f, k, l)
        or len(np.vstack(l["sub"])) < 8
    ):
        continue
    s = np.vstack(l["sub"])
    q, W = sx(s[:, 0]), sy(s[:, 1])
    Pp = (kap / pi + 2 / pi * np.cos(q) - W) / np.sqrt(kap)
    H = pi**2 / 2 * Pp**2 + V(q) - V(pi - h)
    print(
        "   separatrix piece: phase %.3f to %.3f (well from %.3f to %.3f), largest |H - H(S2)| %.4f"
        % (q.min(), q.max(), pi - t, pi - h, np.abs(H).max())
    )
