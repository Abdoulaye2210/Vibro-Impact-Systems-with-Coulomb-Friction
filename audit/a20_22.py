"""Figure 24 (curves and maps), Figure 25 (stick attractor), Figure 26 (display point)."""

import numpy as np, aud as A, readfig as R, orb as O, time
from scipy.spatial import cKDTree
from scipy.optimize import brentq

src = open("a19_22.py").read()
exec(src[src.index("pi=np.pi; T=2*pi") : src.index("p=A.par(.4,2.); print('--- Figure 23')")])
p = A.par(0.4, 2.0)
q_ = np.load("tmp/aud_zero.npz")
tb, tw = q_["tb"], q_["tw"]
f = R.Fig("survival.pdf")
a = f.axes[0]
Xt, Yt = f.ticks(0)
lx = sorted(t for t, l in Xt if l > 3)
ly = sorted(t for t, l in Yt if l > 3)
print("--- Figure 24")
print("long ticks x", np.round(lx, 2), "y", np.round(ly, 2))
sx = lambda q: 10 ** (-2 + (np.asarray(q) - lx[0]) / (lx[1] - lx[0]))
sy = lambda q: 10 ** (-(np.asarray(q) - ly[0]) / (ly[1] - ly[0]))
print("x axis from %.4g to %.4g, y axis from %.3g to %.3g" % (sx(a[0]), sx(a[1]), sy(a[3]), sy(a[2])))
for c, t in (("blue", tb), ("red", tw)):
    o = np.sort(t)
    l = [
        l
        for l in f.paths
        if l["stroke"] == c and l["fill"] is None and l["rect"].y1 < a[3] + 2 and R.describe(l)["w"] > 100
    ][0]
    s = np.vstack(l["sub"])
    x, y = sx(s[:, 0]), sy(s[:, 1])
    lo = 1 - np.searchsorted(o, x * 1.004, "right") / len(o)
    hi = 1 - np.searchsorted(o, x * 0.996, "left") / len(o)
    bad = np.maximum(np.log10(np.maximum(lo, 1e-9) / y), 0) + np.maximum(np.log10(y / np.maximum(hi, 1e-9)), 0)
    print(
        "   %s: from %.3g to %.4g, shares %.4f to %.5f; largest distance from the recomputed share %.4f decades"
        % (c, x.min(), x.max(), y[0], y[-1], bad.max())
    )
mk = [(float(sx(R.center(q)[0])), float(sy(R.center(q)[1]))) for q in R.marks(f, 0, "black", "white")]
print(
    "   circles", [(round(x, 2), round(y, 5), "recomputed %.5f" % (tw >= x * 0.9999).mean()) for x, y in sorted(mk)]
)
for j, n in zip(range(1, 5), (1, 10, 100, 1000)):
    sX = R.scale(f, j if j > 2 else j + 2, "x")
    sY = R.scale(f, j if j % 2 else j - 1, "y")
    i = [
        m
        for m in range(len(f.images))
        if abs(f.images[m]["bbox"][0] - f.axes[j][0]) < 60
        and f.images[m]["bbox"][1] > f.axes[j][2] - 2
        and f.images[m]["bbox"][3] < f.axes[j][3] + 2
        and f.images[m]["bbox"][2] < f.axes[j][1] + 2
    ]
    im, ix, iy = look(f, i[0], sX, sY, -0.95, 0.95, 1120, 0.25, 1.40, 840)
    K = kind(im) == 2
    G = (tw >= n).reshape(840, 1120)[np.ix_(iy, ix)]
    print(
        "   map %d: periods %d, picture %s, blue agrees with the recomputed set on %.4f%% of the pixels, blue share %.4f%% of the window (recomputed %.4f%%)"
        % (
            j,
            n,
            K.shape,
            100 * (K == G).mean(),
            (
                100 * K.sum() / (im.shape[0] * im.shape[1]) * (im.shape[0] * im.shape[1]) / max(1, 1)
                if False
                else 100
                * K.sum()
                / K.size
                * K.shape[0]
                / len(set(iy))
                * len(set(iy))
                * len(set(ix))
                / K.shape[1]
                / 840
                / 1120
                * K.shape[0]
                / K.shape[0]
            ),
            100 * (tw >= n).mean(),
        ),
        "marks",
        [
            (q["stroke"], q["fill"], round(float(sX(R.center(q)[0])), 3), round(float(sY(R.center(q)[1])), 3))
            for q in R.marks(f, j, maxsize=14)
        ],
    )
print("--- Figure 25")
f = R.Fig("stick.pdf")
print("frames", [tuple(round(float(v), 1) for v in a) for a in f.axes])


def stick(s, rel=np.pi - np.arccos(0.4), par=p):
    """next rest position, mirrored: start at rest at s at the opening of the window in which the force points to the left ... until the next rest"""
    E = A.events(par, (s, 0.0), rel + 3 * T, t0=rel)
    i = np.where(E[:, 1] == 4)[0][0]
    return E[i, 2], E[: i + 1]


# the map of the paper: a rest at s, released at the start of the window with positive force; the next rest is reflected
rel = 2 * pi - np.arccos(0.4)


def G(s):
    x, E = stick(s, rel)
    return -x, E


o, _ = A.strobe(p, (1.0, 0.0), 60)
k = [j for j in range(len(f.axes)) if abs((f.axes[j][1] - f.axes[j][0]) - (f.axes[j][3] - f.axes[j][2])) < 1.5][0]
sx = R.scale(f, k, "x")
sy = R.scale(f, k, "y")
for l in f.paths:
    if l["stroke"] is None or l["fill"] not in (None,) or R.is_tick(f, k, l):
        continue
    s = np.vstack(l["sub"])
    a = f.axes[k]
    m = (s[:, 0] > a[0] - 0.5) & (s[:, 0] < a[1] + 0.5) & (s[:, 1] > a[2] - 0.5) & (s[:, 1] < a[3] + 0.5)
    if m.sum() < 2:
        continue
    x, y = sx(s[m, 0]), sy(s[m, 1])
    if l["stroke"] == "blue":
        g = np.array([G(v)[0] for v in x])
        print(
            "(c) blue: s from %.4f to %.4f, off the recomputed stick map by %.5f; events between two rests"
            % (x.min(), x.max(), np.abs(g - y).max()),
            sorted(set(tuple(A.KIND[int(e)] for e in G(v)[1][:, 1]) for v in np.linspace(-0.764, -0.438, 60))),
        )
    else:
        print("    ", l["stroke"], l["width"], "points", np.round(np.c_[x, y], 5)[:16].tolist())
s_ = np.linspace(-0.764, -0.4379, 2001)
g = np.array([G(v)[0] for v in s_])
print(
    "    image of I = [-.7640,-.4379]: [%.6f, %.6f]" % (g.min(), g.max()),
    "fixed point %.8f" % brentq(lambda v: G(v)[0] - v, -0.70, -0.66, xtol=1e-14),
)


def G5(v):
    for _ in range(5):
        v = G(v)[0]
    return v


p5 = brentq(lambda v: G5(v) - v, -0.7561, -0.7557, xtol=1e-14)
orb = [p5]
for _ in range(5):
    orb.append(G(orb[-1])[0])
print("    orbit of period five", np.round(orb, 7))
print(
    "    marks",
    [
        (q["stroke"], q["fill"], round(float(sx(R.center(q)[0])), 5), round(float(sy(R.center(q)[1])), 5))
        for q in R.marks(f, k)
    ],
)
w, kk = A.gamma_orbit(p, 0.3, 1001000)
w = w[1000:]
print(
    "    10^6 rests: from %.6f to %.6f, kinds of the event sequences %d (the histogram in (d) is checked by a21d.py)"
    % (w.min(), w.max(), len(set(kk[1000:])))
)
# (a), (b)
k = 0
sX = R.scale(f, 0, "x")
sY = R.scale(f, 0, "y")
q = [l for l in R.lines(f, 0, "blue", dash=False) if l["width"] < 2][0]
x0 = float(sY(q["sub"][0][0, 1]))
att, _ = A.strobe(p, (1.0, 0.0), 61000)
att = att[1000:]
X = R.inv(sX, f.axes[0][0], f.axes[0][1])
Y = R.inv(sY, f.axes[0][3], f.axes[0][2])
vx = sX(q["sub"][0][:, 0]) * T
vy = sY(q["sub"][0][:, 1])
c = att[np.abs(att[:, 0] - x0) < 2e-3]
best = None
for z in c[:4000]:
    e = np.abs(A.trace(p, z, vx[:40])[:, 0] - vy[:40]).max()
    if best is None or e < best[0]:
        best = (e, z)
z = best[1]
from scipy.optimize import minimize

r = minimize(
    lambda q_: np.abs(A.trace(p, q_, vx[:80])[:, 0] - vy[:80]).max(),
    z,
    method="Nelder-Mead",
    options=dict(xatol=1e-12, fatol=1e-9, maxiter=2000),
)
z = r.x
w_ = A.trace(p, z, vx)[:, 0]
print(
    "(a) start near",
    z,
    "largest error of the drawn vertices over seven periods %.4f" % np.abs(w_ - vy).max(),
    "distance of the start from the attractor %.1e" % np.hypot(*(att - z).T).min(),
)
E = A.events(p, z, 7 * T)
print(
    "    rests",
    [(round(a_ / T, 3), round(b_ / T, 3)) for a_, b_ in zip(E[E[:, 1] == 4, 0], E[E[:, 1] == 6, 0])],
    "thick segments",
    [
        tuple(np.round((sX(s[0, 0]), sX(s[-1, 0])), 3))
        for l in f.paths
        if l["stroke"] == "green" and l["width"] and abs(l["width"] - 3) < 0.1
        for s in l["sub"]
    ],
)
k = [j for j in range(len(f.axes)) if f.axes[j][3] - f.axes[j][2] > 200][0]
sX = R.scale(f, k, "x")
sY = R.scale(f, k, "y")
im, _, _ = R.picture(f, 0)
px, py = R.pixel_xy(f, 0, sX, sY, im.shape)
iy, ix = np.where(im[:, :, 3] > 128)
D = np.c_[px[ix], py[iy]]
sc = np.array([px[1] - px[0], abs(py[1] - py[0])])
print(
    "(b) blue pixels farthest from the attractor %.1f, attractor farthest from a pixel %.1f"
    % (cKDTree(att / sc).query(D / sc)[0].max(), cKDTree(D / sc).query(att / sc)[0].max()),
    "marks",
    [
        (q["stroke"], q["fill"], round(float(sX(R.center(q)[0])), 4), round(float(sY(R.center(q)[1])), 4))
        for q in R.marks(f, k)
    ],
    "red bar",
    [
        (np.round(sX(l["sub"][0][:, 0]), 4).tolist(), round(float(sY(l["sub"][0][0, 1])), 4))
        for l in R.lines(f, k, "red")
    ],
)
print("--- Figure 26")
f = R.Fig("display.pdf")
pd_ = A.par(0.3, 10.0)
print("frames", [tuple(round(float(v), 1) for v in a) for a in f.axes])
g, fin = A.fate_many(pd_, grid(-5, 5, 880, -6.6, 6.6, 960), 600, 150)
print(
    "shares: no zero in 600 periods %.3f%% (area %.3f), sliding family %.3f%%, impacts at the end %d, failed %d"
    % (100 * (g == 2).mean(), 132 * (g == 2).mean(), 100 * (g == 1).mean(), (g == 0).sum(), (g < 0).sum())
)
sX = R.scale(f, 0, "x")
sY = R.scale(f, 0, "y")
im, ix, iy = look(f, 0, sX, sY, -5, 5, 880, -6.6, 6.6, 960)
K = kind(im)
Gd = (g == 2).reshape(960, 880)[np.ix_(iy, ix)]
print("(a) pixels", K.shape, "blue agrees on %.4f%%" % (100 * ((K == 2) == Gd).mean()))
t0 = -np.arcsin(pi * 0.15)
C = np.sqrt(1 - (0.15 * pi) ** 2)
vs = -np.sin(t0) + 0.3 * t0
xs = lambda xm: xm + (-1 + np.cos(t0)) + np.sin(t0) * t0 - 0.15 * t0**2
print(
    "    sliding family: velocity %.5f, x from %.4f to %.4f; drawn" % (vs, xs(-5), xs(5 - 2 * C)),
    [
        (np.round(sX(l["sub"][0][:, 0]), 4).tolist(), round(float(sY(l["sub"][0][0, 1])), 4))
        for l in R.lines(f, 0, "red")
    ],
    "marks",
    [
        (q["stroke"], q["fill"], round(float(sX(R.center(q)[0])), 4), round(float(sY(R.center(q)[1])), 4))
        for q in R.marks(f, 0, maxsize=12)
    ],
    "S1",
    np.round(O.state(0.3, 10.0, O.sym(0.3, 10.0, 1)), 4),
    "S2",
    np.round(O.state(0.3, 10.0, O.sym(0.3, 10.0, 2)), 4),
)
for j, z, c in ((1, (1.6, 3.4), "blue"), (2, (0.239, 1.998), "green")):
    sX = R.scale(f, 2, "x")
    sY = R.scale(f, j, "y")
    X = R.inv(sX, f.axes[2][0], f.axes[2][1])
    Y = R.inv(sY, f.axes[j][3], f.axes[j][2])
    E = A.events(pd_, z, 12 * T)
    tt = np.unique(np.r_[np.linspace(0, 12 * T, 40001), E[:, 0]])
    w = A.trace(pd_, z, tt)
    q = [l for l in R.lines(f, j, c, dash=False)]
    im_ = E[np.isin(E[:, 1], (1, 2)), 0] / T
    fz = A.first_zero(pd_, z, 3000)
    print(
        "(%s) curve off by %.2f, %.2f pt" % (("bc"[j - 1],) + R.gap(q[0]["sub"], [np.c_[X(tt / T), Y(w[:, 0])]])),
        "impacts at",
        np.round(im_, 4),
        "first zero %.4f T" % fz,
        "state at 12 T",
        np.round(A.strobe(pd_, z, 12)[0][-1], 4),
        "red line",
        [round(float(sX(l["sub"][0][0, 0])), 4) for l in R.lines(f, j, "red", dash=True)],
    )
