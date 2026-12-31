"""Figures 23, 24 and 26: the end of the motion and the time of the first velocity zero, for every starting state."""

import numpy as np, aud as A, readfig as R, orb as O, time
from scipy.spatial import cKDTree

pi = np.pi
T = 2 * pi


def grid(x0, x1, nx, v0, v1, nv):
    X = x0 + (x1 - x0) * (np.arange(nx) + 0.5) / nx
    V = v0 + (v1 - v0) * (np.arange(nv) + 0.5) / nv
    a, b = np.meshgrid(X, V)
    return np.c_[a.ravel(), b.ravel()]


def look(f, i, sx, sy, x0, x1, nx, v0, v1, nv):
    """cells of the grid under the pixels of picture i"""
    im, _, _ = R.picture(f, i)
    px, py = R.pixel_xy(f, i, sx, sy, im.shape)
    ix = np.floor((px - x0) / (x1 - x0) * nx).astype(int)
    iy = np.floor((py - v0) / (v1 - v0) * nv).astype(int)
    fx = (px - x0) / (x1 - x0) * nx - ix
    fy = (py - v0) / (v1 - v0) * nv - iy
    ok = (ix >= 0) & (ix < nx) & (np.abs(fx - 0.5) < 0.4)
    oy = (iy >= 0) & (iy < nv) & (np.abs(fy - 0.5) < 0.4)
    return im[oy][:, ok], ix[ok], iy[oy]


def kind(im):
    c = im[:, :, :3].astype(int)
    w = (im[:, :, 3] < 128) | (c.min(2) > 240)
    r = (c[:, :, 0] > 200) & (c[:, :, 1:].max(2) < 60)
    b = (c[:, :, 2] > 200) & (c[:, :, :2].max(2) < 60)
    return np.where(w, 0, np.where(r, 1, np.where(b, 2, -1)))


p = A.par(0.4, 2.0)
print("--- Figure 23")
f = R.Fig("fate.pdf")
print(
    "frames",
    [tuple(round(float(v), 1) for v in a) for a in f.axes],
    "pictures",
    [(i["width"], i["height"]) for i in f.images],
)
t0 = time.time()
g, fin = A.fate_many(p, grid(-1, 1, 1000, -2.2, 2.2, 1100), 400, 150)
print(
    "shares: stick attractor %.4f%%, sliding family %.4f%%, no zero in 400 periods %.4f%%, failed %d"
    % (100 * (g == 0).mean(), 100 * (g == 1).mean(), 100 * (g == 2).mean(), (g < 0).sum()),
    "%.0f s" % (time.time() - t0),
    " sliding: velocity at kT within %.1e of the family" % np.abs(fin[g == 1][:, 1] - 0.3565633).max(),
)
np.save("tmp/aud_fate.npy", g)
k = 0
sx = R.scale(f, k, "x")
sy = R.scale(f, k, "y")
big = [
    i
    for i in range(len(f.images))
    if f.images[i]["bbox"][0] > f.axes[0][0] - 4 and f.images[i]["bbox"][2] < f.axes[0][1] + 4
]
im, ix, iy = look(f, big[0], sx, sy, -1, 1, 1000, -2.2, 2.2, 1100)
K = kind(im)
G = g.reshape(1100, 1000)[np.ix_(iy, ix)]
print(
    "(a) pixels",
    K.shape,
    "colors agree with the recomputed end on %.4f%%" % (100 * (K == G).mean()),
    "unknown colors",
    (K < 0).sum(),
)
print(
    "   marks",
    [
        (q["stroke"], q["fill"], round(float(sx(R.center(q)[0])), 3), round(float(sy(R.center(q)[1])), 3))
        for q in R.marks(f, k)
    ],
)
print(
    "   frames",
    [
        np.round([sx(q["rect"].x0), sx(q["rect"].x1), sy(q["rect"].y1), sy(q["rect"].y0)], 4).tolist()
        for q in f.paths
        if q["stroke"] == "black"
        and abs((q["width"] or 0) - 0.8) < 0.02
        and R.inside(f, 0, q)
        and R.describe(q)["n"] == 5
    ],
)
e = np.load("../figures/data/edge.npz")
dm, u = float(e["edge"]), e["u"]
z = A.fixed(p, (0.10028, 0.541943))[0]
zp = A.fixed(p, (0.559163, 1.06697))[0]
cyc = [(0, 0, 255), (255, 0, 0), (0, 128, 0), (191, 0, 191), (0, 191, 191), (191, 191, 0)]
rs = (0.08, 0.2, 0.32, 0.44, 0.55, 0.61, 0.70, 0.80, 0.89, 0.96, 1.012, 1.04)
half = lambda q: -A.trace(p, q, [pi])[0]
ax_ = [j for j in range(len(f.axes)) if j != 0 and f.axes[j][3] - f.axes[j][2] > 50]
for j, mp, cen, nm in zip(ax_, (lambda q: q, half), (z, zp), ("A", "A'")):
    sx = R.scale(f, j, "x")
    sy = R.scale(f, j, "y")
    i = [
        n
        for n in range(len(f.images))
        if f.images[n]["bbox"][0] > f.axes[j][0] - 5
        and f.images[n]["bbox"][1] > f.axes[j][2] - 5
        and f.images[n]["bbox"][3] < f.axes[j][3] + 5
    ][0]
    im, _, _ = R.picture(f, i)
    px, py = R.pixel_xy(f, i, sx, sy, im.shape)
    on = im[:, :, 3] > 200
    col = im[:, :, :3].astype(int)
    sc = np.array([px[1] - px[0], abs(py[1] - py[0])])
    orb = [A.strobe(p, mp(z + r * dm * u), 1500) for r in rs]
    w = []
    for c in range(6):
        iy, ix = np.where(on & (np.abs(col - np.array(cyc[c])).max(2) <= 8))
        D = np.c_[px[ix], py[iy]]
        S = np.vstack([orb[n][0] for n in range(c, 10, 6)])
        w.append((len(D), round(float(cKDTree(S / sc).query(D / sc)[0].max()), 1)))
    iy, ix = np.where(on & (np.ptp(col, 2) < 4) & (col[:, :, 0] > 100) & (col[:, :, 0] < 200))
    D = np.c_[px[ix], py[iy]]
    S = np.vstack([orb[n][0][: max(int(orb[n][1]) - 1, 0) or 1500] for n in (10, 11)])
    print(
        "(%s) frame x %.3f..%.3f v %.3f..%.3f; per color (pixels, farthest from its orbits in pixels)"
        % (nm, sx(f.axes[j][0]), sx(f.axes[j][1]), sy(f.axes[j][3]), sy(f.axes[j][2])),
        w,
        "gray",
        len(D),
        round(float(cKDTree(S / sc).query(D / sc)[0].max()), 1),
        "first zeros of the gray ones in period",
        [int(orb[n][1]) for n in (10, 11)],
        "mark",
        [(round(float(sx(R.center(q)[0])), 4), round(float(sy(R.center(q)[1])), 4)) for q in R.marks(f, j)],
        "expected",
        np.round(cen, 4),
    )
low = [j for j in range(len(f.axes)) if f.axes[j][3] - f.axes[j][2] < 50]
for j, zz, c in zip(low, ((0.5, 1.5), (-0.22, 1.86), (0.06, 0.53)), ("black", "red", "blue")):
    sx = R.scale(f, low[-1], "x")
    sy = R.scale(f, j, "y")
    X = R.inv(sx, f.axes[low[-1]][0], f.axes[low[-1]][1])
    Y = R.inv(sy, f.axes[j][3], f.axes[j][2])
    E = A.events(p, zz, 8 * T)
    tt = np.unique(np.r_[np.linspace(0, 8 * T, 40001), E[:, 0]])
    w = A.trace(p, zz, tt)
    q = [l for l in R.lines(f, j, c, dash=False) if l["width"] < 2]
    im = E[np.isin(E[:, 1], (1, 2)), 0] / T
    print(
        "(%s) from" % "def"[low.index(j)],
        zz,
        "curve off by %.2f, %.2f pt" % R.gap(q[0]["sub"], [np.c_[X(tt / T), Y(w[:, 0])]]),
        "impacts at",
        np.round(im, 2)[:12],
        "rests",
        np.round(E[E[:, 1] == 4, 0] / T, 3),
        "reversals",
        np.round(E[E[:, 1] == 3, 0] / T, 2)[:6],
        "| end after 550 periods:",
        A.fate_many(p, [zz], 400, 150)[0],
        "thick segments",
        len(
            [
                1
                for l in f.paths
                if l["stroke"] == "green" and l["width"] and abs(l["width"] - 3) < 0.1 and R.inside(f, j, l, 3)
            ]
        ),
    )
print("--- Figure 24")
f = R.Fig("survival.pdf")
w_ = (-0.95, 0.95, 1120, 0.25, 1.40, 840)
tz = A.first_zero_many(p, grid(-1, 1, 1000, -2.2, 2.2, 1100), 400)
tw = A.first_zero_many(p, grid(*w_), 1200)
np.savez("tmp/aud_zero.npz", tb=tz, tw=tw)
print(
    "box: zero within one period %.2f%%, median %.4f T, no zero in 400 periods %.4f%%; window: no zero after 1, 10, 100, 1000, 1200 periods"
    % (100 * (tz < 1).mean(), np.median(tz), 100 * (tz >= 400).mean()),
    np.round(100 * np.array([(tw >= n).mean() for n in (1, 10, 100, 1000, 1200)]), 4),
)
print(
    "frames",
    [tuple(round(float(v), 1) for v in a) for a in f.axes],
    "pictures",
    [(i["width"], i["height"]) for i in f.images],
)
a = f.axes[0]
Xt, Yt = f.ticks(0)
print(
    "ticks x",
    Xt,
    "y",
    Yt,
    "words",
    [(w[0], round(w[1], 1), round(w[2], 1)) for w in f.words if w[2] < a[3] + 20 and (w[1] < a[0] or w[2] > a[3])],
)
np.save("tmp/aud_ticks.npy", np.array(0))
