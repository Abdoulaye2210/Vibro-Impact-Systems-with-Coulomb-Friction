"""Figures 16 and 17: the island of A at the reference point."""

import numpy as np, aud as A, readfig as R, orb as O
from scipy.spatial import cKDTree

pi = np.pi
T = 2 * pi
p = A.par(0.4, 2.0)
z = A.fixed(p, (0.10028, 0.541943))[0]
J = A.jac(p, z, h=1e-6)
a, b, c, d = J[0, 0], J[0, 1], J[1, 0], J[1, 1]
Q = np.array([[c, (d - a) / 2], [(d - a) / 2, -b]])
Q = Q * np.sign(np.trace(Q))
w, V = np.linalg.eigh(Q)
u = V[:, 0] * np.sign(V[0, 0])
print(
    "A",
    z,
    "long axis",
    u,
    "axis ratio %.3f" % np.sqrt(w[1] / w[0]),
    "invariance of the form %.0e" % np.abs(J.T @ Q @ J - Q).max(),
)
N = 20000
g = np.linspace(0.05, 0.09, 161)
fz = A.first_zero_many(p, z + g[:, None] * u, N)
i = np.where(fz >= N)[0].max()
lo, hi = g[i], g[i] + (g[1] - g[0])
for _ in range(16):
    m = (lo + hi) / 2
    if A.first_zero(p, z + m * u, N) >= N:
        lo = m
    else:
        hi = m
dm = lo
print("edge of the island along this ray, coarse search: %.5f" % dm)
dm = float(np.load("../figures/data/edge.npz")["edge"])
print("edge used for the comparison with the figure %.8f" % dm)
f = R.Fig("island.pdf")
fr = [0.06, 0.13, 0.21, 0.29, 0.37, 0.45, 0.52, 0.585, 0.61, 0.635, 0.68, 0.74, 0.80, 0.86, 0.91, 0.955, 0.985]
cyc = [(0, 0, 255), (255, 0, 0), (0, 128, 0), (191, 0, 191), (0, 191, 191), (191, 191, 0)]
sx = R.scale(f, 0, "x")
sy = R.scale(f, 0, "y")
im, _, _ = R.picture(f, 0)
px, py = R.pixel_xy(f, 0, sx, sy, im.shape)
on = im[:, :, 3] > 200
col = im[:, :, :3].astype(int)
sc = np.array([px[1] - px[0], abs(py[1] - py[0])])
orb = [A.strobe(p, z + q * dm * u, 4000) for q in fr]
print("(a) seventeen orbits, zeros of the velocity within 4,000 periods:", [int(o[1]) for o in orb])
for j, cc in enumerate(cyc):
    iy, ix = np.where(on & (np.abs(col - np.array(cc)).max(2) <= 8))
    D = np.c_[px[ix], py[iy]]
    S = np.vstack([orb[i][0] for i in range(j, 17, 6)])
    print(
        "   color",
        cc,
        "pixels",
        len(D),
        "farthest from its orbits %.1f pixels; points of the orbits farthest from a pixel of the color %.1f (hidden under others possible)"
        % (cKDTree(S / sc).query(D / sc)[0].max(), np.quantile(cKDTree(D / sc).query(S / sc)[0], 0.999)),
    )
iy, ix = np.where(on & (np.ptp(col, 2) < 4) & (col[:, :, 0] > 100) & (col[:, :, 0] < 200))
D = np.c_[px[ix], py[iy]]
G = []
for q in (1.012, 1.03, 1.06, 1.10, 1.15):
    o, n = A.strobe(p, z + q * dm * u, 4000)
    G.append(o[:n])
    print("   outside, start at %.3f of the edge: first zero at %.3f T" % (q, A.first_zero(p, z + q * dm * u, 4000)))
G = np.vstack(G)
m = (G[:, 0] > px[0]) & (G[:, 0] < px[-1]) & (G[:, 1] > min(py)) & (G[:, 1] < max(py))
print(
    "   gray pixels",
    len(D),
    "farthest from the five orbits %.1f pixels" % cKDTree(G / sc).query(D / sc)[0].max(),
    "points in the frame",
    int(m.sum()),
)
print(
    "   circle at",
    [tuple(np.round((float(sx(R.center(q)[0])), float(sy(R.center(q)[1]))), 4)) for q in R.marks(f, 0)],
)
# (b) rotation numbers
L, vec = np.linalg.eig(J)
B = np.c_[vec[:, 0].real, -vec[:, 0].imag]


def rot(q, n=20000):
    o, k = A.strobe(p, z + q * dm * u, n)
    y = np.linalg.solve(B, (np.vstack([z + q * dm * u, o]) - z).T)
    th = np.unwrap(np.arctan2(y[1], y[0]))
    w = np.arange(1, n) / n
    g = np.exp(-1 / (w * (1 - w)))
    return abs(np.sum(g * np.diff(th)[1:]) / g.sum()) / T, k


fr2 = np.linspace(0.02, 0.995, 60)
rn = np.array([rot(q)[0] for q in fr2])
sx = R.scale(f, 1, "x")
sy = R.scale(f, 1, "y")
q = [l for l in R.lines(f, 1, "blue")][0]
s = q["sub"][0]
mk = np.array([[float(sx(R.center(m)[0])), float(sy(R.center(m)[1]))] for m in R.marks(f, 1, "blue", "white")])
print(
    "(b) rotation number %.6f at %.3f, %.6f at %.3f of the edge; line: largest error at its vertices %.2e; marks %d, largest error %.2e; green line at %.6f, 2/7 = %.6f; locked at 2/7 for d/dmax ="
    % (
        rn[0],
        fr2[0],
        rn[-1],
        fr2[-1],
        np.abs(sy(s[:, 1]) - np.interp(sx(s[:, 0]), fr2, rn)).max(),
        len(mk),
        np.abs(mk[:, 1] - np.interp(mk[:, 0], fr2, rn)).max(),
        sy(R.lines(f, 1, "green")[0]["sub"][0][0, 1]),
        2 / 7,
    ),
    np.round(fr2[np.abs(rn - 2 / 7) < 1e-7], 3),
)
# (c)
zz = z + 1.10 * dm * u
tz = A.first_zero(p, zz, 4000)
k = 2
sx = R.scale(f, k, "x")
sy = R.scale(f, k, "y")
X = R.inv(sx, f.axes[k][0], f.axes[k][1])
Y = R.inv(sy, f.axes[k][3], f.axes[k][2])
t0, t1 = float(sx(f.axes[k][0])), float(sx(f.axes[k][1]))
E = A.events(p, zz, t1 * T)
tt = np.unique(np.r_[np.linspace(t0 * T, t1 * T, 40001), E[(E[:, 0] > t0 * T), 0]])
w = A.trace(p, zz, np.r_[0, tt])[1:]
dr = {
    c: [
        s
        for l in f.paths
        if l["stroke"] == c
        and l["width"]
        and l["width"] < 2
        and l["fill"] is None
        and l["rect"].y0 > f.axes[k][2] - 5
        and l["rect"].x0 > f.axes[k][0] - 60
        and R.describe(l)["w"] > 20
        for s in l["sub"]
    ]
    for c in ("blue", "red")
}
print("(c) window t/T from %.2f to %.2f, first zero at %.4f T" % (t0, t1, tz))
for c, s_ in dr.items():
    V = np.vstack(s_)
    m = (V[:, 0] >= f.axes[k][0] - 0.01) & (V[:, 0] <= f.axes[k][1] + 0.01)
    V = V[m]
    print(
        "   %s from %.4f to %.4f, farthest vertex from the motion %.2f pt"
        % (c, sx(V[:, 0]).min(), sx(V[:, 0]).max(), R.seg_dist(V, np.c_[X(tt / T), Y(w[:, 0])]).max())
    )
e = E[E[:, 0] > t0 * T]
print("   events", [(A.KIND[int(x[1])], round(x[0] / T, 3)) for x in e if x[1] in (3, 4, 6)])
print(
    "   green dots at",
    [
        tuple(np.round((float(sx(R.center(m)[0])), float(sy(R.center(m)[1]))), 3))
        for m in R.marks(f, k, "black", "green")
    ],
    " thick segments",
    [
        tuple(np.round((sx(s[0, 0]), sx(s[-1, 0]), sy(s[0, 1])), 3))
        for l in f.paths
        if l["stroke"] == "green" and l["width"] and abs(l["width"] - 3) < 0.1
        for s in l["sub"]
    ],
)
