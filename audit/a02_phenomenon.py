"""Figure 2: the two motions, and the plane of the states at the display point."""

import numpy as np, aud as A, readfig as R

f = R.Fig("phenomenon.pdf")
p = A.par(0.3, 10.0)
T = A.T
S1 = A.fixed(p, (1.2, 3.1))
# frames 0 and 2: (a) above, (b) below, (c) right (frame 1)
xb = R.scale(f, 2, "x")
for k, z, name, colr in ((0, (2.60, 3.10), "a", "blue"), (2, (0.239, 1.998), "b", "red")):
    sy = R.scale(f, k, "y")
    X = R.inv(xb, f.axes[2][0], f.axes[2][1])
    Y = R.inv(sy, f.axes[k][3], f.axes[k][2])
    tt = np.linspace(0, 9 * T, 40001)
    E = A.events(p, z, 9 * T)
    tt = np.unique(np.concatenate([tt, E[:, 0]]))
    o = A.trace(p, z, tt)
    q = R.lines(f, k, colr)[0]
    true = np.c_[X(tt / T), Y(o[:, 0])]
    g = R.gap(q["sub"], [true])
    w = [sy(l["sub"][0][0, 1]) for l in R.lines(f, k, "black", dash=True)]
    print(
        "(%s) from" % name,
        z,
        "largest distance between drawn and recomputed curve %.2f, %.2f pt; walls drawn at" % g,
        np.round(w, 4),
        "| first zero of the velocity at %.4f T" % A.first_zero(p, z, 2000),
        "| impacts in 9 T",
        int(((E[:, 1] == 1) | (E[:, 1] == 2)).sum()),
        "last impact at %.3f T" % (E[(E[:, 1] == 1) | (E[:, 1] == 2)][-1, 0] / T),
    )
z = (2.60, 3.10)
print("(a) first zero within 200,000 periods:", A.first_zero(p, z, 200000))
E = A.events(p, (0.239, 1.998), 400 * T)
i = (E[:, 1] == 1) | (E[:, 1] == 2)
print("(b) all impacts up to 400 T at", np.round(E[i, 0] / T, 3))
k = 1
sx = R.scale(f, k, "x")
sy = R.scale(f, k, "y")
print("S1", S1, "marks:")
for q in R.marks(f, k):
    c = R.center(q)
    print("   ", q["stroke"], q["fill"], "at (%.4f, %.4f)" % (sx(c[0]), sy(c[1])))
print("   dashed line at x =", [round(float(sx(l["sub"][0][0, 0])), 4) for l in R.lines(f, k, "black", dash=True)])
# the thick curve: invariant?
q = [l for l in R.lines(f, k, "black", dash=False)][0]
c = np.c_[sx(q["sub"][0][:, 0]), sy(q["sub"][0][:, 1])]
X = R.inv(sx, f.axes[k][0], f.axes[k][1])
Y = R.inv(sy, f.axes[k][3], f.axes[k][2])
im = np.array([A.Phi(p, z) for z in c])
print(
    "thick curve: %d points, image under Phi lies within %.2f pt of the drawn curve"
    % (len(c), R.seg_dist(np.c_[X(im[:, 0]), Y(im[:, 1])], q["sub"][0]).max()),
    "area inside %.4f" % abs(0.5 * np.sum(c[:-1, 0] * c[1:, 1] - c[1:, 0] * c[:-1, 1])),
    "closed",
    np.abs(c[0] - c[-1]).max(),
)
print("start of (a) inside the thick curve:", end=" ")


def inside(P, z):
    x, y = P[:, 0] - z[0], P[:, 1] - z[1]
    a = np.unwrap(np.arctan2(y, x))
    return abs(a[-1] - a[0]) > 3


print(inside(c, (2.6, 3.1)), " start of (b):", inside(c, (0.239, 1.998)))
# colored dots: the image of a dot has the same color
a, b, _ = R.picture(f, 0)
px, py = R.pixel_xy(f, 0, sx, sy, a.shape)
on = a[:, :, 3] > 200
col = a[:, :, :3].astype(int)
u, n = np.unique(col[on].reshape(-1, 3), axis=0, return_counts=True)
u = u[np.argsort(-n)]
n = np.sort(n)[::-1]
print("dots:", [(tuple(int(v) for v in x), int(m)) for x, m in zip(u[:12], n[:12])])
rng = np.random.default_rng(1)
for x in u[:12]:
    M = on & (np.abs(col - x).max(2) == 0)
    iy, ix = np.where(M)
    s = rng.choice(len(ix), min(400, len(ix)), replace=False)
    z = np.c_[px[ix[s]], py[iy[s]]]
    w = np.array([A.Phi(p, v) for v in z])
    ok = (w[:, 0] > px[0]) & (w[:, 0] < px[-1]) & (w[:, 1] > min(py)) & (w[:, 1] < max(py))
    iy, ix = np.where(M)
    d = np.array(
        [np.min(np.hypot((px[ix] - v[0]) / abs(px[1] - px[0]), (py[iy] - v[1]) / abs(py[1] - py[0]))) for v in w[ok]]
    )
    fz = A.first_zero_many(p, z, 2000)
    print(
        "   color",
        tuple(int(v) for v in x),
        "images in the frame",
        ok.sum(),
        "of",
        len(z),
        "distance to the same color, pixels: median %.1f, 95%% %.1f, max %.1f"
        % (np.median(d), np.quantile(d, 0.95), d.max()),
        "| no zero in 2,000 periods %.2f" % (fz >= 2000).mean(),
    )
