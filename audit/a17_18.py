"""Figure 17: alignment index.  Figure 20: washboard, area against the gap (drawn data against Table 7), reduced map at (0.3, 50)."""

import numpy as np, aud as A, readfig as R, orb as O, time
from scipy.optimize import brentq
from scipy.spatial import cKDTree

pi = np.pi
T = 2 * pi
p = A.par(0.4, 2.0)
z = A.fixed(p, (0.10028, 0.541943))[0]
print("matrices of the events against differences:", np.abs(A.tangent(p, z) - A.jac(p, z, h=1e-6)).max())
f = R.Fig("sali.pdf")
print(
    "frames",
    [tuple(round(float(v), 1) for v in a) for a in f.axes],
    "pictures",
    [(im["width"], im["height"], [round(v, 1) for v in im["bbox"]]) for im in f.images],
)
i0 = int(np.argmax([im["width"] * im["height"] for im in f.images]))
k = 0
sx = R.scale(f, k, "x")
sy = R.scale(f, k, "y")
R.MAP = False
im, _, _ = R.picture(f, i0)
R.MAP = True
px, py = R.pixel_xy(f, i0, sx, sy, im.shape)
print(
    "picture of",
    im.shape,
    "x",
    px[0],
    px[-1],
    "v",
    py[0],
    py[-1],
    "circle at",
    [
        tuple(np.round((float(sx(R.center(q)[0])), float(sy(R.center(q)[1]))), 4))
        for q in R.marks(f, 0, "black", "white")
    ],
)
# classes of the colors from the color bar itself
cls, lab = R.color_bar(f)
print("color bar labels", lab, "classes", [(c, round(l, 3), round(h, 3)) for c, l, h in cls])
n1, n2 = 640, 420
X = np.linspace(0.01, 0.20, n1)
V = np.linspace(0.500, 0.612, n2)
XX, VV = np.meshgrid(X, V)
t0 = time.time()
s = A.sali_many(p, np.c_[XX.ravel(), VV.ravel()], 1000).reshape(n2, n1)
print("index recomputed in %.0f s; share with a zero of the velocity %.4f" % (time.time() - t0, (s < 0).mean()))
np.save("tmp/aud_sali.npy", s)
ix = np.clip(((px - 0.01) / 0.19 * n1).astype(int), 0, n1 - 1)
iy = np.clip(((py - 0.5) / 0.112 * n2).astype(int), 0, n2 - 1)
S = s[np.ix_(iy, ix)]
print(
    "grid columns covered by the picture",
    ix.min(),
    ix.max(),
    "rows",
    iy.min(),
    iy.max(),
    "zero-free states outside it",
    int((s >= 0).sum() - (s[iy.min() : iy.max() + 1, ix.min() : ix.max() + 1] >= 0).sum()),
)
al = im[:, :, 3]
white = (al < 128) | (im[:, :, :3].min(2) > 250)
print(
    "white in the picture and a zero of the velocity in the audit agree on %.3f%% of the pixels"
    % (100 * (white == (S < 0)).mean()),
    "white share of the picture %.4f" % white.mean(),
)
m = (~white) & (S > 0)
ref = np.clip(np.log10(S[m]), -8, 0)
e, far = R.in_class(im[:, :, :3][m], cls, ref)
print(
    "the recomputed log10 lies in the class of the color on %.3f%% of the pixels; distance from the class: 99%% %.3f, 99.9%% %.3f; colors off those of the bar by at most %.1f; index below 1e-8 on %.4f%% of them"
    % (100 * (e < 0.004).mean(), *np.quantile(e, [0.99, 0.999]), far, 100 * (S[m] < 1e-8).mean()),
    "near A (within .01):",
    np.round(
        np.quantile(
            ref[np.hypot(px[None].repeat(len(py), 0)[m] - z[0], py[:, None].repeat(len(px), 1)[m] - z[1]) < 0.01],
            [0, 0.5, 1],
        ),
        2,
    ),
    " smallest values",
    np.round(np.quantile(ref, [0, 0.01, 0.05]), 2),
)
print("--- Figure 20")
f = R.Fig("washboard.pdf")
print("frames", [tuple(round(float(v), 1) for v in a) for a in f.axes])
k = 0
sy = R.scale(f, k, "y")
a = f.axes[k]
X_, _ = f.ticks(k)
xt = [t for t, _ in X_]
sx = lambda q: (np.asarray(q) - xt[0]) / (xt[-1] - xt[0]) * 3
print("(a) ticks of the angle in units of pi", np.round([sx(t) for t in xt], 3))
b0 = pi * 0.3 / 2
for l in f.paths:
    if l["stroke"] is None or l["fill"] is not None or not l["sub"]:
        continue
    s_ = np.vstack(l["sub"])
    m = (s_[:, 0] >= a[0] - 0.1) & (s_[:, 0] <= a[1] + 0.1) & (s_[:, 1] >= a[2] - 0.1) & (s_[:, 1] <= a[3] + 0.1)
    if m.sum() < 5 or R.is_tick(f, k, l):
        continue
    q = sx(s_[m, 0]) * pi
    v = sy(s_[m, 1])
    fit = {b: np.abs(v - np.cos(q) - b * q).max() for b in (0.0, b0, 0.9)}
    b_ = min(fit, key=fit.get)
    print("   %s dash %s: cos psi + b psi with b = %.4f, largest error %.4f" % (l["stroke"], l["dash"], b_, fit[b_]))
hill = np.arcsin(b0)
lev = np.cos(hill) + b0 * hill
other = brentq(lambda q: np.cos(q) + b0 * q - lev, pi, 2 * pi)
print(
    "   hilltop psi = %.4f pi, height %.4f; closes the well at %.4f pi" % (hill / pi, lev, other / pi),
    " drawn:",
    [
        (np.round(sx(l["sub"][0][:, 0]), 4).tolist(), round(float(sy(l["sub"][0][0, 1])), 4))
        for l in R.lines(f, k, "blue", dash=True)
    ],
    "plus sign at",
    [tuple(np.round((float(sx(R.center(q)[0])), float(sy(R.center(q)[1]))), 4)) for q in R.marks(f, k, "blue")],
    " minimum of the well at %.4f pi" % ((pi - hill) / pi),
)
