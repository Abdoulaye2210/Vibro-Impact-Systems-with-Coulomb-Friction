"""Figure 36(f): the trajectory of the F = 50 motion, piece by piece."""

import numpy as np, aud as A, readfig as R

T = 2 * np.pi
z0 = np.load("tmp/z50.npy")
P = A.par(F=50.0, f=0.4, R=2.0)
f = R.Fig("gallery2.pdf")
o = sorted(range(len(f.axes)), key=lambda i: (round(f.axes[i][2]), f.axes[i][0]))
j = o[-1]
sX, sY = R.scale(f, j, "x"), R.scale(f, j, "y")
X = R.inv(sX, f.axes[j][0], f.axes[j][1])
Y = R.inv(sY, f.axes[j][3], f.axes[j][2])
E = A.events(P, z0, T)
W = set(round(l["width"], 2) for l in f.paths if l["stroke"] == "black" and l["width"])
print("widths of black lines", sorted(W))
a = f.axes[j]
L = [
    l
    for l in f.paths
    if l["stroke"] == "black"
    and l["fill"] is None
    and l["width"]
    and abs(l["width"] - 0.7) < 0.03
    and l["dash"] in ("[] 0", "", None)
    and l["rect"].x0 > a[0] - 3
    and l["rect"].x1 < a[1] + 3
    and l["rect"].y0 > a[2] - 3
    and l["rect"].y1 < a[3] + 3
]
V = np.vstack([s for l in L for s in l["sub"] if len(s) > 1])
C = []
b = np.r_[0, E[:, 0]]
for u, v in zip(b[:-1], b[1:]):
    if v - u > 1e-9:
        s = u + (v - u) * np.linspace(1e-9, 1 - 1e-9, 3000)
        C.append(A.trace(P, z0, s))
C = [np.c_[X(q[:, 0]), Y(q[:, 1])] for q in C]
d = np.min([R.seg_dist(V, q) for q in C], axis=0)
dn = np.vstack(C)[::10]
k = np.min([R.seg_dist(dn, s) for l in L for s in l["sub"] if len(s) > 1], axis=0)
print(
    "pieces of the line",
    sum(len(l["sub"]) for l in L),
    "vertices",
    len(V),
    "; farthest vertex from the recomputed trajectory %.2f pt; farthest point of the trajectory from the line %.2f pt"
    % (d.max(), k.max()),
    "; largest speed %.2f" % max(np.abs(sY(q[:, 1])).max() for q in C),
)
for l in L:
    for s in l["sub"]:
        if len(s) > 1:
            q = np.min([R.seg_dist(s, c) for c in C], axis=0)
            if q.max() > 0.5:
                print(
                    "   off: vertices",
                    len(s),
                    "from",
                    np.round([float(sX(s[0, 0])), float(sY(s[0, 1]))], 3),
                    "to",
                    np.round([float(sX(s[-1, 0])), float(sY(s[-1, 1]))], 3),
                    "distance %.1f pt" % q.max(),
                    l["width"],
                    l["dash"],
                )
