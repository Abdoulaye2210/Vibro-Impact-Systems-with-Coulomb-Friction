"""Figure 33(b): how far the colors of the basins at F = 3 depend on rounding: the same grid from the audit integrator, from states moved by 1e-15 to 1e-9,
and from the data of the figure; and the F = 50 motion of Figure 36 from the state that the figure was drawn from."""

import numpy as np, aud as A, readfig as R, time

T = 2 * np.pi
nx, nv = 398, 440
X = -1 + 2 * (np.arange(nx) + 0.5) / nx
V = -6.6 + 13.2 * (np.arange(nv) + 0.5) / nv
z = np.stack(np.meshgrid(X, V), -1).reshape(-1, 2)
p = A.par(F=3.0, f=0.4, R=2.0)
att = np.array([A.fixed(p, q)[0] for q in ((0.406442, -0.670759), (0.99348, 0.342954), (0.2598, 2.398388))])
t0 = time.time()


def fate(z, n=200):
    o, _ = A.strobe_many(p, z, n)
    d = np.array([np.hypot(*(o - a).T) for a in att])
    return d.argmin(0), d.min(0)


sub = np.arange(0, len(z), globals().get("STEP", 1))
a, da = fate(z[sub])
np.save("tmp/aud_F3.npy", a)
print(
    "audit integrator: shares %s %%, farthest from an attractor %.0e, %.0f s"
    % (np.round(100 * np.bincount(a, minlength=3) / len(a), 3), da.max(), time.time() - t0),
    flush=True,
)
D = np.load("../figures/data/basins_F3.npz")
fin = D["fin"].reshape(-1, 2)[sub]
c = np.array([np.hypot(*(fin - q).T) for q in att])
b = c.argmin(0)
print(
    "data of the figure: shares %s %%, farthest from an attractor %.0e; differs from the audit at %.2f %% of the states"
    % (np.round(100 * np.bincount(b, minlength=3) / len(b), 3), c.min(0).max(), 100 * (a != b).mean()),
    flush=True,
)
rng = np.random.default_rng(3)
for e in (1e-15, 1e-12, 1e-9, 1e-6):
    s = rng.choice(len(sub), 40000, replace=False)
    q, _ = fate(z[sub][s] + e * rng.choice([-1, 1], (len(s), 2)))
    print(
        "states moved by %.0e: %.2f %% of 40,000 change their attractor" % (e, 100 * (q != a[s]).mean()), flush=True
    )
# local boxes: share of the states whose 8 neighbors do not all have the same color
g = a.reshape(nv, nx) if len(sub) == len(z) else None
if g is not None:
    m = np.zeros((nv - 2, nx - 2), bool)
    [m.__ior__(g[1:-1, 1:-1] != g[1 + i : nv - 1 + i, 1 + j : nx - 1 + j]) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    print("share of the states with a neighbor of another color: %.1f %%" % (100 * m.mean()))
print("%.0f s" % (time.time() - t0))
print("--- Figure 36 (e), (f): F = 50")
import subprocess, sys

r = subprocess.run(
    [
        sys.executable,
        "-c",
        'import sys,os; sys.path.insert(0,"../figures"); os.chdir("../figures"); from common import *; o,_=vio.strobe(0.4/50,2.0/50,(0.0,0.0),1000,stop=False); np.save("tmp/z50.npy",o[-1]*50.0)',
    ],
    capture_output=True,
    text=True,
)
print(r.stderr[-300:]) if r.returncode else None
z0 = np.load("tmp/z50.npy")
P = A.par(F=50.0, f=0.4, R=2.0)
print(
    "state of the figure after 1,000 periods",
    z0,
    "; audit integrator from rest at the center:",
    A.Phi(P, (0.0, 0.0), 1000),
)
f = R.Fig("gallery2.pdf")
o = sorted(range(len(f.axes)), key=lambda i: (round(f.axes[i][2]), f.axes[i][0]))
i, j = o[-2], o[-1]
E = A.events(P, z0, T)
tt = np.unique(np.r_[np.linspace(0, T, 60001), E[:, 0]])
w = A.trace(P, z0, tt)
sx, sy = R.scale(f, i, "x"), R.scale(f, i, "y")
X = R.inv(sx, f.axes[i][0], f.axes[i][1])
Y = R.inv(sy, f.axes[i][3], f.axes[i][2])
C = np.c_[X(tt / T), Y(w[:, 0])]
ln = [
    s
    for l in f.paths
    if l["stroke"] == "black"
    and l["width"]
    and l["width"] > 0.6
    and R.inside(f, i, l, 3)
    and l["dash"] in ("[] 0", "", None)
    for s in l["sub"]
    if len(s) > 100
]
V = np.vstack(ln)
print("(e) curve: vertices %d, farthest from the recomputed motion %.2f pt" % (len(V), R.seg_dist(V, C).max()))
im = E[(E[:, 1] == 1) | (E[:, 1] == 2)]
rv = E[E[:, 1] == 3]
print(
    "    impacts %d (right %d, left %d), reversals %d, rests %d"
    % (len(im), (im[:, 1] == 1).sum(), (im[:, 1] == 2).sum(), len(rv), (E[:, 1] >= 4).sum() - (E[:, 1] == 0).sum())
)
for nm, st, ev in (("triangles", "red", im), ("dots", "green", rv)):
    m = [R.center(q) for q in R.marks(f, i, st)] + [R.center(q) for q in R.marks(f, i, None, st) if q["stroke"] != st]
    m = np.array(sorted({(round(float(sx(a)), 4), round(float(sy(b)), 3)) for a, b in m}))
    e = np.c_[ev[:, 0] / T, ev[:, 2]]
    print(
        "    %s: %d drawn, largest distance to an event %.4f, largest distance of an event to a mark %.4f"
        % (nm, len(m), max(np.abs(e - q).max(1).min() for q in m), max(np.abs(m - q).max(1).min() for q in e))
    )
sX, sY = R.scale(f, j, "x"), R.scale(f, j, "y")
X = R.inv(sX, f.axes[j][0], f.axes[j][1])
Y = R.inv(sY, f.axes[j][3], f.axes[j][2])
ln = [
    s
    for l in f.paths
    if l["stroke"] == "black"
    and l["width"]
    and l["width"] > 0.6
    and R.inside(f, j, l, 3)
    and l["dash"] in ("[] 0", "", None)
    for s in l["sub"]
    if len(s) > 30
]
V = np.vstack(ln)
w2 = []
k = 0
for a, b in zip(np.r_[0, E[:-1, 0]], E[:, 0]):
    s = np.linspace(a + 1e-12, b - 1e-12, 4000)
    w2.append(A.trace(P, z0, s)) if b - a > 1e-9 else None
C = [np.c_[X(q[:, 0]), Y(q[:, 1])] for q in w2]
d = np.min([R.seg_dist(V, q) for q in C], axis=0)
print("(f) trajectory: vertices %d, farthest %.2f pt (99%% %.2f)" % (len(V), d.max(), np.quantile(d, 0.99)))
o, _ = A.strobe(P, z0, 6000)
D = [np.abs(o[m:] - o[:-m]).max(1).min() for m in range(1, 400)]
print(
    "    recurrence: smallest distance of a state to one of the next 399, over 6,000 periods: %.1e; the last state repeats within 400 periods: %s"
    % (min(D), bool((np.abs(o[-401:-1] - o[-1]).max(1) < 1e-8).any()))
)
a = np.array(z0)
g = []
for k in range(2000):
    b = a + np.array([1e-9, 0])
    a2, b2 = A.Phi(P, a), A.Phi(P, b)
    g.append(np.log(max(np.hypot(*(b2 - a2)), 1e-300) / 1e-9))
    a = a2
print(
    "    mean logarithm of the growth of a small horizontal separation over one period: %.3f (median %.3f)"
    % (np.mean(g), np.median(g))
)
