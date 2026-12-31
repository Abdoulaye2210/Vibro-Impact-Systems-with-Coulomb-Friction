"""Figures 33 to 36 and 38, Table 27."""

import numpy as np, aud as A, readfig as R, orb as O, time
from scipy.optimize import brentq
from scipy.spatial import cKDTree

pi = np.pi
T = 2 * pi
f_ = 0.4
P = lambda F: A.par(F=F, f=f_, R=2.0)


def motion_check(f, k, F, z, n, c, unit=T, tol=""):
    p = P(F)
    sx = R.scale(f, k, "x")
    sy = R.scale(f, k, "y")
    a = f.axes[k]
    X = R.inv(sx, a[0], a[1])
    Y = R.inv(sy, a[3], a[2])
    E = A.events(p, z, n * T)
    tt = np.unique(np.r_[np.linspace(0, n * T, 60001), E[:, 0]])
    w = A.trace(p, z, tt)
    q = [l for l in R.lines(f, k, c, dash=False) if l["width"] < 2]
    g = R.gap([s for l in q for s in l["sub"]], [np.c_[X(tt / unit), Y(w[:, 0])]])
    im = E[np.isin(E[:, 1], (1, 2))]
    rv = E[E[:, 1] == 3]
    m = [
        (float(sx(R.center(q_)[0])) * unit, float(sy(R.center(q_)[1])), q_["fill"])
        for q_ in R.marks(f, k, "black")
        if q_["fill"] in ("red", "green")
    ]
    mr = [v for v in m if v[2] == "red"]
    mg = [v for v in m if v[2] == "green"]
    er = max([min(abs(v[0] - e[0]) + abs(v[1] - e[2]) for e in im) for v in mr] or [0])
    eg = max([min(abs(v[0] - e[0]) + abs(v[1] - e[2]) for e in rv) for v in mg] or [0])
    return (
        "curve off by %.2f, %.2f pt; impacts %d (right %d, left %d), triangles %d (error %.4f); reversals %d, dots %d (error %.4f); rests %d"
        % (
            g
            + (
                len(im),
                (im[:, 1] == 1).sum(),
                (im[:, 1] == 2).sum(),
                len(mr),
                er,
                len(rv),
                len(mg),
                eg,
                (E[:, 1] == 4).sum(),
            )
        )
    )


def plane_check(f, k, F, z, c):
    p = P(F)
    sx = R.scale(f, k, "x")
    sy = R.scale(f, k, "y")
    a = f.axes[k]
    X = R.inv(sx, a[0], a[1])
    Y = R.inv(sy, a[3], a[2])
    E = A.events(p, z, T)
    tt = np.unique(np.r_[np.linspace(0, T, 400001), E[:, 0] + 1e-9, E[:, 0] - 1e-9])
    tt = tt[(tt >= 0) & (tt <= T)]
    w = A.trace(p, z, tt)
    V = np.vstack([s for l in R.lines(f, k, c, dash=False, minsize=1.0) if l["width"] < 2 for s in l["sub"]])
    return "trajectory: farthest vertex %.2f pt, start at %s" % (
        cKDTree(np.c_[X(w[:, 0]), Y(w[:, 1])]).query(V)[0].max(),
        [
            (round(float(sx(R.center(q)[0])), 4), round(float(sy(R.center(q)[1])), 4))
            for q in R.marks(f, k, "black", "white")
        ],
    )


def data(F, z, h=1e-6):
    p = P(F)
    z, e = A.fixed(p, z, h=h)
    J = A.jac(p, z, h=h)
    g, D = A.regime_many(p, [z])
    E = A.events(p, z, T)
    return z, e, np.linalg.eigvals(J), np.linalg.det(J), D[0], [(E[:, 1] == i).sum() for i in (1, 2, 3, 4)]


print("--- Table 27")
TB = [
    (1.5, (0.627567, -0.118384)),
    (3.0, (0.406442, -0.670759)),
    (3.0, (0.199179, -1.400233)),
    (4.5, (0.215619, -0.829305)),
    (6.0, (0.026747, -0.481606)),
    (12.0, (0.474484, -0.910229)),
    (12.0, (0.786177, -1.021618)),
]
Zs = []
for F, z in TB:
    r = data(F, z)
    Zs.append(r[0])
    print(
        "   F = %4.1f state (%.6f, %.6f) closure %.0e multipliers %s det %.6f, product of the reversal factors %.6f, impacts %d+%d reversals %d rests %d"
        % ((F,) + tuple(r[0]) + (r[1], np.round(r[2], 4), r[3], r[4]) + tuple(r[5]))
    )
print("--- Figure 33")
f = R.Fig("forcing.pdf")
k = 0
a = f.axes[0]
sx = R.scale(f, 0, "x")
sy = R.scale(f, 0, "y")
s1 = lambda F: np.arcsin(np.clip(pi * f_ / 2 / F, 0, 1))
s2 = lambda F: pi - s1(F)
ms = lambda F, i: O.minspeed(f_ / F, 2 / F, O.sym(f_ / F, 2 / F, i))
F1 = brentq(lambda F: ms(F, 1), 1.5, 2.2, xtol=1e-12)
F2 = brentq(lambda F: min(ms(F, 2), O.sym(f_ / F, 2 / F, 2)[1]), 1.0, 1.5, xtol=1e-12)


def half(F):
    b, kk = f_ / F, 2 / F
    a_, w, c, _ = O.sym(b, kk, 1)
    return np.trace(np.diag([1.0, 1.0]) @ O.step(-1, b, kk, a_, w, a_ + pi))


Fp = brentq(lambda F: half(F) + 2, 0.8, 1.1, xtol=1e-13)
p = P(1.0)
E = A.events(p, A.fixed(p, (0.10028, 0.541943))[0], T)
y1, _ = O.solve(0.4, 2.0, [E[0, 0], abs(E[0, 3]), E[1, 0], abs(E[1, 3])])
br = {}
for seq in (np.linspace(1, Fp + 2e-4, 400), np.linspace(1, 1.0512, 400)):
    y = y1.copy()
    for F in seq:
        y, e = O.solve(f_ / F, 2 / F, y)
        br[F] = (y.copy(), O.minspeed(f_ / F, 2 / F, y))
FF = np.array(sorted(br))
m = np.array([br[F][1] for F in FF])
y = br[FF[-1]][0]
Fe = brentq(lambda F: O.minspeed(f_ / F, 2 / F, O.solve(f_ / F, 2 / F, y)[0]), 1.045, 1.055, xtol=1e-12)
print(
    "fold %.4f, pitchfork %.4f, end of the pair %.4f, end of S1 %.4f (smallest speed zero), end of S2 %.4f (speed at the wall %.1e)"
    % (pi * f_ / 2, Fp, Fe, F1, F2, O.sym(f_ / F2, 2 / F2, 2)[1])
)
ref = {
    "black": s1,
    "red": s2,
    "blue": lambda F: np.interp(F, FF, [br[q][0][0] for q in FF]),
    "green": lambda F: np.interp(F, FF, [br[q][0][2] - pi for q in FF]),
}
for l in R.lines(f, 0):
    s = np.vstack(l["sub"])
    x, y_ = sx(s[:, 0]), sy(s[:, 1])
    if np.ptp(s[:, 0]) < 0.01:
        print("   vertical", l["stroke"], l["dash"], "at %.4f" % x[0])
        continue
    mm = (x > FF[0]) & (x < FF[-1]) if l["stroke"] in ("blue", "green") else np.ones(len(x), bool)
    print(
        "   %s dash %s: F from %.4f to %.4f, phase off by %.4f"
        % (l["stroke"], l["dash"], x.min(), x.max(), np.abs(y_ - ref[l["stroke"]](x))[mm].max())
    )
print(
    "   marks",
    [
        (q["stroke"], q["fill"], round(float(sx(R.center(q)[0])), 4), round(float(sy(R.center(q)[1])), 4))
        for q in R.marks(f, 0)
    ],
)
print(
    "   S1 elliptic between the fold and the pitchfork:",
    all(abs(half(F)) < 2 for F in (0.64, 0.7, 0.8, 0.9)),
    " saddle beyond:",
    all(abs(half(F)) > 2 for F in (0.94, 1.0, 1.3, 1.8)),
    " pair elliptic:",
    all(abs(O.trace(f_ / F, 2 / F, br[F][0])) < 2 for F in FF[2:-1]),
)
src = open("a19_22.py").read()
exec(src[src.index("def grid") : src.index("p=A.par(.4,2.); print('--- Figure 23')")])
p = P(3.0)
G = grid(-1, 1, 398, -6.6, 6.6, 440)
t0 = time.time()
fin, fz = A.strobe_many(p, G, 200)
at = [data(3.0, z)[0] for z in ((0.406442, -0.670759), (0.993480, 0.342954), (0.259800, 2.398388))]
D = np.array([np.abs(fin - a_).max(1) for a_ in at])
w = D.argmin(0)
print(
    "(b) states without a zero in 200 periods %d, not within 1e-6 of an attractor %d, shares %s, %.0f s"
    % (
        (fz == 0).sum(),
        (D.min(0) > 1e-6).sum(),
        np.round(100 * np.bincount(w, minlength=3) / len(w), 2),
        time.time() - t0,
    )
)
j = [i for i in range(len(f.axes)) if f.axes[i][2] > f.axes[0][3]][0]
sX = R.scale(f, j, "x")
sY = R.scale(f, j, "y")
im, ix, iy = look(f, 0, sX, sY, -1, 1, 398, -6.6, 6.6, 440)
c = im[:, :, :3].astype(int)
K = np.where(
    (c[:, :, 2] > 200) & (c[:, :, 0] < 60),
    0,
    np.where((c[:, :, 0] > 200) & (c[:, :, 2] < 60), 1, np.where((c[:, :, 1] > 100) & (c[:, :, 2] < 60), 2, -1)),
)
print(
    "    colors agree with the recomputed basins on %.4f%% of the pixels"
    % (100 * (K == w.reshape(440, 398)[np.ix_(iy, ix)]).mean()),
    "marks",
    [
        (q["fill"], round(float(sX(R.center(q)[0])), 4), round(float(sY(R.center(q)[1])), 4))
        for q in R.marks(f, j, "black", "white")
    ],
    "attractors",
    np.round(at, 6).tolist(),
)
for z in at:
    r = data(3.0, z, h=2e-7)
    print(
        "    attractor",
        np.round(r[0], 6),
        "closure %.0e" % r[1],
        "multipliers",
        np.round(r[2], 6),
        "moduli",
        np.round(np.abs(r[2]), 6),
        "det %.6f" % r[3],
        "impacts, reversals, rests",
        r[5],
    )
j = [i for i in range(len(f.axes)) if f.axes[i][2] > f.axes[0][3]][1]
sx = R.scale(f, j, "x")
sy = R.scale(f, j, "y")
a = f.axes[j]
X = R.inv(sx, a[0], a[1])
Y = R.inv(sy, a[3], a[2])
for z, c in zip(at, ("blue", "red", "olive")):
    E = A.events(p, z, T)
    tt = np.unique(np.r_[np.linspace(0, T, 40001), E[:, 0]])
    w_ = A.trace(p, z, tt)
    q = [l for l in R.lines(f, j, c, dash=False) if l["width"] < 2]
    r = [
        (round(float(sx(s[0, 0])), 4), round(float(sx(s[-1, 0])), 4))
        for l in f.paths
        if l["stroke"] == c and l["width"] and abs(l["width"] - 3) < 0.1 and R.inside(f, j, l, 3)
        for s in l["sub"]
    ]
    print(
        "(c) %s off by %.2f, %.2f pt; rest" % ((c,) + R.gap(q[0]["sub"], [np.c_[X(tt / T), Y(w_[:, 0])]])),
        [(round(x_ / T, 4), round(y_ / T, 4)) for x_, y_ in zip(E[E[:, 1] == 4, 0], E[E[:, 1] == 6, 0])],
        "drawn",
        r,
    )
print("--- Figure 34")
f = R.Fig("coexist.pdf")
fr = sorted(range(len(f.axes)), key=lambda i: (round(f.axes[i][2]), f.axes[i][0]))
col = sorted(set(l["stroke"] for l in f.paths if l["stroke"] and l["width"] and 1.0 < l["width"] < 2))
for (i, j), z, c, l in zip((fr[:2], fr[2:]), (Zs[1], Zs[2]), ("blue", "#bf00bf"), ("ab", "cd")):
    if R.scale(f, i, "x") is None:
        f_x = fr[2]
    sxx = R.scale(f, fr[2], "x")
    # the upper frames have no numbers on the time axis: same width as the lower ones
    old = R.scale
    R.scale = lambda F_, k_, ax, **kw: old(
        F_, (fr[2] if k_ == fr[0] else fr[3] if k_ == fr[1] else k_) if ax == "x" else k_, ax, **kw
    )
    print("(%s)" % l[0], motion_check(f, i, 3.0, z, 2, c))
    print("(%s)" % l[1], plane_check(f, j, 3.0, z, c))
    R.scale = old
print("--- Figure 35")
f = R.Fig("gallery1.pdf")
fr = sorted(range(len(f.axes)), key=lambda i: f.axes[i][2])
old = R.scale
R.scale = lambda F_, k_, ax, **kw: old(F_, fr[-1] if ax == "x" else k_, ax, **kw)
for i, F, z in zip(fr, (1.5, 3.0, 4.5), (Zs[0], Zs[1], Zs[3])):
    print("F = %.1f:" % F, motion_check(f, i, F, z, 4, "blue"))
R.scale = old
print("--- Figure 36")
f = R.Fig("gallery2.pdf")
fr = sorted(range(len(f.axes)), key=lambda i: (round(f.axes[i][2]), f.axes[i][0]))
z50 = A.strobe(P(50.0), (0.0, 0.0), 1000)[0][-1]
print("F = 50 after 1000 periods from rest at the center:", z50)
for r_, (F, z, n, c) in enumerate(((6.0, Zs[4], 2, "blue"), (12.0, Zs[5], 1, "blue"), (50.0, z50, 1, "black"))):
    i, j = fr[2 * r_], fr[2 * r_ + 1]
    R.scale = lambda F_, k_, ax, **kw: old(F_, fr[5] if (ax == "x" and k_ in (fr[1], fr[3], fr[5])) else k_, ax, **kw)
    try:
        print("F = %g:" % F, motion_check(f, i, F, z, n, c))
        print("       ", plane_check(f, j, F, z, c))
    except Exception as ex:
        print("F = %g failed" % F, repr(ex))
R.scale = old
print("--- Figure 38")
f = R.Fig("gkr.pdf")
k = 0
sx = R.scale(f, 0, "x")
sy = R.scale(f, 0, "y")
x0 = lambda b, i: O.state(b, 20.0, O.sym(b, 20.0, i))[0]
for l in f.paths:
    if (
        l["stroke"] not in ("black", "red")
        or l["fill"] is not None
        or not l["sub"]
        or l["rect"].x0 < f.axes[0][0] - 2
        or l["rect"].x1 > f.axes[0][1] + 2
        or R.is_tick(f, 0, l)
    ):
        continue
    s = np.vstack(l["sub"])
    if len(s) < 4:
        if len(s) == 2 and abs(s[0, 1] - s[1, 1]) < 0.01:
            print("   (a) horizontal", l["stroke"], l["dash"], "at %.3f" % sy(s[0, 1]))
        continue
    b, v = sx(s[:, 0]), sy(s[:, 1])
    r = np.array([x0(min(max(q, 1e-9), 2 / pi - 1e-13), 1 if l["stroke"] == "black" else 2) for q in b])
    print(
        "   (a) %s dash %s: f from %.4f to %.4f, position off by %.4f"
        % (l["stroke"], l["dash"], b.min(), b.max(), np.abs(v - r).max())
    )
for q in R.marks(f, 0):
    if q["fill"] == "white":
        b, v = float(sx(R.center(q)[0])), float(sy(R.center(q)[1]))
        i = 1 if q["stroke"] == "black" else 2
        z, e = A.fixed(A.par(b, 20.0), O.state(b, 20.0, O.sym(b, 20.0, i)))
        assert abs(z[0] - v) < 2e-3, (b, v, z, i)
    else:
        print(
            "   mark",
            q["stroke"],
            q["fill"],
            round(float(sx(R.center(q)[0])), 4),
            round(float(sy(R.center(q)[1])), 4),
        )
print(
    "   circles",
    len(R.marks(f, 0, fill="white")),
    "agree with fixed points of the audit integrator; at the fold x = %.4f" % x0(2 / pi - 1e-13, 1),
)
k = 1
sx = R.scale(f, 1, "x")
sy = R.scale(f, 1, "y")
mu = lambda b: (lambda t: t / 2 + np.sqrt(max(t * t / 4 - 1, 0)))(O.trace(b, 20.0, O.sym(b, 20.0, 2)))
l = [l for l in f.paths if l["stroke"] == "red" and l["fill"] is None and l["rect"].x0 > f.axes[1][0] - 2][0]
s = np.vstack(l["sub"])
b, v = sx(s[:, 0]), sy(s[:, 1])
print(
    "   (b) f from %.4f to %.4f, multiplier off by %.5f"
    % (b.min(), b.max(), max(abs(v[i] - mu(min(max(b[i], 1e-9), 2 / pi - 1e-13))) for i in range(len(b)))),
    "at .6: %.6f and %.6f" % (mu(0.6), 1 / mu(0.6)),
    "marks",
    [(q["fill"], round(float(sx(R.center(q)[0])), 4), round(float(sy(R.center(q)[1])), 4)) for q in R.marks(f, 1)],
    "integrator",
    np.sort(
        np.linalg.eigvals(
            A.tangent(A.par(0.6, 20.0), A.fixed(A.par(0.6, 20.0), O.state(0.6, 20.0, O.sym(0.6, 20.0, 2)))[0])
        )
    ),
)
