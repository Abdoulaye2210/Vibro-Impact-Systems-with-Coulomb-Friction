"""Figures 3, 4, 5."""

import numpy as np, aud as A, readfig as R

T = A.T
pi = np.pi
print("--- Figure 3")
f = R.Fig("forcing_windows.pdf")
x0, x1, y0, y1 = f.axes[0]
X, Y = f.ticks(0)
a = np.arccos(0.4)
print(
    "ticks on the time axis, in units of 2 pi:",
    [round(float((t - x0) / (x1 - x0) * 2 * pi), 4) for t, _ in X],
    "expected",
    np.round([0, a, pi - a, pi, pi + a, 2 * pi - a, 2 * pi], 4),
)
# vertical scale: the two outer ticks are -1 and 1
yt = [t for t, _ in Y]
sy = lambda q: 1 - 2 * (q - yt[0]) / (yt[-1] - yt[0])
sx = lambda q: (q - x0) / (x1 - x0) * 2 * pi
print("ticks on the force axis:", np.round([sy(t) for t in yt], 4))
for c in ("blue", "black"):
    for q in R.lines(f, 0, c, dash=False):
        for s in q["sub"]:
            t, v = sx(s[:, 0]), sy(s[:, 1])
            if np.ptp(v) < 1e-3:
                print("  horizontal line at", round(float(v[0]), 4), "over", np.round([t.min(), t.max()], 3))
                continue
            tt = np.linspace(t[0], t[-1], 2001)
            X_ = lambda u: x0 + u / (2 * pi) * (x1 - x0)
            Y_ = lambda u: yt[0] + (1 - u) * (yt[-1] - yt[0]) / 2
            print(
                "  %s line over phase %.4f..%.4f, |c| between %.3f and %.3f, off the cosine by %.2f, %.2f pt"
                % (
                    (c, t.min(), t.max(), np.abs(np.cos(tt)).min(), np.abs(np.cos(tt)).max())
                    + R.gap([s], [np.c_[X_(tt), Y_(np.cos(tt))]])
                )
            )
print(
    "  dashed lines at",
    [(q["stroke"], round(float(sy(q["sub"][0][0, 1])), 4)) for q in R.lines(f, 0, "red")],
    " circles at",
    [tuple(np.round((sx(R.center(q)[0]), sy(R.center(q)[1])), 4)) for q in R.marks(f, 0, fill="white")],
    " dotted verticals at",
    [round(float(sx(q["sub"][0][0, 0])), 4) for q in R.lines(f, 0, "black", dash=True)],
)
print("--- Figure 5")
f = R.Fig("solutions.pdf")
for k, F, zs, tend in (
    (0, 0.55, [((0, 1.5), "blue")], 12.0),
    (1, 1.2, [((-0.95, 0.95), "blue"), ((-0.95, 1.0), "red")], T),
):
    p = A.par(F=F, f=0.4, R=2.0)
    s0 = R.scale(f, k, "x")
    sy = R.scale(f, k, "y")
    X = R.inv(s0, f.axes[k][0], f.axes[k][1])
    Y = R.inv(sy, f.axes[k][3], f.axes[k][2])
    unit = s0(f.axes[k][1])
    per = tend / unit
    print(" frame", k, "time axis ends at", round(float(unit), 3), "one unit is", round(float(per), 4))
    for z, c in zs:
        E = A.events(p, z, tend)
        tt = np.unique(np.r_[np.linspace(0, tend, 20001), E[:, 0]])
        o = A.trace(p, z, tt)
        q = [l for l in R.lines(f, k, c, dash=False) if l["width"] < 2]
        print("  from", z, "curve off by %.2f, %.2f pt" % R.gap(q[0]["sub"], [np.c_[X(tt / per), Y(o[:, 0])]]))
        for e in E:
            print("     t=%.4f %-8s x=%.4f v=%.4f" % (e[0], A.KIND[int(e[1])], e[2], e[3]))
    print(
        "  thick segments:",
        [
            (
                l["stroke"],
                [tuple(np.round((s0(s[0, 0]) * per, s0(s[-1, 0]) * per, sy(s[0, 1])), 3)) for s in l["sub"]],
            )
            for l in f.paths
            if l["width"] and abs(l["width"] - 3) < 0.1 and R.inside(f, k, l, 3)
        ],
    )
    print(
        "  marks:",
        [
            (q["fill"], tuple(np.round((s0(R.center(q)[0]) * per, sy(R.center(q)[1])), 3)))
            for q in R.marks(f, k, "black")
        ],
    )
