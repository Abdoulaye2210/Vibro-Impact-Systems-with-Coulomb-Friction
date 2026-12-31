"""Figure 7: one motion and one small square of states for each regime; shares of the regimes."""

import numpy as np, aud as A, readfig as R, time

T = A.T
pi = np.pi
f = R.Fig("regimes.pdf")
p = A.par(0.4, 2.0)
a = np.arccos(0.4)
print("words:", [(w[0], round(w[1]), round(w[2])) for w in f.words if R.num(w[0]) is None])
st = [(0.3675, 0.1059), (-0.1559, 1.6164), (0.7421, 0.8611), (0.2502, -1.7308)]
sxL = R.scale(f, 6, "x")
sxR = R.scale(f, 7, "x")
for i, z in enumerate(st):
    k = 2 * i
    sy = R.scale(f, k, "y")
    X = R.inv(sxL, f.axes[6][0], f.axes[6][1])
    Y = R.inv(sy, f.axes[k][3], f.axes[k][2])
    E = A.events(p, z, T)
    tt = np.unique(np.r_[np.linspace(0, T, 20001), E[:, 0]])
    o = A.trace(p, z, tt)
    q = [l for l in R.lines(f, k, "blue", dash=False)][0]
    print(
        "(%s) from" % "abcd"[i],
        z,
        "curve off by %.2f, %.2f pt" % R.gap(q["sub"], [np.c_[X(tt / T), Y(o[:, 0])]]),
        "| events:",
        [(A.KIND[int(e[1])], round(e[0] / T, 4), round(e[2], 3)) for e in E][:9],
    )
    print(
        "     marks",
        [
            (q["fill"], tuple(np.round((float(sxL(R.center(q)[0])), float(sy(R.center(q)[1]))), 3)))
            for q in R.marks(f, k, "black")
        ],
        " rests",
        [
            tuple(np.round((sxL(s[0, 0]), sxL(s[-1, 0]), sy(s[0, 1])), 4))
            for l in f.paths
            if l["width"] and abs(l["width"] - 3) < 0.1 and R.inside(f, k, l, 3)
            for s in l["sub"]
        ],
    )
    k = 2 * i + 1
    sy = R.scale(f, k, "y")
    w0 = A.Phi(p, z)
    g, D = A.regime_many(p, [z])
    J = A.jac(p, z, h=1e-6) if i < 2 else None
    for q in f.paths:
        if not R.inside(f, k, q, 1.0) or R.is_tick(f, k, q):
            continue
        s = np.concatenate(q["sub"])
        u = np.c_[sxR(s[:, 0]), sy(s[:, 1])]
        if q["stroke"] == "black" and q["dash"] not in ("[] 0", "", None):
            print("     dashed square: corners", np.round([u.min(0), u.max(0)], 3).tolist())
        if q["stroke"] == "red" or q["fill"] == "red":
            e = np.linspace(-1, 1, 401)
            B = np.vstack(
                [
                    np.c_[e, -np.ones(401)],
                    np.c_[np.ones(401), e],
                    np.c_[e[::-1], np.ones(401)],
                    np.c_[-np.ones(401), e[::-1]],
                ]
            )
            im, _ = A.strobe_many(p, np.array(z) + 0.01 * B, 1)
            im = (im - w0) * 100
            X2 = R.inv(sxR, f.axes[7][0], f.axes[7][1])
            Y2 = R.inv(sy, f.axes[k][3], f.axes[k][2])
            if np.ptp(im, 0).max() < 1e-6:
                print(
                    "     image: one point; drawn as a mark of %.1f pt at" % np.ptp(s[:, 0]),
                    np.round([sxR(R.center(q)[0]), sy(R.center(q)[1])], 3),
                )
                continue
            ar = lambda P: 0.5 * abs(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
            print(
                "     image: drawn outline off by %.2f, %.2f pt"
                % R.gap(q["sub"], [np.c_[X2(im[:, 0]), Y2(im[:, 1])]]),
                "area of the drawn image / area of the square %.4f, recomputed %.4f" % (ar(u) / 4, ar(im) / 4),
            )
    print(
        "     regime",
        g,
        "factor of the area from the reversals",
        D,
        "" if J is None else "det D Phi %.6f" % np.linalg.det(J),
    )
print(
    "window begins at (pi-a)/2pi = %.4f, left wall released at (2pi-a)/2pi = %.4f"
    % ((pi - a) / 2 / pi, (2 * pi - a) / 2 / pi)
)
n1, n2 = 1400, 1540
x = -1 + (np.arange(n1) + 0.5) * 2 / n1
v = -2.2 + (np.arange(n2) + 0.5) * 4.4 / n2
X, V = np.meshgrid(x, v)
t0 = time.time()
g, D = A.regime_many(p, np.c_[X.ravel(), V.ravel()])
print(
    "shares of the regimes a, b, c, d in percent:",
    np.round(100 * np.bincount(g, minlength=4) / len(g), 3),
    "largest factor on (b) %.4f" % D[g == 1].max(),
    "3/7 = %.4f" % (3 / 7),
    "%.1f s" % (time.time() - t0),
)
np.savez_compressed("tmp/aud_regimes.npz", g=g.reshape(n2, n1).astype(np.int8), D=D.reshape(n2, n1))
