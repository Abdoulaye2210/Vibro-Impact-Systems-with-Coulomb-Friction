"""Figure 8: approach to the threshold."""

import numpy as np, aud as A, readfig as R

T = A.T
f = R.Fig("threshold.pdf")
P = lambda F: A.par(F=F, f=0.4, R=2.0)


def S1(F):
    """symmetric motion by Newton's method from the reference point, F in small steps"""
    z = np.array([0.343526, 0.775320])
    for q in np.linspace(1, F, 60):
        z, e = A.fixed(P(q), z)
    return z, e


def Afix(F):
    z = np.array([0.100280, 0.541943])
    for q in np.linspace(1, F, 30):
        z, e = A.fixed(P(q), z)
    return z, e


def curve(k, p, z, tend, sel, per=T):
    sx = R.scale(f, k, "x")
    sy = R.scale(f, k, "y")
    X = R.inv(sx, f.axes[k][0], f.axes[k][1])
    Y = R.inv(sy, f.axes[k][3], f.axes[k][2])
    E = A.events(p, z, tend)
    tt = np.unique(np.r_[np.linspace(0, tend, 40001), E[:, 0]])
    o = A.trace(p, z, tt)
    return R.gap(sel, [np.c_[X(tt / per), Y(o[:, 0])]]), E, sx, sy


for k, F, (z, e), name, c in ((0, 0.95, Afix(0.95), "A", "blue"), (2, 0.85, S1(0.85), "S1", "black")):
    p = P(F)
    q = [l for l in R.lines(f, k, c, dash=False)][0]
    g, E, sx, sy = curve(k, p, z, 4 * T, q["sub"])
    m = [(float(sx(R.center(q)[0])), float(sy(R.center(q)[1]))) for q in R.marks(f, k, "black", "red")]
    im = E[(E[:, 1] == 1) | (E[:, 1] == 2)]
    print(
        "F=%.2f %s at (%.6f, %.6f), closure %.0e, trace %.4f; curve off by %.2f, %.2f pt;"
        % ((F, name) + tuple(z) + (e, np.trace(A.jac(p, z))) + g),
        "impacts",
        len(im),
        "marks",
        len(m),
        "largest error of a mark in t/T %.4f" % max(min(abs(a - b / T) for b in im[:, 0]) for a, _ in m),
        "speeds never zero",
        not np.isin(E[:, 1], (3, 4, 5)).any(),
    )
    j = k + 1
    sx = R.scale(f, j, "x")
    sy = R.scale(f, j, "y")
    mk = [
        (q["stroke"], q["fill"], round(float(sx(R.center(q)[0])), 5), round(float(sy(R.center(q)[1])), 5))
        for q in R.marks(f, j)
    ]
    print("   mark in the state plane", mk)
    a, b, _ = R.picture(f, k // 2)
    px, py = R.pixel_xy(f, k // 2, sx, sy, a.shape)
    on = a[:, :, 3] > 200
    col = a[:, :, :3].astype(int)
    u, n = np.unique(col[on].reshape(-1, 3), axis=0, return_counts=True)
    u = u[np.argsort(-n)][:4]
    n = np.sort(n)[::-1][:4]
    iy, ix = np.where(on)
    dots = np.c_[px[ix], py[iy]]
    dc = col[iy, ix]
    for x, m_ in zip(u, n):
        D = dots[(dc == x).all(1)]
        best = []
        for d in (0.002, 0.004, 0.006, 0.008):
            r = []
            for dirn in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                o, _ = A.strobe(p, z + d * np.array(dirn), 1500)
                w = np.array(
                    [
                        np.min(np.hypot((o[:, 0] - q[0]) / (px[1] - px[0]), (o[:, 1] - q[1]) / (py[1] - py[0])))
                        for q in D[:: max(1, len(D) // 200)]
                    ]
                )
                r.append(np.quantile(w, 0.9))
            best.append((round(min(r), 1), ["+x", "+v", "-x", "-v"][int(np.argmin(r))]))
        print(
            "   color",
            tuple(int(t) for t in x),
            "dots",
            int(m_),
            "90% of the dots within ... pixels of the orbit started at .002, .004, .006, .008:",
            best,
        )
z64, _ = S1(0.64)
p = P(0.62)
E = A.events(p, z64, 400 * T)
fz = E[np.isin(E[:, 1], (3, 4, 5))][0]
print(
    "S1 at F=0.64:",
    z64,
    " first zero for F=0.62 at %.4f T" % (fz[0] / T),
    A.KIND[int(fz[1])],
    " pi f/2 = %.4f" % (np.pi * 0.2),
)
k = 4
qb = [l for l in R.lines(f, k, "black", dash=False)][0]
qr = [l for l in R.lines(f, k, "red", dash=False)][0]
g, _, sx, sy = curve(k, p, z64, 8 * T, [np.vstack([qb["sub"][0], qr["sub"][0]])])
s = qb["sub"][0]
print(
    "(e) curve off by %.2f, %.2f pt; black ends at t/T = %.4f, red begins at %.4f"
    % (g + (sx(s[-1, 0]), sx(qr["sub"][0][0, 0]))),
    "green line at",
    [round(float(sx(q["sub"][0][0, 0])), 4) for q in R.lines(f, k, "green", dash=True)],
    "marks",
    [tuple(np.round((sx(R.center(q)[0]), sy(R.center(q)[1])), 3)) for q in R.marks(f, k, "black", "red")],
    "impacts",
    [(A.KIND[int(e[1])], round(e[0] / T, 3)) for e in E if e[1] in (1, 2)],
)
last = E[(E[:, 0] > 390 * T) & (E[:, 0] <= 392 * T)]
print("   two periods at the end:", [(A.KIND[int(e[1])], round(e[0] / T % 1, 4), round(e[2], 4)) for e in last])
k = 5
sx = R.scale(f, k, "x")
sy = R.scale(f, k, "y")
X = R.inv(sx, f.axes[k][0], f.axes[k][1])
Y = R.inv(sy, f.axes[k][3], f.axes[k][2])
for c in ("black", "red"):
    D = [s for l in R.lines(f, k, c, dash=False, minsize=0) for s in l["sub"]]
    tt = np.unique(np.r_[np.linspace(0, 60 * T, 900001)])
    o = A.trace(p, z64, tt)
    m = tt < fz[0] if c == "black" else tt >= fz[0]
    Q = np.c_[X(o[m, 0]), Y(o[m, 1])]
    from scipy.spatial import cKDTree

    tr = cKDTree(Q)
    V = np.vstack(D)
    print("(f) %s: %d vertices, farthest from the motion %.2f pt" % (c, len(V), tr.query(V)[0].max()))
