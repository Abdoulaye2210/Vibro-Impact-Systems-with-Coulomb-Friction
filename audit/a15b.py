"""Figure 15(c) in detail: rotation angle against action."""

import numpy as np, aud as A, readfig as R, orb as O

src = open("a15_twist.py").read()
exec(src[src.index("mp.mp.dps=40") : src.index("print('Table 4 again:')")].replace("mp.mp.dps=40; ", ""))
exec(src[src.index("def rot_area") : src.index("for c,b in D.items()")])
f = R.Fig("twist.pdf")
k = 2
sx = R.scale(f, k, "x")
sy = R.scale(f, k, "y")
D = {"black": 0.390, "blue": 0.395, "red": 0.400, "green": 0.405, "#bf00bf": 0.410}
from fractions import Fraction

for c, b in D.items():
    y = yb(b)
    cen = np.array([y[0], y[1] ** 2 / 2])
    J = O.step(1, b, 2.0, y[2], y[3], y[0] + T) @ O.step(-1, b, 2.0, y[0], y[1], y[2])
    G = np.diag([1, y[1]])
    J = G @ J @ np.linalg.inv(G)
    lam, V = np.linalg.eig(J)
    q = V[:, 0]
    B = np.c_[q.real, -q.imag]
    B /= np.sqrt(abs(np.linalg.det(B)))
    t0 = np.arccos(np.trace(J) / 2)
    p = A.par(b, 2.0)
    pts = []
    for r in np.linspace(0.0035, 0.054, 52):
        s = cen + B @ np.array([r, 0])
        w = np.sqrt(2 * s[1])
        ev = np.empty((40010, 4))
        n = A.lib.events(p, s[0] % T, p.r, -w, s[0] % T + 10000 * T, 40000, A.P_(ev))
        assert n > 0
        ev = ev[:n]
        if np.isin(ev[:, 1], (3, 4, 5)).any():
            pts.append((r, np.nan, np.nan, 0))
            continue
        i = ev[:, 1] == 1
        P = np.c_[ev[i, 0] - T * np.arange(1, i.sum() + 1), ev[i, 3] ** 2 / 2]
        ro, ar = rot_area(P, cen, B)
        rn = ro / T
        ch = min(abs(rn * m - round(rn * m)) / m for m in range(3, 61)) < 1e-7
        pts.append((ar / T * 1e4, 100 * (ro - t0), rn, ch))
    pts = np.array(pts)
    L = [
        l
        for l in f.paths
        if l["stroke"] == c
        and l["fill"] is None
        and R.describe(l)["w"] > 60
        and abs((l["width"] or 0) - 1.1) < 0.05
        and l["rect"].y0 > f.axes[k][2] - 2
    ]
    s = np.vstack([u for l in L for u in l["sub"]])
    v, w = sx(s[:, 0]), sy(s[:, 1])
    o = np.argsort(v)
    v, w = v[o], w[o]
    ok = (pts[:, 3] == 0) & np.isfinite(pts[:, 1]) & (pts[:, 0] > v.min()) & (pts[:, 0] < v.max())
    d = pts[:, 1] - np.interp(pts[:, 0], v, w)
    mk = [
        (float(sx(R.center(m)[0])), float(sy(R.center(m)[1])))
        for m in f.paths
        if m["stroke"] == c and m["fill"] == "white" and m["rect"].y0 > f.axes[k][2] - 4
    ]
    print(
        "f = %.3f, %s: drawn for 10^4 I from %.3f to %.3f, highest %.3f at %.2f; %d orbits on curves recomputed, difference in 100 dtheta: largest %.4f; in chains %d, with a zero of the velocity %d; marks %d, off the line by %.4f"
        % (
            b,
            c,
            v.min(),
            v.max(),
            w.max(),
            v[np.argmax(w)],
            ok.sum(),
            np.abs(d[ok]).max(),
            int((pts[:, 3] == 1).sum()),
            int(np.isnan(pts[:, 1]).sum()),
            len(mk),
            max(abs(y_ - np.interp(x_, v, w)) for x_, y_ in mk),
        )
    )
    if np.abs(d[ok]).max() > 0.02:
        print(np.round(np.c_[pts, d], 4)[:60:3])
