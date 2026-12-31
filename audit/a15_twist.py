"""Figure 15 and Table 4: rotation number, first Birkhoff coefficient (new computation), rotation angle against action."""

import numpy as np, aud as A, readfig as R, orb as O, birk as K, mpmath as mp, time
from scipy.optimize import brentq

mp.mp.dps = 40
pi = np.pi
T = 2 * pi
p = A.par(0.4, 2.0)
E = A.events(p, A.fixed(p, (0.10028, 0.541943))[0], T)
yA, _ = O.solve(0.4, 2.0, [E[0, 0], abs(E[0, 3]), E[1, 0], abs(E[1, 3])])


def yb(b):
    y = yA.copy()
    n = max(1, int(abs(b - 0.4) / 5e-4))
    for q in np.linspace(0.4, b, n + 1)[1:]:
        y, e = O.solve(q, 2.0, y)
    return y


def coef(bs):
    b = mp.mpf(bs)
    k = mp.mpf(2)
    y = K.closed_A(b, k, yb(float(b)))
    return K.b1(b, k, y)


print("Table 4 again:")
for s in ("0.37", "0.38", "0.39", "0.3998", "0.4", "0.40003", "0.4002", "0.41", "0.42"):
    r = coef(s)
    print(
        "   f/F = %-8s rotation number %.7f (sign %+d), b1 with respect to the positive angle = %s   checks: real part %.0e, quadratic terms %.0e, det - 1 %.0e"
        % (
            s,
            abs(float(r[0])),
            1 if r[0] > 0 else -1,
            mp.nstr(r[1] * (1 if r[0] > 0 else -1), 10),
            float(r[2]),
            float(r[3]),
            float(abs(r[4] - 1)),
        )
    )
f0 = mp.findroot(lambda q: coef(q)[1], (mp.mpf("0.40001"), mp.mpf("0.40004")), tol=1e-20)
print("zero of b1 at f/F =", mp.nstr(f0, 12))
print("rotation number 1/3 at f/F = %.7f" % brentq(lambda b: O.trace(b, 2.0, yb(b)) + 1, 0.375, 0.385, xtol=1e-12))
f = R.Fig("twist.pdf")
T_ = lambda b: np.arccos(O.trace(b, 2.0, yb(b)) / 2) / T
for k in (0, 1, 2):
    X_ = [(v, round(t, 2)) for t, v in R._labels(f, k, "x")]
    print(
        "frame",
        k,
        [round(float(z), 1) for z in f.axes[k]],
        "x labels",
        X_,
        "y labels",
        [(v, round(t, 2)) for t, v in R._labels(f, k, "y")],
    )
k = 0
sx = R.scale(f, k, "x")
sy = R.scale(f, k, "y")
a = f.axes[k]
q = [l for l in f.paths if l["stroke"] == "blue" and l["fill"] is None and R.inside(f, k, l, 1)][0]
s = q["sub"][0]
v = sx(s[:, 0])
m = (v > 0.3479) & (v < 0.4655)
print(
    "(a) blue from f = %.4f to %.4f, largest error of the rotation number %.5f"
    % (v[0], v[-1], max(abs(sy(s[i, 1]) - T_(v[i])) for i in np.where(m)[0]))
), print(
    "    green lines",
    [round(float(sy(l["sub"][0][0, 1])), 5) for l in R.lines(f, k, "green")],
    "dotted",
    [round(float(sx(l["sub"][0][0, 0])), 4) for l in R.lines(f, k, "black", dash=True)],
)
k = 1
sx = R.scale(f, k, "x")
sy = R.scale(f, k, "y")
a = f.axes[k]
for l in f.paths:
    if l["stroke"] != "blue" or l["fill"] is not None:
        continue
    s = np.vstack(l["sub"])
    m = (s[:, 0] > a[0] - 0.5) & (s[:, 0] < a[1] + 0.5)
    if m.sum() < 3 or not ((s[:, 1] > a[2] - 1) & (s[:, 1] < a[3] + 1) & m).any():
        continue
    v, w = sx(s[:, 0]), sy(s[:, 1])
    i = np.where((np.abs(w) < 600) & (v > 0.3479) & (v < 0.4635))[0][::3]
    if len(i) == 0:
        continue
    c = np.array([(lambda r: float(r[1]) * (1 if r[0] > 0 else -1))(coef(repr(float(v[j])))) for j in i])
    d = np.abs(c - w[i])
    dv = np.array([min(abs(d[n]), 1e9) for n in range(len(i))])
    print(
        "(b) piece from f = %.4f to %.4f: %d vertices tested, largest error of b1 where |b1| < 100: %.2f; where |b1| < 600, relative: %.4f"
        % (
            v[0],
            v[-1],
            len(i),
            (d[np.abs(c) < 100].max() if (np.abs(c) < 100).any() else float("nan")),
            (d / np.maximum(np.abs(c), 30)).max(),
        )
    )
print(
    "    red dashed line at",
    [round(float(sx(l["sub"][0][0, 0])), 6) for l in R.lines(f, k, "red", dash=True)],
    "circle at",
    [
        (round(float(sx(R.center(m)[0])), 6), round(float(sy(R.center(m)[1])), 3))
        for m in R.marks(f, k, "black", "white")
    ],
)
# ---- (c): return map at the impacts, orbits at increasing distance; the action is the area over 2 pi
k = 2
sx = R.scale(f, k, "x")
sy = R.scale(f, k, "y")
print("(c) axis words", [(w[0], round(w[1]), round(w[2])) for w in f.words if w[2] > 300 and R.num(w[0]) is None])
D = {"black": 0.390, "blue": 0.395, "red": 0.400, "green": 0.405, "#bf00bf": 0.410}


def impacts(b, z, n):
    """states of the right impacts, phase modulo 2 pi and energy, for n returns"""
    p = A.par(b, 2.0)
    o = []
    t = 0.0
    w = np.array(z, float)
    st = 0
    E = A.events(p, w, (n + 1) * T, maxev=4 * (n + 4))
    i = E[:, 1] == 1
    if np.isin(E[:, 1], (3, 4, 5)).any():
        return None
    return np.c_[E[i, 0] - T * np.arange(i.sum()), E[i, 3] ** 2 / 2][:n]


def rot_area(P, c, B):
    y = np.linalg.solve(B, (P - c).T)
    th = np.unwrap(np.arctan2(y[1], y[0]))
    n = len(th) - 1
    w = np.arange(1, n) / n
    g = np.exp(-1 / (w * (1 - w)))
    g /= g.sum()
    r = np.sum(g * np.diff(th)[1:])
    an = np.arctan2(y[1], y[0])
    o = np.argsort(an)
    q = y[:, o]
    return abs(r), 0.5 * abs(np.sum(q[0] * np.roll(q[1], -1) - q[1] * np.roll(q[0], -1)))


for c, b in D.items():
    y = yb(b)
    cen = np.array([y[0], y[1] ** 2 / 2])
    J = O.step(1, b, 2.0, y[2], y[3], y[0] + T) @ O.step(-1, b, 2.0, y[0], y[1], y[2])
    G = np.array([[1, 0], [0, y[1]]])
    J = G @ J @ np.linalg.inv(G)
    lam, V = np.linalg.eig(J)
    q = V[:, 0]
    B = np.c_[q.real, -q.imag]
    B /= np.sqrt(abs(np.linalg.det(B)))
    t0 = np.arccos(np.trace(J) / 2)
    p = A.par(b, 2.0)
    zs = O.state(b, 2.0, y)
    pts = []
    for r in np.linspace(0.004, 0.053, 40):
        s = cen + B @ np.array([r, 0])
        # state just before the right impact with the phase s[0] and the speed sqrt(2 s[1]): go back in time to t = 0 along the flight from the left wall is avoided: start after the impact
        w = np.sqrt(2 * s[1])
        ev = np.empty((80010, 4))
        n = A.lib.events(p, s[0], p.r, -w, s[0] + 20000 * T, 80000, A.P_(ev))
        ev = ev[:n]
        if np.isin(ev[:, 1], (3, 4, 5)).any():
            continue
        i = ev[:, 1] == 1
        P = np.c_[ev[i, 0] - T * np.arange(1, i.sum() + 1), ev[i, 3] ** 2 / 2]
        ro, ar = rot_area(P, cen, B)
        pts.append((ar / T * 1e4, 100 * (ro - t0)))
    pts = np.array(pts)
    L = [
        l
        for l in f.paths
        if l["stroke"] == c and l["fill"] is None and R.inside(f, k, l, 3) and R.describe(l)["w"] > 30
    ]
    s = np.vstack([u for l in L for u in l["sub"]])
    v, w = sx(s[:, 0]), sy(s[:, 1])
    o = np.argsort(v)
    d = pts[:, 1] - np.interp(pts[:, 0], v[o], w[o])
    m = (pts[:, 0] > v.min()) & (pts[:, 0] < v.max())
    mk = R.marks(f, k, c, "white")
    print(
        "    f = %.3f, %s: drawn for 10^4 I from %.3f to %.3f; %d orbits recomputed, difference in 100 dtheta: median %.4f, largest %.4f (orbits in chains included); marks %d; highest %.3f at %.2f; last recomputed (%.2f, %.2f)"
        % (
            b,
            c,
            v.min(),
            v.max(),
            m.sum(),
            np.median(np.abs(d[m])),
            np.abs(d[m]).max(),
            len(mk),
            w.max(),
            v[np.argmax(w)],
            pts[-1, 0],
            pts[-1, 1],
        )
    )
