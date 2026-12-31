"""Figure 4: a completed chatter."""

import numpy as np, aud as A, readfig as R, mpmath as mp

T = A.T
pi = np.pi
f = R.Fig("chatter.pdf")
p = A.par(0.4, 2.0)
E = A.events(p, (0.95, 0.30), 2 * pi, t0=-1.1)
i = np.where(E[:, 1] == 5)[0][0]
tinf = E[i, 0]
print("accumulation %.6f, force there %.4f" % (tinf, np.cos(tinf)), "next release", E[i + 1 : i + 3])
# ---- high precision: the impacts one after the other with mpmath
mp.mp.dps = 60
F, fr = mp.mpf(1), mp.mpf("0.4")


def flight(t0, x0, v0, s):
    X = lambda t: x0 + (v0 - mp.sin(t0)) * (t - t0) - (mp.cos(t) - mp.cos(t0)) - s * fr * (t - t0) ** 2 / 2
    V = lambda t: v0 + mp.sin(t) - mp.sin(t0) - s * fr * (t - t0)
    return X, V


t, x, v = mp.mpf("-1.1"), mp.mpf("0.95"), mp.mpf("0.30")
w = []
ti = []
X, V = flight(t, x, v, 1)
g = mp.findroot(lambda q: X(q) - 1, (mp.mpf("-1.0"), mp.mpf("-0.9")))
w.append(V(g))
ti.append(g)
for n in range(1, 36):
    t = ti[-1]
    u = w[-1]
    X, V = flight(t, mp.mpf(1), -u, -1)
    a = mp.cos(t) + fr
    r = mp.findroot(V, t + u / a)
    xr = X(r)
    X2, V2 = flight(r, xr, mp.mpf(0), 1)
    d = 1 - xr
    a2 = mp.cos(r) - fr
    q = mp.findroot(lambda z: X2(z) - 1, r + mp.sqrt(2 * d / a2))
    ti.append(q)
    w.append(V2(q))
print(
    "first impact at",
    mp.nstr(ti[0], 8),
    "speeds",
    [mp.nstr(z, 6) for z in w[:4]],
    "... w_36 =",
    mp.nstr(w[-1], 6),
    " t_36 =",
    mp.nstr(ti[-1], 12),
)
rat = [w[n + 1] / w[n] for n in range(35)]
fac = [mp.sqrt((mp.cos(ti[n + 1]) - fr) / (mp.cos(ti[n + 1]) + fr)) for n in range(35)]
print(
    "ratios from",
    mp.nstr(max(rat), 5),
    "to",
    mp.nstr(min(rat), 6),
    " first ones",
    [mp.nstr(z, 4) for z in rat[:4]],
    " relative difference to the factor at the later impact:",
    [mp.nstr(rat[n] / fac[n] - 1, 3) for n in (0, 1, 2, 3, 10, 20, 25, 26, 34)],
    " largest from the second ratio on",
    mp.nstr(max(abs(rat[n] / fac[n] - 1) for n in range(1, 35)), 3),
    " last ten",
    mp.nstr(max(abs(rat[n] / fac[n] - 1) for n in range(25, 35)), 3),
)


# ---- frame 0: distance to the wall
def comp(k, z, t0, colr, width):
    sx = R.scale(f, k, "x")
    sy = R.scale(f, k, "y")
    X = R.inv(sx, f.axes[k][0], f.axes[k][1])
    Y = R.inv(sy, f.axes[k][3], f.axes[k][2])
    e = A.events(p, z, 2.7, t0=t0)
    tt = np.unique(np.r_[np.linspace(t0, 2.7, 40001), e[:, 0]])
    o = A.trace(p, z, tt, t0=t0)
    q = [l for l in R.lines(f, k, colr, dash=False, width=width)][0]
    y = 1 - o[:, 0]
    m = y <= sy(f.axes[k][2]) + 1e-9
    return R.gap(q["sub"], [np.c_[X(tt[m]), Y(y[m])]]), e


print("(a) curve off by %.2f, %.2f pt" % comp(0, (0.95, 0.30), -1.1, "blue", 1.2)[0])
sx = R.scale(f, 0, "x")
print(
    "    dashed lines at",
    [(q["stroke"], round(float(sx(q["sub"][0][0, 0])), 4)) for q in R.lines(f, 0, dash=True)],
    "expected",
    round(tinf, 4),
    round(pi - np.arccos(0.4), 6),
)
# ---- frame 1: speeds on a logarithmic axis
k = 1
a = f.axes[k]
W = [
    (x_[0], round(x_[1], 1), round(x_[2], 1))
    for x_ in f.words
    if a[0] - 40 < x_[1] < a[0] and a[2] - 8 < x_[2] < a[3] + 8
]
print("labels of the speed axis", W)
X_, Y_ = f.ticks(k)
big = [t for t, l in Y_ if l > 3]
print("long ticks", np.round(big, 2), "short ticks", len(Y_) - len(big))
y0, y3 = big[0], big[-1]
ly = lambda q: 0 - 12 * (q - y0) / (y3 - y0)
sx = R.scale(f, 1, "x")
C = [
    (float(sx(R.center(q)[0])), float(ly(R.center(q)[1])))
    for q in f.paths
    if q["stroke"] == "blue" and q["fill"] == "white"
]
C = sorted(C)
print(
    "(b) circles drawn:",
    len(C),
    "n from %.2f to %.2f" % (C[0][0], C[-1][0]),
    "frame ends at n = %.2f" % sx(f.axes[1][1]),
)
print(
    "    largest error of log10 w_n:",
    max(abs(c[1] - float(mp.log10(w[int(round(c[0])) - 1]))) for c in C if round(c[0]) <= 36),
    " of n:",
    max(abs(c[0] - round(c[0])) for c in C),
)
L = [q for q in f.paths if q["stroke"] == "red" and q["fill"] is None and q["sub"] and R.inside(f, 1, q, 12)]
for q in L:
    s = np.concatenate(q["sub"])
    print(
        "    red line: n from %.2f to %.2f" % (sx(s[:, 0]).min(), sx(s[:, 0]).max()),
        "log10 at the vertices minus product of the factors (each at the later impact), largest",
        end=" ",
    )
    P = [mp.log10(w[0])]
    for n in range(35):
        P.append(P[-1] + mp.log10(fac[n]))
    P = np.array([float(z) for z in P])
    print(
        "%.4f" % np.abs(ly(s[:, 1]) - np.interp(sx(s[:, 0]), np.arange(1, 37), P)).max(),
        " last value of the product %.4f, of w_36 %.4f" % (P[-1], float(mp.log10(w[-1]))),
    )
# ---- (c): the set of states
sx = R.scale(f, 2, "x")
sy = R.scale(f, 2, "y")


def captured(x, v):
    e = A.events(p, (x, v), 2 * pi, t0=-1.1)
    k_ = e[:, 1]
    j = np.where(k_ == 5)[0]
    return (
        len(j) > 0 and e[j[0], 2] == 1.0 and e[j[0], 0] < pi - np.arccos(0.4) + 1e-6 and not (k_[: j[0]] == 2).any()
    )


n1, n2 = 720, 920
xs = 0.86 + (np.arange(n1) + 0.5) * 0.14 / n1
vs = -0.46 + (np.arange(n2) + 0.5) * 0.92 / n2
G = np.array([[captured(x, v) for x in xs] for v in vs])
print(
    "(c) area of the set %.5f" % (G.sum() * 0.14 / n1 * 0.92 / n2),
    " touches the frame:",
    G[0].any(),
    G[-1].any(),
    G[:, 0].any(),
)
q = [l for l in R.lines(f, 2, "black", dash=False)][0]
s = max(q["sub"], key=len)
P = np.c_[sx(s[:, 0]), sy(s[:, 1])]
P = P[P[:, 0] < 0.9995]
cn = np.array([0.96, 0.05])
bad = 0
for z in P[::7]:
    d = z - cn
    a1 = captured(*(cn + 0.985 * d))
    b1 = captured(*(cn + 1.015 * d)) if cn[0] + 1.015 * d[0] < 1 else False
    bad += (not a1) or b1
print("    outline: points tested", len(P[::7]), "not on the edge of the set within 1.5%:", bad)
D = [
    (q["fill"], float(sx(R.center(q)[0])), float(sy(R.center(q)[1])))
    for q in R.marks(f, 2, "black")
    if q["fill"] not in (None, "white")
]
fin = []
for c, x, v in D:
    lo = v
    e = A.events(p, (round(x, 4), round(v, 4)), 2 * pi, t0=-1.1)
    fin.append(e[-1, 2:])
    m = min(np.hypot((x - a_) / 0.14 * 131, (v - b_) / 0.92 * 117) for a_, b_ in P)
    g, _ = comp(3, (round(x, 4), round(v, 4)), -1.1, c, 0.9)
    print(
        "    dot %-8s (%.4f, %.4f) in the set: %s, %.1f pt from the edge; its curve in (d) off by %.2f, %.2f pt"
        % ((c, x, v, captured(x, v), m) + g)
    )
print("    states at 2 pi, spread", np.ptp(np.array(fin), 0))
