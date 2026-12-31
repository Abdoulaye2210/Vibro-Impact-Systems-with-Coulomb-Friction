"""Figure 12: direct check at the vertices of the blue and the magenta curve; the small black path; last column of Table 2; limits of the period doubling."""

import numpy as np, readfig as R, orb as O, aud as A, pickle
from scipy.optimize import brentq

pi = np.pi
f = R.Fig("plane.pdf")
sx = R.scale(f, 0, "x")
sy = R.scale(f, 0, "y")
for q in f.paths:
    s = np.vstack(q["sub"]) if q["sub"] else np.zeros((1, 2))
    b_, v = sx(s[:, 0]), sy(s[:, 1])
    if q["stroke"] == "black" and -0.01 < b_.min() and b_.max() < 0.04 and 0.04 < v.min() and v.max() < 0.14:
        print("small black path:", R.describe(q), s.tolist())
p = A.par(0.4, 2.0)
E = A.events(p, A.fixed(p, (0.10028, 0.541943))[0], 2 * pi)
y0, _ = O.solve(0.4, 2.0, [E[0, 0], abs(E[0, 3]), E[1, 0], abs(E[1, 3])])


def go(y, b0, k0, b1, k1, h=1e-3):
    n = max(2, int(np.ceil(max(abs(b1 - b0), abs(k1 - k0)) / h)))
    for q in np.linspace(0, 1, n + 1)[1:]:
        y, e = O.solve(b0 + q * (b1 - b0), k0 + q * (k1 - k0), y)
    return y


for c, g, nm in (
    ("blue", lambda b, k, y: O.minspeed(b, k, y), "smallest speed"),
    ("#bf00bf", lambda b, k, y: O.trace(b, k, y) + 2, "trace + 2"),
):
    q = [l for l in f.paths if l["stroke"] == c][0]
    s = np.vstack(q["sub"])
    P = np.c_[sx(s[:, 0]), sy(s[:, 1])]
    P = P[(P[:, 1] > 0.735) & (P[:, 0] > 0.02)]
    P = P[np.argsort(np.abs(P[:, 1] - 1.85))]
    w = []
    up = P[P[:, 1] >= 1.85]
    dn = P[P[:, 1] < 1.85]
    for S in (up[np.argsort(up[:, 1])], dn[np.argsort(-dn[:, 1])]):
        y, b, k = y0, 0.4, 2.0
        for b1, k1 in S:
            m = 1e-3 if k1 > 0.9 else 1e-4
            y = go(y, b, k, b1 + m, k1)
            b, k = b1 + m, k1
            u = []
            z = O.solve(b1 + 1e-7, k1, O.solve(b1 + m / 3, k1, y)[0])[0]
            z2 = O.solve(b1 + 1e-4 if k1 > 0.9 else b1 + 2e-5, k1, y)[0]
            d = (1e-4 if k1 > 0.9 else 2e-5) - 1e-7
            v = g(b1, k1, z)
            w.append((k1, -v / ((g(b1, k1, z2) - v) / d)))
    w = np.array(w)
    print(
        "%s: %d vertices, k from %.3f to %.3f, %s vanishes within %.1e in b of the drawn point"
        % (c, len(w), w[:, 0].min(), w[:, 0].max(), nm, np.abs(w[:, 1]).max())
    )
res = pickle.load(open("tmp/aud_pair.pkl", "rb"))
y, b, k = y0, 0.4, 2.0
rows = []
for q in (2.0, 1.8, 1.6, 1.4, 1.2, 1.0):
    e = res[q][2]
    y = go(y, b, k, e + 0.0002, q, 5e-4)
    b, k = e + 0.0002, q
    z = O.solve(e, q, y)[0]
    rows.append((q, abs(z[2] - z[0] - pi) / 2))
y, b, k = y0, 0.4, 2.0
for q in (2.2, 2.4):
    e = res[q][2]
    y = go(y, b, k, min(b, e + 0.02) if q < 2.3 else e + 0.02, q, 5e-4)
    b = min(b, e + 0.02) if q < 2.3 else e + 0.02
    k = q
    y = go(y, b, k, e + 0.0002, q, 5e-4)
    b = e + 0.0002
    z = O.solve(e, q, y)[0]
    rows.append((q, abs(z[2] - z[0] - pi) / 2))
print("Table 2, last number:", [(q, round(float(r), 4)) for q, r in sorted(rows)])


# the gaps at which the period doubling reaches the end: trace = -2 on the curve of vanishing smallest speed
def tr_end(k, y, b):
    e = brentq(lambda t: O.minspeed(t, k, O.solve(t, k, y)[0]), b - 6e-3, b + 6e-3, xtol=1e-14)
    z = O.solve(e, k, y)[0]
    return O.trace(e, k, z) + 2, e, z


ks = np.array(sorted(q for q in res if res[q][2]))
be = lambda k: np.interp(k, ks, [res[q][2] for q in ks])
for lo, hi in ((1.835, 1.846), (0.985, 0.999)):
    y, b, k = y0, 0.4, 2.0
    t = be(hi)
    y = go(y, b, k, t + 0.003, hi, 5e-4)
    vals = []
    for k1 in np.linspace(hi, lo, 23):
        y = O.solve(be(k1) + 0.002, k1, y)[0]
        v, e, z = tr_end(k1, y, be(k1))
        vals.append((k1, v, e))
    vals = np.array(vals)
    i = np.where(vals[1:, 1] * vals[:-1, 1] < 0)[0]
    print(
        "period doubling meets the end near k =",
        [
            round(float(vals[j, 0] - vals[j, 1] * (vals[j + 1, 0] - vals[j, 0]) / (vals[j + 1, 1] - vals[j, 1])), 5)
            for j in i
        ],
        "at b =",
        [round(float(vals[j, 2]), 4) for j in i],
    )
print(
    "largest distance in b between period doubling and end:", max((res[q][1] - res[q][2], q) for q in ks if res[q][1])
)
