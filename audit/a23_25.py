"""Figures 28, 30, 31."""

import numpy as np, aud as A, readfig as R, orb as O, time
from scipy.optimize import brentq
from scipy.spatial import cKDTree

pi = np.pi
T = 2 * pi
p = A.par(0.4, 2.0)
S = A.fixed(p, (0.343526, 0.775320))[0]
J = A.tangent(p, S)
lam, V = [q.real for q in np.linalg.eig(J)]
iu = int(np.argmax(np.abs(lam)))
lu, ls = lam[iu], lam[1 - iu]
eu, es = V[:, iu] * np.sign(V[0, iu]), V[:, 1 - iu] * np.sign(V[0, 1 - iu])
M = np.linalg.inv(np.c_[eu, es])
print("--- Figure 28")
print("S1", S, "multipliers", lu, ls, "directions", eu, es)
f = R.Fig("homoclinic.pdf")
k = 0
sx = R.scale(f, 0, "x")
sy = R.scale(f, 0, "y")
X = R.inv(sx, f.axes[0][0], f.axes[0][1])
Y = R.inv(sy, f.axes[0][3], f.axes[0][2])
cir = np.array(
    sorted([(float(sx(R.center(q)[0])), float(sy(R.center(q)[1]))) for q in R.marks(f, 0, "red", "white")])
)
print("(a) circles at t/T", np.round(cir[:, 0], 3).tolist())


# homoclinic orbit: start S1 + s eu at period 0 (|s| small), follow; root of the unstable coordinate on the return
def orbit(s, n):
    return A.strobe(p, S + s * eu, n)


def hu(s, n):
    o, z = orbit(s, n)
    return np.nan if z else (M @ (o[-1] - S))[0]


best = []
for sg in (1, -1):
    g = sg * 1e-7 * lu ** np.linspace(0, 1, 40001)
    for n in (18, 19, 20, 21, 22):
        o, z = A.strobe_many(p, S + g[:, None] * eu, n)
        u = (o - S) @ M.T
        h = np.where((z == 0) & (np.hypot(*(o - S).T) < 0.05), u[:, 0], np.nan)
        i = np.where(h[1:] * h[:-1] < 0)[0]
        for j in i:
            r = (
                brentq(lambda s: hu(s, n), g[j], g[j + 1], xtol=1e-22, rtol=1e-15)
                if np.isfinite(hu(g[j], n) * hu(g[j + 1], n))
                else None
            )
            if r:
                best.append((n, r))
print("   candidates", len(best))


def full(s0, n0):
    """refine with growing n"""
    s = s0
    for n in range(n0, n0 + 9):
        w = abs(s) * 3e-9 * lu ** (n0 - n + 3)
        a, b = s - w, s + w
        ha, hb = hu(a, n), hu(b, n)
        if not np.isfinite(ha * hb) or ha * hb > 0:
            break
        s = brentq(lambda q: hu(q, n), a, b, xtol=1e-24, rtol=1e-15)
    return s


cand = []
for n, s in best:
    s = full(s, n)
    o, z = orbit(s, 28)
    d = np.hypot(*(np.vstack([S + s * eu, o]) - S).T)
    m = int(np.argmax(d))
    cand.append((s, m, d, np.vstack([S + s * eu, o])))
# compare with the circles: shift so that the largest distance is at k = 15
ok = []
for s, m, d, o in cand:
    for off in (15 - m, 16 - m, 14 - m):
        kk = np.arange(len(o)) + off
        e = [
            abs(o[list(kk).index(int(round(c[0]))), 0] - c[1])
            for c in cir
            if int(round(c[0])) in kk and 10 <= c[0] <= 21
        ]
        ok.append((max(e) if len(e) > 8 else 9, s, off, m, d, o))
ok.sort(key=lambda t: t[0])
e, s, off, m, d, o = ok[0]
print("   homoclinic orbit found: start S1 %+.10e eu; largest error of the circles k = 10 to 21: %.5f" % (s, e))
K = np.arange(len(o)) + off
for k_ in (14, 15, 16, 17):
    i = list(K).index(k_)
    print("      zeta_%d =" % k_, o[i], "distance %.5f" % d[i])
q = [l for l in R.lines(f, 0, "red", dash=False)]
V_ = np.vstack([s_ for l in q for s_ in l["sub"]])
i9 = list(K).index(9)
tt = np.linspace(0, 14 * T, 140001)
w = A.trace(p, o[i9], tt)[:, 0]
w1 = A.trace(p, S, tt)[:, 0]
m1 = V_[:, 0] < X(21.5)
print(
    "   red curve: drawn from t/T = %.2f to %.2f, farthest vertex from the motion (before 21.5) %.2f pt"
    % (sx(V_[:, 0]).min(), sx(V_[:, 0]).max(), R.seg_dist(V_[m1], np.c_[X(9 + tt / T), Y(w)]).max())
)
B = np.vstack(
    [
        s_
        for l in f.paths
        if l["stroke"] == "black"
        and l["width"]
        and abs(l["width"] - 1.0) < 0.05
        and l["dash"] not in ("[] 0", "", None)
        and l["rect"].y1 < f.axes[0][3] + 3
        for s_ in l["sub"]
    ]
)
print("   black dashed curve: farthest vertex from S1 %.2f pt" % R.seg_dist(B, np.c_[X(9 + tt / T), Y(w1)]).max())
E = A.events(p, o[i9], 12 * T)
print(
    "   impacts per wall over 12 periods",
    int((E[:, 1] == 1).sum()),
    int((E[:, 1] == 2).sum()),
    "zeros of the velocity",
    int(np.isin(E[:, 1], (3, 4, 5)).sum()),
    "smallest speed %.4f" % np.abs(A.trace(p, o[i9], np.linspace(0, 12 * T, 400001))[:, 1]).min(),
)
df = np.abs(w - w1)
print(
    "   largest difference in position before 13 T: %.3f, from 13 to 18: %.3f, after 18: %.3f"
    % (df[tt < 4 * T].max(), df[(tt >= 4 * T) & (tt < 9 * T)].max(), df[(tt >= 9 * T) & (tt < 12 * T)].max())
)
a = f.axes[1]
Xt, Yt = f.ticks(1)
sx = R.scale(f, 1, "x")
ly = sorted(t for t, l in Yt if l > 3)
print("(b) long ticks of the distance axis at", np.round(ly, 2))
sy = lambda v: 10 ** (0 - 3 * (np.asarray(v) - ly[0]) / (ly[1] - ly[0]))
c2 = np.array(sorted([(float(sx(R.center(q)[0])), float(sy(R.center(q)[1]))) for q in R.marks(f, 1, "red", "white")]))
dd = {int(K[i]): d[i] for i in range(len(K))}
print(
    "   circles: %d, from k = %d to %d; relative error for k = 2 to 21: %.3f"
    % (
        len(c2),
        round(c2[0, 0]),
        round(c2[-1, 0]),
        max(abs(y / dd[int(round(x))] - 1) for x, y in c2 if 2 <= round(x) <= 21 and int(round(x)) in dd),
    ),
    " value at 15: %.4f" % [y for x, y in c2 if round(x) == 15][0],
)
for c in ("blue", "green"):
    l = [l for l in f.paths if l["stroke"] == c and l["rect"].y0 > a[2] - 3][0]
    s_ = np.vstack(l["sub"])
    x, y = sx(s_[:, 0]), sy(s_[:, 1])
    r = (y[-1] / y[0]) ** (1 / (x[-1] - x[0]))
    print(
        "   %s line: k from %.0f to %.0f, factor per period %.4f" % (c, x.min(), x.max(), r),
        "prediction from the orbit at its end near the crossing: ratio %.3f"
        % ((y[-1] / dd[int(round(x[-1]))]) if c == "blue" else (y[0] / dd[int(round(x[0]))])),
    )
print("--- Figure 31")
f = R.Fig("multipliers.pdf")
print("frames", [tuple(round(float(v), 1) for v in a) for a in f.axes])


def F_(y, e, b=0.4, k=2.0):
    a, wa, c, wc = y
    g1, w1, (x1, x2, x3), (p1, p2, p3) = O.flight(-1, b, k, a, wa, c)
    g2, w2, (z1, z2, z3), (q1, q2, q3) = O.flight(1, b, k, c, wc, a + T)
    return np.array([g1, e * w1 - wc, g2, e * w2 - wa]), np.array(
        [[x1, x2, x3, 0], [e * p1, e * p2, e * p3, -1], [z3, 0, z1, z2], [e * q3, -1, e * q1, e * q2]]
    )


def sol(e, y):
    y = np.array(y, float)
    for _ in range(80):
        g, J = F_(y, e)
        d = np.linalg.solve(J, g)
        y = y - d
        if np.abs(d).max() < 1e-13:
            break
    a, wa, c, wc = y
    D = np.diag([1, e])
    M = D @ O.step(1, 0.4, 2.0, c, wc, a + T) @ D @ O.step(-1, 0.4, 2.0, a, wa, c)
    return y, np.abs(F_(y, e)[0]).max(), M


E = A.events(p, A.fixed(p, (0.10028, 0.541943))[0], T)
yA, _ = O.solve(0.4, 2.0, [E[0, 0], abs(E[0, 3]), E[1, 0], abs(E[1, 3])])
br = {}


def cont(y, es):
    out = []
    for e in es:
        y, r, M = sol(e, y)
        mu = np.sort(np.abs(np.linalg.eigvals(M)))
        out.append((e, y[0], mu[0], mu[1], O.minspeed(0.4, 2.0, y) if False else 0, r, y[1], y[2] - y[0]))
    return np.array(out)


br["A"] = cont(yA, np.linspace(1, 0.6325, 1500))
yB = np.array([yA[2] - pi, yA[3], yA[0] + pi, yA[1]])
br["A'"] = cont(yB, np.linspace(1, 0.6325, 1500))
br["S1"] = cont(O.sym(0.4, 2.0, 1), np.r_[np.linspace(1, 0.2, 3000), np.linspace(0.2, 0.13865, 1500)[1:]])
br["S2"] = cont(O.sym(0.4, 2.0, 2), np.r_[np.linspace(1, 0.2, 3000), np.linspace(0.2, 0.13865, 1500)[1:]])
print(
    "residuals",
    {k_: "%.0e" % v[:, 5].max() for k_, v in br.items()},
    "fold: phases of S1 and S2 at e = %.5f: %.4f, %.4f" % (br["S1"][-1, 0], br["S1"][-1, 1], br["S2"][-1, 1]),
)
i = np.where((br["S1"][1:, 3] - 1) * (br["S1"][:-1, 3] - 1) < 0)[0]
print(
    "S1: modulus crosses 1 at e =",
    [round(float(br["S1"][j, 0]), 4) for j in i],
    "; A meets S1 at e = .6325: phases %.4f %.4f %.4f"
    % (br["A"][-1, 1], br["A'"][-1, 1], np.interp(0.6325, br["S1"][::-1, 0], br["S1"][::-1, 1])),
)
for k in (0, 1):
    sx = R.scale(f, k, "x")
    sy = R.scale(f, k, "y")
    for l in R.lines(f, k) + [
        q
        for q in f.paths
        if q["stroke"] in ("blue", "black", "red", "green")
        and q["fill"] is None
        and not R.inside(f, k, q)
        and q["rect"].x0 > f.axes[k][0] - 2
        and q["rect"].x1 < f.axes[k][1] + 2
    ]:
        s_ = np.vstack(l["sub"])
        if R.is_tick(f, k, l) or len(s_) < 3:
            if len(s_) == 2 and not R.is_tick(f, k, l) and abs(s_[0, 1] - s_[1, 1]) < 0.01:
                print("   (%s) horizontal %s %s at %.3f" % ("ab"[k], l["stroke"], l["dash"], sy(s_[0, 1])))
            continue
        x, y = sx(s_[:, 0]), sy(s_[:, 1])
        m = (s_[:, 1] > f.axes[k][2] - 0.5) & (s_[:, 1] < f.axes[k][3] + 0.5)
        if k == 0:
            nm = {"black": "S1", "red": "S2", "blue": "A", "green": "A'"}[l["stroke"]]
            B = br[nm][::-1]
            r = np.interp(x, B[:, 0], B[:, 1])
            mm = m & (x >= B[0, 0])
            print(
                "   (a) %s %s, dash %s: e from %.4f to %.4f, phase off by %.4f"
                % (l["stroke"], nm, l["dash"], x.min(), x.max(), np.abs(y - r)[mm].max())
            )
        else:
            nm = {"black": "S1", "blue": "A"}[l["stroke"]]
            B = br[nm][::-1]
            r = np.minimum(np.abs(y - np.interp(x, B[:, 0], B[:, 2])), np.abs(y - np.interp(x, B[:, 0], B[:, 3])))
            mm = m & (x >= B[0, 0])
            print(
                "   (b) %s %s: e from %.4f to %.4f, modulus off by %.4f"
                % (l["stroke"], nm, x.min(), x.max(), r[mm].max())
            )
    print(
        "   marks",
        [
            (q["stroke"], q["fill"], round(float(sx(R.center(q)[0])), 4), round(float(sy(R.center(q)[1])), 4))
            for q in R.marks(f, k)
        ],
    )
D = br["A"]
print(
    "A: focus (equal moduli) from e = 1 down to %.4f" % D[np.abs(D[:, 2] - D[:, 3]) < 1e-9, 0].min(),
    "largest modulus for e < 1: %.4f" % D[1:, 3].max(),
    "S1: focus where",
    [
        round(float(v), 4)
        for v in (
            br["S1"][np.abs(br["S1"][:, 2] - br["S1"][:, 3]) < 1e-9, 0].min(),
            br["S1"][np.abs(br["S1"][:, 2] - br["S1"][:, 3]) < 1e-9, 0].max(),
        )
    ],
    "S2 smaller than one everywhere?",
    bool((br["S2"][:, 3] < 1).any()),
    "smallest e with S1 modulus < 1",
    float(br["S1"][br["S1"][:, 3] < 1, 0].min()),
)
