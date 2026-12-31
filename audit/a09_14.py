"""Figures 9, 10, 11, 13, 14."""

import numpy as np, aud as A, readfig as R, orb as O
from scipy.optimize import brentq

T = A.T
pi = np.pi
p = A.par(0.4, 2.0)


def gp(f, k, sel, xs, ys, sx=None):
    sx = sx or R.scale(f, k, "x")
    sy = R.scale(f, k, "y")
    X = R.inv(sx, f.axes[k][0], f.axes[k][1])
    Y = R.inv(sy, f.axes[k][3], f.axes[k][2])
    return R.gap(sel, [np.c_[X(xs), Y(ys)]])


# the four motions from the flight equations
S1, S2 = O.sym(0.4, 2.0, 1), O.sym(0.4, 2.0, 2)
E = A.events(p, A.fixed(p, (0.10028, 0.541943))[0], T)
yA, e = O.solve(0.4, 2.0, [E[0, 0], abs(E[0, 3]), E[1, 0], abs(E[1, 3])])
yB = np.array([yA[2] - pi, yA[3], yA[0] + pi, yA[1]])
print(
    "A: impacts",
    yA,
    "residual %.0e" % e,
    "state",
    O.state(0.4, 2.0, yA),
    "trace %.10f" % O.trace(0.4, 2.0, yA),
    "rotation %.9f" % (np.arccos(O.trace(0.4, 2.0, yA) / 2) / T),
)
yB, e = O.solve(0.4, 2.0, yB)
Z = {
    "S1": O.state(0.4, 2.0, S1),
    "S2": O.state(0.4, 2.0, S2),
    "A": O.state(0.4, 2.0, yA),
    "A'": O.state(0.4, 2.0, yB),
}
print({k: np.round(v, 6).tolist() for k, v in Z.items()})
print(
    "traces S1 %.6f S2 %.4f" % (O.trace(0.4, 2.0, S1), O.trace(0.4, 2.0, S2)),
    "closure under the audit integrator",
    {k: "%.0e" % np.abs(A.Phi(p, v) - v).max() for k, v in Z.items()},
    "smallest speeds",
    {k: round(float(O.minspeed(0.4, 2.0, y)), 4) for k, y in (("S1", S1), ("S2", S2), ("A", yA), ("A'", yB))},
)
print("--- Figure 9")
f = R.Fig("overview.pdf")
sx = R.scale(f, 0, "x")
sy = R.scale(f, 0, "y")
t0 = -np.arcsin(pi * 0.2)
C = np.sqrt(1 - (0.2 * pi) ** 2)
vs = 0 - np.sin(t0) + 0.4 * t0
xs = lambda xm: xm + (-1 + np.cos(t0)) - np.sin(t0) * (0 - t0) - 0.4 * t0**2 / 2
print(
    "sliding family: velocity at t = 0 %.6f" % vs,
    " positions from %.6f to %.6f" % (xs(-1), xs(1 - 2 * C)),
    " swing %.4f" % (2 * C),
)
q = [l for l in R.lines(f, 0, "red", dash=False)][0]["sub"][0]
print("   red bar drawn from", np.round([sx(q[0, 0]), sy(q[0, 1])], 4), "to", np.round([sx(q[1, 0]), sy(q[1, 1])], 4))
print(
    "   marks",
    [
        (q["stroke"], tuple(np.round((float(sx(R.center(q)[0])), float(sy(R.center(q)[1]))), 4)))
        for q in R.marks(f, 0)
    ],
)
a, b, _ = R.picture(f, 0)
px, py = R.pixel_xy(f, 0, sx, sy, a.shape)
on = a[:, :, 3] > 128
iy, ix = np.where(on)
D = np.c_[px[ix], py[iy]]
o, _ = A.strobe(p, (1.0, 0.0), 201000)
o = o[1000:]
from scipy.spatial import cKDTree

sc = np.array([px[1] - px[0], abs(py[1] - py[0])])
tr = cKDTree(o / sc)
print(
    "   black dots: farthest pixel from the attractor %.1f pixels" % tr.query(D / sc)[0].max(),
    "; farthest attractor point from a black pixel %.1f" % cKDTree(D / sc).query(o[:40000] / sc)[0].max(),
)
from matplotlib.path import Path

for c, z in (("blue", Z["A"]), ("green", Z["A'"])):
    P = [q for q in f.paths if q["fill"] == c and q["stroke"] is None][0]["sub"]
    P = max(P, key=len)
    P = np.c_[sx(P[:, 0]), sy(P[:, 1])]
    lo, hi = P.min(0) - 0.01, P.max(0) + 0.01
    g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 260), np.linspace(lo[1], hi[1], 260)), -1).reshape(-1, 2)
    ins = Path(P).contains_points(g)
    fz = A.first_zero_many(p, g, 4000) >= 4000
    ar = np.prod(hi - lo) / len(g)
    print(
        "   %s set: area drawn %.6f, states without zero in 4,000 periods %.6f, not in both %.6f"
        % (c, ins.sum() * ar, fz.sum() * ar, (ins != fz).sum() * ar)
    )
att = o
st = [(Z["A"] + np.array([0.03, 0.012]), "blue"), (None, "black"), (np.array([-0.62, vs]), "red")]
for j, (z, c) in enumerate(st):
    k = j + 1
    sX = R.scale(f, 3, "x")
    sy = R.scale(f, k, "y")
    q = [l for l in R.lines(f, k, c, dash=False) if l["width"] < 2][0]
    cir = np.array(
        [
            [sX(R.center(m)[0]), sy(R.center(m)[1])]
            for m in f.paths
            if m["fill"] == "white" and m["stroke"] == "black" and R.inside(f, k, m, 4)
        ]
    )
    cir = cir[np.argsort(cir[:, 0])]
    if z is None:  # start on the attractor: find the state from the drawn position and the drawn circles
        cand = att[np.argsort(np.abs(att[:, 0] - cir[0, 1]))[:3000]]
        w = cand.copy()
        err = np.zeros(len(cand))
        for i in range(1, 7):
            w, _ = A.strobe_many(p, w, 1)
            err = np.maximum(err, np.abs(w[:, 0] - cir[i, 1]))
        z = cand[np.argmin(err)]
        print("   (c) starts near", z, "largest error at the circles %.4f" % err.min())
    E = A.events(p, z, 6 * T)
    tt = np.unique(np.r_[np.linspace(0, 6 * T, 40001), E[:, 0]])
    w = A.trace(p, z, tt)
    so = A.strobe(p, z, 6)[0]
    print(
        "   (%s) curve off by %.2f, %.2f pt" % (("bcd"[j],) + gp(f, k, q["sub"], tt / T, w[:, 0], sX)),
        "circles at t/T",
        np.round(cir[:, 0], 3),
        "error in x %.4f" % np.abs(cir[:, 1] - np.r_[z[0], so[:, 0]]).max(),
        "events",
        {A.KIND[i]: int((E[:, 1] == i).sum()) for i in (1, 2, 3, 4, 5)},
        "rests from",
        np.round(E[E[:, 1] == 4][:, 0] / T, 3),
        "to",
        np.round(E[E[:, 1] == 6][:, 0] / T, 3),
    )
print("--- Figure 10")
f = R.Fig("orbitA.pdf")
z = Z["A"]
E = A.events(p, z, T)
tt = np.unique(np.r_[np.linspace(0, T, 20001), E[:, 0]])
w = A.trace(p, z, tt)
q = R.lines(f, 0, "blue")[0]
print(
    "(a) curve off by %.2f, %.2f pt" % gp(f, 0, q["sub"], tt / T, w[:, 0]),
    " force curve amplitude 0.7: off by %.2f, %.2f pt"
    % gp(f, 0, R.lines(f, 0, "gray140")[0]["sub"], tt / T, 0.7 * np.cos(tt)),
)
sx = R.scale(f, 0, "x")
sy = R.scale(f, 0, "y")
print(
    "   impacts at",
    np.round(E[:2, 0], 4),
    "speeds",
    np.round(E[:2, 3], 6),
    "marks at t =",
    [round(float(sx(R.center(m)[0])) * T, 4) for m in R.marks(f, 0, "black", "red")],
    "smallest speed",
    O.minspeed(0.4, 2.0, yA),
)
sx = R.scale(f, 1, "x")
sy = R.scale(f, 1, "y")
tt = np.linspace(0, T, 200001)
w = A.trace(p, z, tt)
X = R.inv(sx, f.axes[1][0], f.axes[1][1])
Y = R.inv(sy, f.axes[1][3], f.axes[1][2])
V = np.vstack([s for l in R.lines(f, 1, "blue") for s in l["sub"]])
print(
    "(b) farthest vertex from the trajectory %.2f pt" % cKDTree(np.c_[X(w[:, 0]), Y(w[:, 1])]).query(V)[0].max(),
    "marks",
    [
        (m["fill"], tuple(np.round((float(sx(R.center(m)[0])), float(sy(R.center(m)[1]))), 4)))
        for m in R.marks(f, 1, "black")
    ],
)
i = np.argmin(np.abs(w[:, 1]))
print(
    "   smallest speed %.4f at t = %.3f, between the left impact and the next right one: %s"
    % (abs(w[i, 1]), tt[i], tt[i] > E[1, 0] or tt[i] < E[0, 0])
)
print("--- Figure 11")
f = R.Fig("branchA.pdf")


def branch(bs):
    """A continued in b at k = 2, by Newton's method on the flight equations"""
    out = {}
    y = yA.copy()
    prev = None
    last = 0.4
    for b in bs:
        n = max(1, int(abs(b - last) / 2e-4))
        for q in np.linspace(last, b, n + 1)[1:]:
            y, e = O.solve(q, 2.0, y)
        last = b
        out[b] = y.copy()
    return out


up = branch(np.linspace(0.4, 0.4655, 120))
dn = branch(np.linspace(0.4, 0.3478, 120))
br = {**up, **dn}
B = np.array(sorted(br))
X_ = np.array([O.state(b, 2.0, br[b])[0] for b in B])
Ro = np.array([np.arccos(O.trace(b, 2.0, br[b]) / 2) / T for b in B])


def msp(b):
    y, e = O.solve(b, 2.0, br[min(br, key=lambda q: abs(q - b))])
    return O.minspeed(b, 2.0, y)


be = brentq(msp, 0.3478, 0.349, xtol=1e-12) if msp(0.3478) * msp(0.349) < 0 else None
print("smallest speed on A at b = .3478: %.2e, at .3479: %.2e" % (msp(0.3478), msp(0.3479)))
# end of the branch: linear extrapolation of the zero of the smallest speed
import itertools

bs = np.linspace(0.3477, 0.3480, 31)
m = np.array([msp(b) for b in bs])
be = np.interp(0, m, bs)
print(
    "end of the branch (smallest speed zero) f/F = %.5f" % be,
    " pitchfork where the trace of S1 is 2: %.7f"
    % brentq(lambda b: O.trace(b, 2.0, O.sym(b, 2.0, 1)) - 2, 0.45, 0.48, xtol=1e-14),
)
for k, Yv in ((0, X_), (1, Ro)):
    q = R.lines(f, k, "blue")[0]
    sx = R.scale(f, k, "x")
    sy = R.scale(f, k, "y")
    s = q["sub"][0]
    print(
        "   (%s) drawn from f/F = %.4f to %.4f, values %.4f to %.4f"
        % ("ab"[k], sx(s[0, 0]), sx(s[-1, 0]), sy(s[0, 1]), sy(s[-1, 1])),
        "largest error of a vertex in the value (inside .348..0.4655)",
        np.abs(sy(s[:, 1]) - np.interp(sx(s[:, 0]), B, Yv))[(sx(s[:, 0]) > B[0]) & (sx(s[:, 0]) < B[-1])].max(),
        "circles",
        len(R.marks(f, k, "red", "white")),
        "error",
        max(abs(sy(R.center(m)[1]) - np.interp(sx(R.center(m)[0]), B, Yv)) for m in R.marks(f, k, "red", "white")),
        "verticals",
        [(l["dash"], round(float(sx(l["sub"][0][0, 0])), 6)) for l in R.lines(f, k, "black", dash=True)],
    )
print(
    "   green lines at",
    [round(float(sy(l["sub"][0][0, 1])), 5) for l in R.lines(f, 1, "green")],
    "1/5, 1/4, 2/7, 1/3 =",
    0.2,
    0.25,
    round(2 / 7, 5),
    round(1 / 3, 5),
)
print("--- Figure 13")
f = R.Fig("four_motions.pdf")
for c, nm in (("red", "S2"), ("black", "S1"), ("green", "A'"), ("blue", "A")):
    z = Z[nm]
    E = A.events(p, z, T)
    tt = np.unique(np.r_[np.linspace(0, T, 20001), E[:, 0]])
    w = A.trace(p, z, tt)
    q = [l for l in R.lines(f, 0, c) if abs(l["width"] - 1.5) < 0.05]
    print(
        "   %s %s dash %s: off by %.2f, %.2f pt" % ((nm, c, q[0]["dash"]) + gp(f, 0, q[0]["sub"], tt / T, w[:, 0])),
        "impacts",
        int(np.isin(E[:, 1], (1, 2)).sum()),
        "events other than impacts",
        int(np.isin(E[:, 1], (3, 4, 5)).sum()),
    )
sx = R.scale(f, 0, "x")
print(
    "   dotted verticals at",
    [
        round(float(sx(l["sub"][0][0, 0])), 4)
        for l in R.lines(f, 0, "black", dash=True)
        if abs(l["sub"][0][0, 0] - l["sub"][0][1, 0]) < 0.01
    ],
)
print("--- Figure 14")
f = R.Fig("bifurcation.pdf")
y0, y1 = f.axes[0][3], f.axes[0][2]
sx = R.scale(f, 0, "x")
ph = lambda q: (q - y0) / (y1 - y0) * pi
for l in R.lines(f, 0):
    s = np.vstack(l["sub"])
    F_ = sx(s[:, 0])
    v = ph(s[:, 1])
    if l["stroke"] == "black" and np.ptp(s[:, 0]) < 0.01:
        print("   vertical at", round(float(F_[0]), 4))
        continue
    c = l["stroke"]
    ref = {
        "black": lambda b: np.arcsin(np.clip(pi * b / 2, -1, 1)),
        "red": lambda b: pi - np.arcsin(np.clip(pi * b / 2, -1, 1)),
        "blue": lambda b: np.interp(b, B, [br[q][0] for q in B]),
        "green": lambda b: np.interp(b, B, [br[q][2] - pi for q in B]),
    }[c]
    m = np.ones(len(F_), bool) if c in ("black", "red") else (F_ > B[0]) & (F_ < B[-1])
    sm = pi * F_ / 2
    print(
        "   (a) %s, dash %s: f from %.4f to %.4f, phase from %.3f to %.3f, largest error %.4f rad"
        % (c, l["dash"], F_.min(), F_.max(), v[0], v[-1], np.abs(v - ref(F_))[m].max())
    )
print(
    "   marks (a)",
    [
        (round(float(sx(R.center(m)[0])), 4), round(float(ph(R.center(m)[1])), 4))
        for m in R.marks(f, 0, "black", "white")
    ],
    " fold 2/pi = %.4f, pi/2 = %.4f" % (2 / pi, pi / 2),
    "phase of A at the ends",
    br[B[0]][0],
    br[B[0]][2] - pi,
    "S1 at the pitchfork",
    np.arcsin(pi * 0.4659036 / 2),
)
sx = R.scale(f, 1, "x")
sy = R.scale(f, 1, "y")
r1 = lambda b: (2 - O.trace(b, 2.0, O.sym(b, 2.0, 1))) / 4
for l in R.lines(f, 1):
    s = np.vstack(l["sub"])
    F_ = sx(s[:, 0])
    v = sy(s[:, 1])
    if np.ptp(s[:, 0]) < 0.01:
        print("   vertical at", round(float(F_[0]), 4))
        continue
    if np.ptp(s[:, 1]) < 0.01:
        print("   horizontal at", round(float(v[0]), 4))
        continue
    ref = (
        np.array([r1(min(max(b, 1e-9), 2 / pi - 1e-12)) for b in F_])
        if l["stroke"] == "black"
        else np.interp(F_, B, [(2 - O.trace(q, 2.0, br[q])) / 4 for q in B])
    )
    m = np.ones(len(F_), bool) if l["stroke"] == "black" else (F_ > B[0]) & (F_ < B[-1])
    print(
        "   (b) %s, dash %s: f from %.4f to %.4f, residue from %.3f to %.3f, largest error %.4f"
        % (l["stroke"], l["dash"], F_.min(), F_.max(), v[0], v[-1], np.abs(v - ref)[m].max())
    )
print(
    "   marks (b)",
    [
        (round(float(sx(R.center(m)[0])), 4), round(float(sy(R.center(m)[1])), 4))
        for m in R.marks(f, 1, "black", "white")
    ],
    " residue of S2 at .4: %.2f" % ((2 - O.trace(0.4, 2.0, S2)) / 4),
    "of S1 at .4 %.4f" % r1(0.4),
    "of A at .4 %.4f" % ((2 - O.trace(0.4, 2.0, yA)) / 4),
    "of A at the end %.4f" % ((2 - O.trace(B[0], 2.0, br[B[0]])) / 4),
)
