"""The locked motions with one impact on each wall per period when the walls return the fraction e of the speed."""

from common import *
import theory as th
from scipy.optimize import brentq

b0, k0 = 0.4, 2.0
bb = np.pi * b0 / 2
pi = np.pi
Kf = (k0 * bb + np.sqrt(k0**2 + 4 * bb**2 - 4)) / (1 - bb**2)
ef = (Kf - pi) / (Kf + pi)
print("fold e_f = %.12f" % ef)


def sym(e, j):
    K = pi * (1 + e) / (1 - e)
    q = min(1.0, (k0 + K * bb) / np.sqrt(K * K + 4))
    d = np.arctan(2 / K)
    ph = d + (np.arcsin(q) if j == 1 else pi - np.arcsin(q))
    W = 2 * e * (np.sin(ph) - bb) / (1 - e)
    tr = 1 + e - e / W * (2 * np.sin(ph) + pi * np.cos(ph) + pi * e * (np.cos(ph) - b0))
    m = np.linalg.eigvals(np.array([[tr, -e * e], [1, 0]]))
    mu = np.sort(np.abs(m**2))[::-1]
    ys = pi / 2 + np.arcsin(b0)
    s = W + np.sin(ph) - np.sqrt(1 - b0**2) - b0 * (ys - ph) if ph <= ys else W
    return ph, W, mu, abs(tr) < 1 + e * e, s


def flight(ph, W, t):
    F = W * t + np.cos(ph + t) - np.cos(ph) + t * np.sin(ph) - b0 * t * t / 2
    u = W - np.sin(ph + t) + np.sin(ph) - b0 * t
    tp, tw = -(-np.sin(ph + t) + np.sin(ph) + t * np.cos(ph)) / u, -t / u
    return (
        F,
        u,
        np.array([[1 + tp, tw], [-np.cos(ph + t) * (1 + tp) + np.cos(ph) - b0 * tp, 1 - (np.cos(ph + t) + b0) * tw]]),
    )


def asym(e, y):
    """Newton's method for (phase, speed, length of the flight to the left wall) of the motion that continues A or A'"""
    y = np.array(y, float)

    def G(y):
        F1, u1, _ = flight(y[0], y[1], y[2])
        p2, W2 = y[0] + y[2] - pi, e * u1
        F2, u2, _ = flight(p2, W2, 2 * pi - y[2])
        return np.array([F1 - k0, F2 - k0, e * u2 - y[1]])

    for _ in range(60):
        g = G(y)
        J = np.empty((3, 3))
        for i in range(3):
            h = np.zeros(3)
            h[i] = 1e-7
            J[:, i] = (G(y + h) - G(y - h)) / 2e-7
        d = np.linalg.solve(J, g)
        y = y - d
        if np.abs(d).max() < 1e-13:
            break
    _, u1, D1 = flight(y[0], y[1], y[2])
    _, u2, D2 = flight(y[0] + y[2] - pi, e * u1, 2 * pi - y[2])
    E = np.diag([1, e])
    M = E @ D2 @ E @ D1
    mu = np.sort(np.abs(np.linalg.eigvals(M)))[::-1]
    return y, mu, np.trace(M), np.linalg.det(M)


epf = brentq(
    lambda e: (lambda r: 1 + e * e - (r[0]))(
        (lambda ph, W, *_: (-(1 + e - e / W * (2 * np.sin(ph) + pi * np.cos(ph) + pi * e * (np.cos(ph) - b0))), 0))(
            *sym(e, 1)
        )
    ),
    0.45,
    0.9,
    xtol=1e-14,
)
print("pitchfork e = %.12f" % epf)


def disc(e):
    ph, W, *_ = sym(e, 1)
    tr = 1 + e - e / W * (2 * np.sin(ph) + pi * np.cos(ph) + pi * e * (np.cos(ph) - b0))
    return tr * tr - 4 * e * e


g = np.linspace(ef + 1e-6, 0.6, 4000)
v = np.array([disc(e) for e in g])
i = np.where(v[1:] * v[:-1] < 0)[0]
print("S1 changes between node and focus at", [round(brentq(disc, g[j], g[j + 1], xtol=1e-13), 9) for j in i])
print("smallest speed at the fold %.6f; S1 e=.2: phase %.6f" % (sym(ef * (1 + 1e-13), 1)[4], sym(0.2, 1)[0]))
ph, d, W, WL = th.A(b0, k0)
y = np.array([ph, W, d])
es = np.concatenate([np.linspace(1, epf + 2e-3, 500), epf + 2e-3 * np.linspace(1, 0.02, 80)[1:] ** 2])
PA, MU, TR = [], [], []
for e in es:
    y, mu, tr, dt = asym(e, y)
    PA.append(y.copy())
    MU.append(mu)
    TR.append((tr, dt))
PA, MU, TR = np.array(PA), np.array(MU), np.array(TR)
foc = TR[:, 0] ** 2 < 4 * TR[:, 1]
print(
    "A: focus down to e = %.4f" % es[foc].min(),
    "  A at e = 1: trace %.10f" % TR[0, 0],
    " attracting for e < 1 except e =",
    es[1:][MU[1:, 0] >= 1],
    " det/e^4 - 1: %.1e" % np.abs(TR[:, 1] / es**4 - 1).max(),
)
# check with the integrator at e = 0.9 and e = 0.7
for e in (0.9, 0.7):
    j = int(np.argmin(np.abs(es - e)))
    yy, mu, *_ = asym(e, PA[j])
    x, v = th.flightpos(yy[0] + yy[2], e * flight(yy[0], yy[1], yy[2])[1], 2 * pi, k0 / 2, b0, 1)
    zf, ev, J = vio.flow(b0, k0, (x, v), e=e, jac=True)
    print(
        "   e = %.1f: closure in the integrator %.1e, moduli" % (e, np.abs(zf - [x, v]).max()),
        np.sort(np.abs(np.linalg.eigvals(J)))[::-1],
        mu,
    )
ap = PA[:, 0] + PA[:, 2] - pi  # phase of the right impact of A' = departure phase of A from the left wall minus pi
LEGEND = [
    (
        "(a), (b)",
        [
            line(COL["S1"], "$S_1$", lw=1.8),
            line(COL["S2"], "$S_2$", ls=DASHED, lw=1.8),
            line(COL["A"], "$A$", lw=2.2),
            line(COL["A'"], r"$A^{\prime}$", lw=2.2),
        ],
    ),
    ("(a)", [line(GRAY, "solid: attracting", lw=1.5), line(GRAY, "dashed: saddle", ls=DASHED, lw=1.5)]),
    ("(b)", [line(REF, "modulus one", ls=DOT, lw=1.3)]),
]
fig = figure(2.78, LEGEND)
H = 2.10
y0 = 0.46
D_ = dict(ls="none", marker="o", mfc=TEXT, mec=TEXT, mew=0, ms=4.8, zorder=8)
ax = box(fig, 0.46, y0, 1.98, H)
grid(ax)
e1 = np.concatenate([ef + (epf - ef) * np.linspace(0, 1, 400) ** 2])
s1 = [sym(e, 1)[0] for e in e1]
ax.plot(e1, s1, color=COL["S1"], lw=1.8, gid="S1")
e2 = np.linspace(epf, 1 - 1e-9, 200)
ax.plot(e2, [sym(e, 1)[0] for e in e2], color=COL["S1"], ls=DASHED, lw=1.8, gid="S1")
e3 = ef + (1 - 1e-9 - ef) * np.linspace(0, 1, 500) ** 2
s3 = [sym(e, 2)[0] for e in e3]
ax.plot(e3, s3, color=COL["S2"], ls=DASHED, lw=1.8, gid="S2")
ax.plot(es, PA[:, 0], color=COL["A"], lw=2.2, gid="A")
ax.plot(es, ap, color=COL["A'"], lw=2.2, gid="A'")
ax.plot(epf, sym(epf, 1)[0], gid="pitchfork", **D_)
ax.plot(ef, sym(ef * (1 + 1e-13), 1)[0], gid="fold", **D_)
ax.set_xlim(0, 1)
ax.set_ylim(0, 3)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_yticks([0, 1, 2, 3])
ax.set_xlabel("restitution coefficient $e_r$", labelpad=1)
ax.set_ylabel(r"phase $\varphi$  [radians]", labelpad=1)
letter(ax, "a", "phase of the departure")
tag(ax, 0.60, 2.60, "$S_2$")
label(ax, "fold", "fold", (ef, sym(ef * (1 + 1e-13), 1)[0]), (0.115, 1.42), gap=2.4)
label(ax, "pitchfork", "pitchfork", (epf, sym(epf, 1)[0]), (0.46, 0.55), gap=2.4)
tag(ax, 0.375, 1.60, "$S_1$")
tag(ax, 0.88, 1.33, "$A$")
tag(ax, 0.795, 0.38, r"$A^{\prime}$")
ax = box(fig, 3.03, y0, 1.90, H)
grid(ax)
m1 = np.array([sym(e, 1)[2] for e in np.concatenate([e1[1:], e2])])
ee = np.concatenate([e1[1:], e2])
ax.axhline(1, color=REF, ls=DOT, lw=1.3, gid="one")
ax.plot(ee, m1[:, 0], color=COL["S1"], lw=1.8, gid="S1")
ax.plot(ee, m1[:, 1], color=COL["S1"], lw=1.8, gid="S1")
ax.plot(es, MU[:, 0], color=COL["A"], lw=2.2, gid="A")
ax.plot(es, MU[:, 1], color=COL["A"], lw=2.2, gid="A")
ax.set_xlim(0, 1)
ax.set_ylim(0, 3.2)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_yticks([0, 1, 2, 3])
ax.set_xlabel("restitution coefficient $e_r$", labelpad=1)
ax.set_ylabel(r"moduli $|\mu_{1,2}|$", labelpad=4)
letter(ax, "b", "moduli of the multipliers")
label(ax, "$S_1$ becomes\na saddle", "S1", near(ax, ee, m1[:, 0], (0.70, 1.30)), (0.42, 1.95))
tag(ax, 0.795, 0.83, "$A$")
tag(ax, 0.925, 1.70, "$S_1$")
tag(ax, 0.885, 0.13, "$S_1$")
print("multipliers of S1 at e = 1:", sym(1 - 1e-9, 1)[2])
print(save(fig, "multipliers"))
