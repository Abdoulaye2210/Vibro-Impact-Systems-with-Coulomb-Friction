"""A completed chatter at the reference point, f = 0.4, R = 2: started at t = -1.1 from (0.95, 0.30)."""

import numpy as np, vio
from style import *

b, k, h = 0.4, 2.0, 1.0
t0 = -1.1
a = np.arccos(b)
z, ev = vio.flow(b, k, (0.95, 0.30), t0=t0, t1=2.75)
imp = ev[ev[:, 0] == 1]
w = np.abs(imp[:, 4])
tinf = ev[ev[:, 0] == 6][0, 1]
trel = ev[ev[:, 0] == 7][0, 1]
print(
    "resolved impacts:",
    len(imp),
    " accumulation at t =",
    tinf,
    " force there",
    np.cos(tinf),
    " release at",
    trel,
    " pi - a =",
    np.pi - a,
)
r = w[1:] / w[:-1]
c1 = np.cos(imp[1:, 1])
pred = np.sqrt((c1 - b) / (c1 + b))
print(
    "ratios measured",
    np.round(r[:12], 5),
    "\n   formula      ",
    np.round(pred[:12], 5),
    "\n   limit",
    np.sqrt((np.cos(tinf) - b) / (np.cos(tinf) + b)),
)
print(
    "largest relative difference from the second impact on %.4f, over the last ten of twenty %.5f"
    % (np.abs(r / pred - 1)[:19].max(), np.abs(r / pred - 1)[9:19].max())
)
prod = w[0] * np.concatenate([[1], np.cumprod(pred)])
# the states at t = -1.1 that a chatter brings to rest on the right wall within the window
nx, nv = 700, 700
X = 0.86 + 0.14 * (np.arange(nx) + 0.5) / nx
V = -0.46 + 0.92 * (np.arange(nv) + 0.5) / nv
if not os.path.exists(DATA + "/chatter_set.npz"):
    M = np.zeros((nv, nx), bool)
    for j in range(nv):
        for i in range(nx):
            _, e = vio.flow(b, k, (X[i], V[j]), t0=t0, t1=a, maxev=400)
            M[j, i] = len(e) > 0 and e[-1, 0] == 6 and e[-1, 2] > 0 and not np.any((e[:, 0] == 4) | (e[:, 0] == 2))
    np.savez_compressed(DATA + "/chatter_set.npz", M=M)
M = np.load(DATA + "/chatter_set.npz")["M"]
area = M.mean() * 0.14 * 0.92
print(
    "area of the set %.4f" % area,
    " x from %.4f, v from %.4f to %.4f" % (X[M.any(0)][0], V[M.any(1)][0], V[M.any(1)][-1]),
)
S = [
    (0.905, 0.12),
    (0.925, 0.20),
    (0.95, 0.30),
    (0.975, 0.31),
    (0.985, 0.05),
    (0.94, -0.14),
    (0.965, -0.19),
    (0.99, -0.27),
]
ts = np.linspace(t0, 2.7, 6000)
XS = [vio.sample(b, k, s, ts, t0=t0)[0] for s in S]
fin = np.array([vio.flow(b, k, s, t0=t0, t1=2 * np.pi)[0] for s in S])
print("spread of the eight states at t = 2 pi:", np.ptp(fin, axis=0).max())
LEGEND = [
    (
        "(a)",
        [
            line(BLUE, "motion"),
            line(RED, r"accumulation time $t_{\infty}$", ls=DASH, lw=1.4),
            line(GREEN, "release from the wall", ls=DASH, lw=1.4),
        ],
    ),
    (
        "(b)",
        [
            mark("o", "speed $w_n$ after the impact $n$, integrator", WHITE, INK, ms=4.4, mew=1.0),
            line(RED, "$w_1$ times the product of the factors"),
        ],
    ),
    (
        "(c), (d)",
        [
            tile(PALE_BLUE, "states whose chatter ends on the wall", edge=BLUE, lw=0.8),
            several(
                "eight of them and their motions", mark("o", fc=TEXT, ec=TEXT, ms=4.0, mew=0), line(LIGHT, "", lw=1.4)
            ),
            line(RED, "one motion after the release", lw=2.4),
        ],
    ),
]
fig = figure(4.62, LEGEND)
ax = box(fig, 0.52, 2.80, 1.88, 1.60)
ax.set_xlim(t0, 2.7)
ax.set_ylim(-0.004, 0.062)
x = 1 - vio.sample(b, k, (0.95, 0.30), ts, t0=t0)[0]
for q, g, c in ((tinf, "accumulation", RED), (trel, "release", GREEN)):
    ax.axvline(q, color=c, ls=DASH, lw=1.4, gid=g)
ax.plot(ts, x, color=BLUE, lw=1.7, gid="motion")
ax.set_xticks([-1, 0, 1, 2])
ax.set_yticks([0, 0.02, 0.04, 0.06])
ax.set_xlabel(r"time $t$  [$1/\omega$]", labelpad=1)
ax.set_ylabel(r"$r-x$  [$F/\omega^2$]", labelpad=1)
letter(ax, "a", "distance to the wall")
label(ax, "impacts\naccumulate", "accumulation", (tinf, 0.0335), (0.10, 0.052))
label(ax, "release", "release", (trel, 0.0255), (1.47, 0.0155))
tag(ax, 0.5 * (tinf + trel), 0.0052, "at rest")
ax = box(fig, 3.05, 2.80, 1.88, 1.60)
grid(ax)
n = np.arange(1, len(w) + 1)
ax.set_xlim(0, 37.5)
ax.set_ylim(2e-14, 4)
ax.semilogy(n, w, "o", mfc=WHITE, mec=INK, ms=4.6, mew=0.9, zorder=3, gid="speeds")
ax.semilogy(n, prod, "-", color=RED, lw=1.5, zorder=5, gid="product")
q = np.sqrt((np.cos(tinf) - b) / (np.cos(tinf) + b))
y = prod[17] * 40
ax.plot([18, 25, 25, 18], [y, y, y * q**7, y], "-", color=INK, lw=1.0, zorder=4)
tag(ax, 25.7, y * q**3.0, "factor\n$%.3f$ per\nimpact" % q, size=8.2, ha="left")
print("slope triangle: factor", q)
ax.set_yticks([1e0, 1e-4, 1e-8, 1e-12])
ax.set_xticks([1, 10, 20, 30])
ax.set_xlabel("number $n$ of the impact", labelpad=1)
ax.set_ylabel(r"speed $w_n$  [$F/\omega$]", labelpad=0)
letter(ax, "b", "speed after the impacts")
label(ax, "integrator", "speeds", (12, w[11]), (20, 1.0e-1), gap=2.4)
label(ax, "product of the\nfactors (3.3)", "product", (23.5, np.sqrt(prod[22] * prod[23])), (12, 3e-11))
ax = box(fig, 0.52, 0.47, 1.88, 1.78)
ax.set_xlim(0.862, 1.012)
ax.set_ylim(-0.46, 0.46)
walls(ax, None, 1, vertical=True)
ax.contourf(X, V, M.astype(float), levels=[0.5, 1.5], colors=[PALE_BLUE])
q = ax.contour(X, V, M.astype(float), levels=[0.5], colors=BLUE, linewidths=1.5)
q.set_gid("edge")
for i, s in enumerate(S):
    ax.plot(*s, "o", mfc=TEXT, mec=WHITE, ms=5.0, mew=0.6, zorder=6, gid="starts")
ax.set_xticks([0.88, 0.92, 0.96, 1.0])
ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4])
ax.set_xlabel(POS, labelpad=1)
ax.set_ylabel(VEL, labelpad=1)
letter(ax, "c", "states at $t=-1.1$")
label(ax, "these states\ncome to rest\non the wall", "edge", (0.9155, -0.012), (0.8925, -0.26))
label(ax, "wall", "wall", (1.0, -0.40), (0.965, -0.40))
ax = box(fig, 3.05, 0.47, 1.88, 1.78)
ax.set_xlim(t0, 2.7)
ax.set_ylim(-0.007, 0.105)
ax.axvline(trel, color=GREEN, ls=DASH, lw=1.4, gid="release")
for i, x in enumerate(XS):
    ax.plot(ts, 1 - x, color=LIGHT, lw=1.2, gid="motions")
i = ts >= trel
ax.plot(ts[i], 1 - XS[2][i], color=RED, lw=2.6, zorder=5, gid="common")
ax.set_xticks([-1, 0, 1, 2])
ax.set_yticks([0, 0.05, 0.10])
ax.set_xlabel(r"time $t$  [$1/\omega$]", labelpad=1)
ax.set_ylabel(r"$r-x$  [$F/\omega^2$]", labelpad=1)
letter(ax, "d", "eight motions become one")
label(ax, "eight motions", "motions", near(ax, ts, 1 - XS[0], (-0.35, 0.052)), (0.75, 0.080))
label(ax, "one motion", "common", near(ax, ts[i], 1 - XS[2][i], (2.42, 0.015)), (1.27, 0.040))
print(save(fig, "chatter"))
