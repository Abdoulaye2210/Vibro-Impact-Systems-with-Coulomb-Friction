"""The homoclinic motion of S1 at the reference point: position against time, and distance from S1 at the times kT."""

from common import *
import theory as th

b, k = 0.4, 2.0
q = np.load(DATA + "/homoclinic.npz")
p, A1, A2, lu, ls, s, r = q["p"], q["A1"], q["A2"], float(q["lu"]), float(q["ls"]), float(q["s"]), float(q["r"])
Zk = {j: A1[j] for j in range(16)}
Zk.update({15 + j: A2[j] for j in range(1, len(A2))})
dist = {j: np.hypot(*(Zk[j] - p)) for j in Zk}
for j in range(-4, 0):
    dist[j] = abs(s) * lu**j
for j in range(1, 3):
    dist[15 + 18 + j] = abs(r) * ls**j
print("distance of zeta_k from S1:", {j: float("%.3g" % dist[j]) for j in (0, 5, 10, 14, 15, 16, 20, 25, 30, 33)})
print(
    "growth per period, k = 0..10:",
    np.round([dist[j + 1] / dist[j] for j in range(0, 10)], 4),
    " decay, k = 20..32:",
    np.round([dist[j + 1] / dist[j] for j in range(20, 33)], 4),
    " multipliers",
    lu,
    ls,
)
LEGEND = [
    (
        "(a)",
        [
            line(BLUE, "homoclinic motion", lw=1.8),
            line(RED, "$S_1$", ls=DASHED, lw=1.5),
            wall_line(),
            line(FAINT, "times $kT$", lw=0.9),
        ],
    ),
    (
        "(b)",
        [
            mark("o", r"distance of $\zeta_k$ from $S_1$", WHITE, INK, ms=4.6, mew=1.0),
            line(RED, "growth by the factor 3.047", lw=1.6),
            line(BLUE, "decay by the factor 0.328", lw=1.6),
        ],
    ),
]
fig = figure(4.28, LEGEND)
ax = box(fig, 0.62, 2.56, 4.27, 1.50)
ax.set_xlim(9, 23)
ax.set_ylim(-1.32, 1.32)
walls(ax, -1, 1)
ts0 = np.linspace(0, T, 500)
xs1, _ = vio.sample(b, k, p, ts0)
H = []
for j in range(9, 23):
    x, v = vio.sample(b, k, Zk[j], ts0)
    assert vio.strobe(b, k, Zk[j], 1)[1] < 0
    ax.plot(j + ts0 / T, xs1, color=RED, lw=1.5, ls=DASHED, gid="S1")
    ax.plot(j + ts0 / T, x, color=BLUE, lw=1.8, gid="homoclinic")
    H.append(np.column_stack([j + ts0 / T, x]))
    if j > 9:
        ax.axvline(j, color=FAINT, lw=0.8, zorder=0.6)
ax.set_xticks(range(9, 24, 2))
ax.set_yticks([-1, 0, 1])
ax.set_xlabel(TIME, labelpad=0)
ax.set_ylabel(POS, labelpad=8)
letter(ax, "a", "a motion that leaves $S_1$ and comes back to it")
tag(ax, 11.0, 1.16, "almost $S_1$", size=8.4, halo=0)
tag(ax, 15.0, 1.16, "away from $S_1$", size=8.4, halo=0)
tag(ax, 20.5, 1.16, "almost $S_1$ again", size=8.4, halo=0)
ax = box(fig, 0.62, 0.46, 4.27, 1.60)
grid(ax)
ax.set_xlim(-5, 36)
ax.set_ylim(1e-10, 9)
J = sorted(dist)
K1 = np.arange(-4, 15)
K2 = np.arange(17, 36)
w1, w2 = abs(s) * lu ** K1.astype(float), abs(r) * ls ** (K2.astype(float) - 33)
for K_, w_, g, c in ((K1, w1, "growth", RED), (K2, w2, "decay", BLUE)):
    ax.semilogy(K_, w_, color=c, lw=1.6, zorder=6, gid=g)
ax.semilogy(J, [dist[j] for j in J], "o", mfc=WHITE, mec=INK, ms=4.4, mew=1.0, zorder=5, gid="distance")
for x_, n_, l_, y_, side in (
    (6, 4, lu, abs(s) * lu**6.0 / 60, 1),
    (24, 4, ls, abs(r) * ls ** (24.0 - 33) / 60, -1),
):  # slope triangles: factor per period
    X_ = [x_, x_ + n_, x_ + n_, x_] if side > 0 else [x_, x_, x_ + n_, x_]
    Y_ = [y_, y_, y_ * l_**n_, y_] if side > 0 else [y_, y_ * l_**n_, y_ * l_**n_, y_]
    ax.plot(X_, Y_, "-", color=INK, lw=1.0, zorder=4)
    tag(
        ax,
        x_ + n_ + 0.5 if side > 0 else x_ - 0.5,
        y_ * l_ ** (0.5 * n_),
        r"$\times %.3f$" % l_,
        size=8.4,
        ha="left" if side > 0 else "right",
    )
ax.set_xticks(range(0, 36, 5))
ax.set_yticks([1e-9, 1e-6, 1e-3, 1])
ax.set_xlabel("time $k$  [periods]", labelpad=1)
ax.set_ylabel(r"distance $|\zeta_k-S_1|$", labelpad=1)
letter(ax, "b", r"distance between the two motions at the times $kT$")
label(ax, "grows by the factor\n3.047 per period", "growth", (5, w1[9]), (0.6, 3e-3), gap=1.0)
label(
    ax, "shrinks by the factor\n0.328 per period", "decay", (25.5, abs(r) * ls ** (25.5 - 33)), (30.0, 4e-3), gap=1.0
)
label(ax, r"$0.47$ at $k=15$", "distance", (15, dist[15]), (15.2, 2.2e-3), gap=2.6)
print(save(fig, "homoclinic"))
