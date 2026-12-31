"""Time of the first velocity zero at the reference point, for the whole box and for the window of the islands."""

from common import *
import theory as th

b, k = 0.4, 2.0
A_ = np.load(DATA + "/fate_reference.npz")["tz"].astype(float)
B_ = np.load(DATA + "/survival.npz")["tz"].astype(float)
L = [np.where(t < 0, np.nan, np.log10(np.maximum(t, 1e-3))) for t in (A_, B_)]
a = np.arccos(b)
edge = -(np.sin(np.pi - a) + b * (np.pi - a))
print(
    "edge at v = %.6f; median times %.4f, %.4f periods; largest finite times %.1f, %.1f"
    % (edge, np.median(np.where(A_ < 0, 1e9, A_)), np.median(np.where(B_ < 0, 1e9, B_)), A_.max(), B_.max())
)
LEGEND = [
    ("", [tile(BLUE, "no velocity zero", edge=BLUE), line(INK, "frame of (b)", lw=1.2), locked("S1"), locked("S2")])
]
fig = figure(5.72, LEGEND)
cmap = HEAT.copy()
cmap.set_bad(BLUE)
w = (-0.95, 0.95, 0.25, 1.40)
zA, zB, z1, z2 = th.zA(b, k), th.zAp(b, k), th.zS1(b, k), th.zS2(b, k)


def ends(ax, *P):
    for g, p in P:
        ax.plot(*p, ".", ms=0.1, mew=0, alpha=0, gid=g)  # where the arrows end


ax = box(fig, 0.48, 2.72, 3.80, 2.78)
im = ax.imshow(
    np.ma.masked_invalid(L[0]),
    extent=(-1, 1, -2.2, 2.2),
    origin="lower",
    aspect="auto",
    cmap=cmap,
    vmin=-1,
    vmax=3,
    interpolation="nearest",
    rasterized=True,
)
ax.plot([w[0], w[1], w[1], w[0], w[0]], [w[2], w[2], w[3], w[3], w[2]], color=INK, lw=1.2, gid="frame")
ax.set_xlim(-1, 1)
ax.set_ylim(-2.2, 2.2)
ax.set_xticks([-1, -0.5, 0, 0.5, 1])
ax.set_xticklabels(["$-1$", "$-0.5$", "0", "0.5", "1"])
ax.set_yticks([-2, -1, 0, 1, 2])
ax.set_ylabel(VEL, labelpad=5)
letter(ax, "a", "all states between the walls")
ends(ax, ("quick", (0.55, -0.35)))
tag(ax, -0.755, 1.23, "frame of (b)", size=8.4, halo=0)
tag(ax, 0.42, -0.62, "the velocity vanishes early", halo=0)
label(ax, "islands: never", "islands", [(0.10, 0.60), (0.56, 1.14)], (0.13, 1.72))
ends(ax, ("islands", (0.10, 0.60)), ("islands", (0.56, 1.14)))
ax = box(fig, 0.48, 0.46, 3.80, 1.84)
ax.imshow(
    np.ma.masked_invalid(L[1]),
    extent=w,
    origin="lower",
    aspect="auto",
    cmap=cmap,
    vmin=-1,
    vmax=3,
    interpolation="nearest",
    rasterized=True,
)
fixed(ax, "S1", z1, halo=1.0)
fixed(ax, "S2", z2, halo=1.0)
ax.set_xlim(-0.95, 0.95)
ax.set_ylim(0.25, 1.40)
ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
ax.set_yticks([0.4, 0.8, 1.2])
ax.set_xlabel(POS, labelpad=1)
ax.set_ylabel(VEL, labelpad=1)
letter(ax, "b", "the framed part of (a)")
ends(ax, ("A", (zA[0], zA[1] + 0.03)), ("A'", (zB[0] - 0.045, zB[1])), ("filaments", (0.255, 0.80)))
label(ax, "island of $A$", "A", (zA[0], zA[1] + 0.03), (-0.10, 0.83))
label(ax, r"island of $A^{\prime}$", "A'", (zB[0] - 0.045, zB[1]), (0.22, 1.23))
label(ax, "long times close\nto the islands", "filaments", (0.255, 0.80), (-0.20, 1.10))
tag(ax, z1[0] + 0.075, z1[1], "$S_1$")
tag(ax, z2[0] + 0.08, z2[1], "$S_2$")
ca = box(fig, 4.36, 0.46, 0.14, 5.04)
cb = fig.colorbar(im, cax=ca, ticks=[-1, 0, 1, 2, 3])
cb.ax.set_yticklabels(["0.1", "1", "10", "100", "1000"])
cb.ax.tick_params(direction="in", length=3)
cb.outline.set_linewidth(0.7)
cb.outline.set_edgecolor(EDGE)
cb.set_label("time $t/T$ of the first velocity zero  [periods]", fontsize=9.4, labelpad=1)
print(save(fig, "firstzero"))
