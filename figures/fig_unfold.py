"""The chart on the unfolded line: the motion A over two periods, its position between the walls and its unfolded distance."""

from common import *
import theory as th

b, k = 0.4, 2.0
z = th.zA(b, k)
ts, xs, vs, ev = motion(b, k, 1.0, z, 2 * T, n=6000)
q0 = z[0] + 1
seg = np.concatenate([[0], np.cumsum(np.abs(np.diff(xs)))])
Q = q0 + seg  # length of the way travelled, counted from the left wall
ti = ev[ev[:, 0] <= 2][:, 1]
qi = np.interp(ti, ts, Q)
print("impacts at t/T =", np.round(ti / T, 4), " unfolded distances there, divided by R:", np.round(qi / 2, 6))
LEGEND = [
    ("(a), (b)", [line(BLUE, "motion $A$", lw=2.0), IMPACTS, line(LIGHT, "times of the impacts", ls=DOT, lw=1.3)]),
    ("(a)", [wall_line()]),
    (
        "(b)",
        [
            line(RED, r"walls, $q\in R\,\mathbb{Z}$", lw=1.5),
            tile(PALE_BLUE, "to the right", edge=AREA_BLUE),
            tile(WHITE, "to the left"),
        ],
    ),
]
fig = figure(4.10, LEGEND)
ax = box(fig, 0.62, 2.86, 4.30, 1.02)
ax.set_xlim(0, 2)
ax.set_ylim(-1.36, 1.36)
walls(ax, -1, 1)
for t in ti:
    ax.axvline(t / T, color=LIGHT, ls=DOT, lw=1.3, zorder=0.8)
ax.plot(ts / T, xs, color=BLUE, lw=2.0, gid="motion")
marks(ax, ev, unit=T)
ax.set_xticks([0, 0.5, 1, 1.5, 2])
ax.set_xticklabels([])
ax.set_yticks([-1, 0, 1])
ax.set_ylabel(POS, labelpad=7, fontsize=9.4)
letter(ax, "a", "between the walls: the particle goes to and fro")
ax = box(fig, 0.62, 0.46, 4.30, 2.06)
ax.set_xlim(0, 2)
ax.set_ylim(0, 5)
for j in range(0, 5, 2):
    ax.axhspan(j, min(j + 1, 5), fc=PALE_BLUE, ec="none", lw=0, zorder=0.4)
for t in ti:
    ax.axvline(t / T, color=LIGHT, ls=DOT, lw=1.3, zorder=0.8)
for j in range(1, 5):
    ax.axhline(j, color=RED, lw=1.5, zorder=2, gid="walls")
ax.plot(ts / T, Q / 2, color=BLUE, lw=2.0, zorder=4, gid="motion")
ax.plot(ti / T, qi / 2, "o", mfc=WHITE, mec=TEXT, ms=5.0, mew=1.2, zorder=6, gid="passages")
ax.set_xticks([0, 0.5, 1, 1.5, 2])
ax.set_xticklabels(["0", "0.5", "1", "1.5", "2"])
ax.set_yticks([0, 1, 2, 3, 4, 5])
ax.set_xlabel(TIME, labelpad=1)
ax.set_ylabel("unfolded distance $q$  [$R$]", labelpad=8)
letter(ax, "b", "on the unfolded line: the same motion only goes forward")
label(ax, "impact on the right wall", "passages", (ti[0] / T, qi[0] / 2), (0.62, 0.50), gap=2.6)
label(ax, "impact on the left wall", "passages", (ti[1] / T, qi[1] / 2), (1.02, 1.48), gap=2.6)
label(ax, "motion $A$", "motion", near(ax, ts / T, Q / 2, (1.40, 3.6)), (1.23, 4.35))
print(save(fig, "unfold"))
