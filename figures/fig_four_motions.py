"""The four locked motions with one impact on each wall per period at the reference point."""

from common import *
import theory as th

b, k = 0.4, 2.0
LEGEND = [
    (
        "",
        [
            line(COL["A"], "$A$, elliptic", lw=2.2),
            line(COL["S1"], "$S_1$, hyperbolic", ls=DASH, lw=1.7),
            wall_line(),
            line(COL["A'"], r"$A^{\prime}$, elliptic", lw=2.2),
            line(COL["S2"], "$S_2$, hyperbolic", ls=DASH, lw=1.7),
            line(REF, "the force changes its sign", ls=DOT, lw=1.2),
        ],
    )
]
fig = figure(2.98, LEGEND)
ax = box(fig, 0.62, 0.46, 4.30, 2.46)
ax.set_xlim(0, 1)
ax.set_ylim(-1.28, 1.28)
walls(ax, -1, 1, words=("left wall", "right wall"))
C = {}
for q in (0.25, 0.75):
    ax.axvline(q, color=REF, ls=DOT, lw=1.2, gid="sign")  # the force changes its sign
for nm, z, ls in (
    ("S2", th.zS2(b, k), DASH),
    ("S1", th.zS1(b, k), DASH),
    ("A'", th.zAp(b, k), "-"),
    ("A", th.zA(b, k), "-"),
):
    ts, xs, vs, ev = motion(b, k, 1.0, z, T)
    C[nm] = ts / T, xs
    ax.plot(ts / T, xs, color=COL[nm], ls=ls, lw=2.2 if nm[0] == "A" else 1.7, gid=nm)
    print(nm, z, [(vio.EV[int(e[0])], round(float(e[1]), 6)) for e in ev], " smallest speed %.4f" % np.abs(vs).min())
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_yticks([-1, -0.5, 0, 0.5, 1])
ax.set_yticklabels(["$-1$", "$-0.5$", "0", "0.5", "1"])
ax.set_xlabel(TIME, labelpad=1)
ax.set_ylabel(POS, labelpad=3)
label(ax, "$S_2$", "S2", near(ax, *C["S2"], (0.555, 0.62)), (0.625, 0.78))
label(ax, "$A$", "A", near(ax, *C["A"], (0.485, -0.52)), (0.425, -0.74))
label(ax, r"$A^{\prime}$", "A'", near(ax, *C["A'"], (0.955, 0.30)), (0.905, 0.62))
label(ax, "$S_1$", "S1", near(ax, *C["S1"], (0.655, -0.80)), (0.735, -0.86))
print(save(fig, "four_motions"))
