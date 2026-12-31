"""Two solutions at omega = 1, R = 2, f = 0.4: (a) F = 0.55 from (0, 1.5), (b) F = 1.2 from (-0.95, 0.95) and (-0.95, 1.00)."""

from common import *

ts, xs, vs, ev = motion(0.4, 2.0, 0.55, (0, 1.5), 12.0)
print("(a)", [(int(e[0]), round(e[1], 4), round(e[2], 4)) for e in ev])
A_ = motion(0.4, 2.0, 1.2, (-0.95, 0.95), T)
B_ = motion(0.4, 2.0, 1.2, (-0.95, 1.00), T)
for q in (A_, B_):
    print("(b)", [(vio.EV[int(e[0])], round(e[1], 6), "x %.4f" % e[2], "speed %.6f" % abs(e[3])) for e in q[3]])
LEGEND = [
    ("(a)", [line(BLUE, "from $(0,1.5)$"), IMPACTS, REVERSALS, RESTS, wall_line()]),
    (
        "(b)",
        [
            line(BLUE, "from $(-0.95,0.95)$"),
            line(ORANGE, "from $(-0.95,1.00)$"),
            several("rests", line(REST, "", lw=3.6), line(LIGHT, "", lw=3.6)),
        ],
    ),
]
fig = figure(4.22, LEGEND)
ax = box(fig, 0.46, 2.54, 4.46, 1.46)
ax.set_xlim(0, 12)
ax.set_ylim(-1.38, 1.38)
walls(ax, -1, 1, words=("left wall", "right wall"))
ax.plot(ts, xs, color=BLUE, gid="motion")
draw_rests(ax, ev, 12.0)
marks(ax, ev)
ax.set_yticks([-1, 0, 1])
ax.set_xticks(range(0, 13, 2))
ax.set_xlabel(r"time $t$  [$1/\omega$]", labelpad=1)
ax.set_ylabel(POSR, labelpad=2)
letter(ax, "a", "weak force, $F=0.55$: the particle comes to rest twice per period")
r = rests(ev, 12.0)
e = ev[ev[:, 0] == 3][0]
label(ax, "reversal", "reversals", (e[1], e[2]), (3.15, 0.12), gap=2.6)
label(ax, "rests", "rests", [(0.5 * (q[0] + q[1]), q[2]) for q in r[:2]], (6.55, 0.30), gap=2.0)
e = ev[ev[:, 0] == 1][0]
label(ax, "impact", "impacts", (e[1], e[2]), (1.75, 0.62), gap=2.0)
ax = box(fig, 0.46, 0.46, 4.46, 1.46)
ax.set_xlim(0, 1)
ax.set_ylim(-1.38, 1.38)
walls(ax, -1, 1)
ax.plot(B_[0] / T, B_[1], color=ORANGE, gid="second")
ax.plot(A_[0] / T, A_[1], color=BLUE, gid="first")
for q, c, z_ in ((B_, LIGHT, 5), (A_, REST, 5.1)):
    draw_rests(ax, q[3], T, unit=T, color=c, zorder=z_)
ax.set_yticks([-1, 0, 1])
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_xlabel(TIME, labelpad=1)
ax.set_ylabel(POSR, labelpad=2)
letter(ax, "b", "two solutions from neighboring states, $F=1.2$")
label(ax, "from $(-0.95,1.00)$", "second", near(ax, B_[0] / T, B_[1], (0.105, -0.08)), (0.238, -0.45))
label(ax, "from $(-0.95,0.95)$", "first", near(ax, A_[0] / T, A_[1], (0.33, 0.12)), (0.47, 0.55))
r = rests(A_[3], T)[0]
label(ax, "each comes to rest once", "rests", (0.5 * (r[0] + r[1]) / T, r[2]), (0.79, 0.45), gap=2.0)
print(save(fig, "solutions"))
