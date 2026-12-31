"""The attracting focus and the saddle of period T at F = 3."""

from common import *

F, f, R = 3.0, 0.4, 2.0
b, k = f / F, R / F
LEGEND = [
    (
        "",
        [
            line(BLUE, "attracting focus", lw=1.9),
            line(RED, "saddle", lw=1.9),
            FORCE,
            mark("o", "state at $t=0$", ms=5.2, mew=1.2),
            IMPACTS,
            REVERSALS,
            wall_line(),
        ],
    )
]
fig = figure(4.12, LEGEND)
TITLE = ["attracting focus", "saddle"]
for j, (z0, col, l) in enumerate([((0.406442, -0.670759), BLUE, "ab"), ((0.199179, -1.400233), RED, "cd")]):
    z, err, J, ev = newton(b, k, np.array(z0) / F)
    mu = np.linalg.eigvals(J)
    print(
        "state (%.6f, %.6f)  closure %.1e  multipliers" % (z[0] * F, z[1] * F, err * F),
        np.round(mu, 6),
        " |mu|",
        np.round(np.abs(mu), 6),
        " trace %.6f det %.6f" % (np.trace(J), np.linalg.det(J)),
        " impacts right, left, reversals, rests",
        counts(ev),
    )
    h = 1.46
    y0 = 4.12 - 0.22 - h - 1.76 * j
    ts, xs, vs, ev2 = motion(f, R, F, z * F, 2 * T)
    ax = box(fig, 0.46, y0, 2.62, h)
    ax.set_xlim(0, 2)
    ax.set_ylim(-1.36, 1.36)
    walls(ax, -1, 1)
    force(ax, 2 * T, 0.6)
    ax.plot(ts / T, xs, color=col, lw=1.9, zorder=3, gid="motion")
    marks(ax, ev2, unit=T)
    ax.set_yticks([-1, 0, 1])
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.set_xticklabels(["0", "0.5", "1", "1.5", "2"])
    ax.set_ylabel(POSR, labelpad=1)
    ax.set_xlabel(TIME, labelpad=1) if j else ax.set_xticklabels([])
    letter(ax, l[0], TITLE[j] + ", two periods")
    q = ev2[ev2[:, 0] == 3][2 if j == 0 else 0]
    label(ax, "reversal", "reversals", (q[1] / T, q[2]), (1.02, -0.30) if j == 0 else (0.18, -0.62), gap=2.4)
    ts, xs, vs, ev1 = motion(f, R, F, z * F, T)
    ax = box(fig, 3.61, y0, 1.32, h)
    ax.set_xlim(-1.24, 1.24)
    ax.set_ylim(-3.1, 3.1)
    walls(ax, -1, 1, vertical=True)
    ax.axhline(0, color=LIGHT, lw=0.6)
    plane(ax, ts, xs, vs, ev1, col, lw=1.8)
    jumps(ax, ev1)
    e = ev1[ev1[:, 0] == 3]
    ax.plot(e[:, 2], 0 * e[:, 2], "o", mfc=TEXT, mec=TEXT, mew=0, ms=4.6, zorder=7, gid="reversals")
    ax.plot(z[0] * F, z[1] * F, "o", mfc=WHITE, mec=TEXT, mew=1.2, ms=5.4, zorder=8, gid="state")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-2, 0, 2])
    ax.set_ylabel(VELR, labelpad=1)
    ax.set_xlabel(POSR, labelpad=1) if j else ax.set_xticklabels([])
    letter(ax, l[1], "in the plane")
print(save(fig, "coexist"))
