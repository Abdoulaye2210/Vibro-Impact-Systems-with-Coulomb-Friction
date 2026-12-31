"""The attracting motion of period T at F = 1.5, 3 and 4.5, over four periods."""

from common import *

LEGEND = [("", [line(BLUE, "attracting motion", lw=1.8), IMPACTS, REVERSALS, FORCE, wall_line()])]
f, R = 0.4, 2.0
fig = figure(4.44, LEGEND)
WORDS = {1: "one reversal", 2: "two reversals", 3: "three reversals", 4: "four reversals"}
for j, (F, z0, col) in enumerate(
    [(1.5, (0.627567, -0.118384), BLUE), (3.0, (0.406442, -0.670759), BLUE), (4.5, (0.215619, -0.829305), BLUE)]
):
    b, k = f / F, R / F
    z, err, J, ev = newton(b, k, np.array(z0) / F)
    print(
        "F = %.1f state (%.6f, %.6f) closure %.1e multipliers" % (F, z[0] * F, z[1] * F, err * F),
        np.round(np.linalg.eigvals(J), 4),
        " det %.6f" % np.linalg.det(J),
        " per period:",
        counts(ev),
    )
    y0 = 4.44 - 1.33 * (j + 1) + 0.01
    ts, xs, vs, ev4 = motion(f, R, F, z * F, 4 * T)
    print("   four periods:", counts(ev4))
    ax = box(fig, 0.46, y0, 4.47, 1.08)
    ax.set_xlim(0, 4)
    ax.set_ylim(-1.40, 1.40)
    walls(ax, -1, 1)
    force(ax, 4 * T, 0.6, n=1200)
    ax.plot(ts / T, xs, color=col, lw=1.8, zorder=3, gid="motion")
    marks(ax, ev4, unit=T)
    ax.set_yticks([-1, 0, 1])
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_ylabel(POSR, labelpad=1)
    ax.set_xlabel(TIME, labelpad=1) if j == 2 else ax.set_xticklabels([])
    letter(ax, "abc"[j], "$F=%g$: %s per period" % (F, WORDS[counts(ev)[2]]), dy=0.035)
    if j == 0:
        e = ev4[ev4[:, 0] == 3][1]
        t_ = np.linspace(0, 4 * T, 1200)
        label(ax, "reversal", "reversals", (e[1] / T, e[2]), (1.02, -0.30), gap=2.4)
        label(ax, "force", "force", near(ax, t_ / T, 0.6 * np.cos(t_), (0.47, -0.59)), (0.145, -0.80))
        e = ev4[ev4[:, 0] == 2][1]
        label(ax, "impact", "impacts", (e[1] / T, e[2]), (1.27, -0.68), gap=2.2)
print(save(fig, "gallery1"))
