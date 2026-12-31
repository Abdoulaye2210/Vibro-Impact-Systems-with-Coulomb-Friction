"""F = 6, 12 and 50: position over time and trajectory in the plane."""

from common import *

LEGEND = [
    (
        "",
        [
            line(BLUE, "periodic motion", lw=1.8),
            line(RED, "motion at $F=50$", lw=1.4),
            IMPACTS,
            REVERSALS,
            mark("o", "state at $t=0$", ms=5.2, mew=1.2),
            wall_line(),
        ],
    )
]
f, R = 0.4, 2.0
fig = figure(5.88, LEGEND)
TITLE = ["$F=6$: a focus, two periods", "$F=12$: a focus, one period", "$F=50$: an aperiodic motion, one period"]
for j, (F, z0, n, col) in enumerate(
    [(6.0, (0.026747, -0.481606), 2, BLUE), (12.0, (0.474484, -0.910229), 1, BLUE), (50.0, None, 1, RED)]
):
    b, k = f / F, R / F
    if z0 is not None:
        z, err, J, ev = newton(b, k, np.array(z0) / F)
        mu = np.linalg.eigvals(J)
        print(
            "F = %g state (%.6f, %.6f) closure %.1e multipliers" % (F, z[0] * F, z[1] * F, err * F),
            np.round(mu, 4),
            "|mu| %.6f" % abs(mu[0]),
            " det %.6f" % np.linalg.det(J),
            " per period:",
            counts(ev),
        )
    else:
        o, _ = vio.strobe(b, k, (0.0, 0.0), 1000, stop=False)
        z = o[-1]
        print("F = 50: state after 1000 periods", z * F)
    h = 1.42
    y0 = 5.88 - 0.22 - h - 1.85 * j
    ts, xs, vs, ev2 = motion(f, R, F, z * F, n * T, n=12000)
    print("   shown:", counts(ev2), " largest speed %.2f" % np.abs(vs).max())
    ax = box(fig, 0.46, y0, 2.66, h)
    ax.set_xlim(0, n)
    ax.set_ylim(-1.36, 1.36)
    walls(ax, -1, 1)
    ax.plot(ts / T, xs, color=col, zorder=3, lw=1.8 if F < 50 else 1.3, gid="motion")
    marks(ax, ev2, unit=T, ms=4.8 if F < 50 else 3.4)
    ax.set_yticks([-1, 0, 1])
    tk = np.linspace(0, n, 5)
    ax.set_xticks(tk)
    ax.set_xticklabels(["%g" % q for q in tk])
    ax.set_ylabel(POSR, labelpad=1)
    letter(ax, "ace"[j], TITLE[j])
    ax.set_xlabel(TIME, labelpad=1) if j == 2 else None
    ts, xs, vs, ev1 = motion(f, R, F, z * F, T, n=12000)
    m = {6.0: 5, 12.0: 7.5, 50.0: 20}[F]
    ax = box(fig, 3.65, y0, 1.28, h)
    ax.set_xlim(-1.24, 1.24)
    ax.set_ylim(-m, m)
    walls(ax, -1, 1, vertical=True)
    ax.axhline(0, color=LIGHT, lw=0.6)
    plane(ax, ts, xs, vs, ev1, col, lw=1.6 if F < 50 else 1.1, heads=F < 50)
    ax.plot(z[0] * F, z[1] * F, "o", mfc=WHITE, mec=TEXT, mew=1.2, ms=5.4, zorder=8, gid="state")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks({6.0: [-4, 0, 4], 12.0: [-5, 0, 5], 50.0: [-15, 0, 15]}[F])
    ax.set_ylabel(VELR, labelpad=1)
    letter(ax, "bdf"[j], "in the plane")
    ax.set_xlabel(POSR, labelpad=1) if j == 2 else None
print(save(fig, "gallery2"))
