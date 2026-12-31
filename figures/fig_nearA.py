"""Four motions near A at the reference point: A, two motions in the island, and one that leaves it."""

from common import *
import theory as th

FOUR = [BLUE] * 4
LEGEND = [
    (
        "",
        [
            line(BLUE, "before the first velocity zero", lw=1.7),
            line(RED, "after it", lw=1.7),
            line(REF, "first velocity zero", ls=DASH, lw=1.2),
            locked("A"),
            RESTS,
            wall_line(),
        ],
    )
]
TITLE = [
    "$d=0$: the motion $A$",
    "$d=0.005$: in the island",
    "$d=0.012$: in the island",
    "$d=0.019$: the motion leaves",
]
b, k = 0.4, 2.0
zA = th.zA(b, k)
fig = figure(5.72, LEGEND)
N = 800
for j, (dv, l) in enumerate([(0.0, "ab"), (0.005, "cd"), (0.012, "ef"), (0.019, "gh")]):
    z = zA + np.array([0.0, dv])
    o, tz = vio.strobe(b, k, z, N)
    h = 0.97
    y0 = 5.72 - 0.22 - h - [0, 1.28, 2.56, 4.06][j]
    n0 = 0 if tz < 0 else int(tz / T) - 3
    ts, xs, vs, ev = motion(b, k, 1.0, z, (n0 + 8) * T, n=1600 * (n0 + 8))
    i = ts >= n0 * T
    ts, xs, vs = ts[i], xs[i], vs[i]
    print(
        "dv = %.3f: periods without velocity zero %d%s"
        % (dv, len(o), "" if tz < 0 else ", first zero at t/T = %.4f" % (tz / T)),
        " shown: ",
        counts(ev),
    )
    ax = box(fig, 0.46, y0, 2.80, h)
    ax.set_xlim(n0, n0 + 8)
    ax.set_ylim(-1.38, 1.38)
    walls(ax, -1, 1)
    i = ts <= (tz if tz >= 0 else 1e9)
    ax.plot(ts[i] / T, xs[i], color=FOUR[j], lw=1.7, zorder=3, gid="before")
    if (~i).any():
        ax.plot(ts[~i] / T, xs[~i], color=RED, lw=1.7, zorder=3, gid="after")
        draw_rests(ax, ev, (n0 + 8) * T, unit=T)
    if tz >= 0:
        ax.axvline(tz / T, color=REF, ls=DASH, lw=1.2, gid="zero")
        print("   rests:", [(round(r[0] / T, 3), round(r[1] / T, 3)) for r in rests(ev, (n0 + 8) * T)])
    ax.set_yticks([-1, 0, 1])
    ax.set_xticks(range(n0, n0 + 9, 2))
    ax.set_ylabel(PX, labelpad=1)
    letter(ax, l[0], TITLE[j])
    ax.set_xlabel(TIME, labelpad=0) if j > 1 else ax.set_xticklabels([])
    ax = box(fig, 3.84, y0, 1.09, h)
    if j < 3:
        if j:
            dots(ax, o, FOUR[j], ms=2.6, gid="orbit")
        fixed(ax, "A", zA)
        ax.set_xlim(0.02, 0.18)
        ax.set_ylim(0.505, 0.580)
        ax.set_xticks([0.05, 0.10, 0.15])
        ax.set_yticks([0.52, 0.54, 0.56])
        ax.set_xticklabels([]) if j < 2 else None
        ax.set_xlabel(PX, labelpad=0) if j == 2 else None
        tag(ax, 0.120, 0.5335, "$A$") if j == 0 else None
    else:
        o2, _ = vio.strobe(b, k, z, 12000, stop=False)
        n1 = len(o)
        ax.set_xlim(-1.14, 1.14)
        ax.set_ylim(-1.3, 1.45)
        walls(ax, -1, 1, vertical=True)
        ax.axhline(0, color=LIGHT, lw=0.6)
        dots(ax, o2[n1 + 20 :], RED, ms=2.8, gid="attractor")
        ax.plot(*np.vstack([z, o]).T, ".", color=FOUR[j], ms=3.8, mew=0, zorder=5, gid="orbit")
        fixed(ax, "A", zA, ms=4.0)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        label(
            ax, "stick\nattractor", "attractor", near(ax, *o2[n1 + 20 :].T, (0.715, -0.80)), (-0.18, -0.72), size=8.4
        )
    ax.set_ylabel(PV, labelpad=3 if j < 3 else 9)
    letter(ax, l[1], "at the times $kT$")
    ax.set_xlabel(PX, labelpad=0) if j == 3 else None
print(save(fig, "nearA"))
