"""Approach to the threshold f = 2F/pi at f = 0.4, R = 2: F = 0.95, 0.85 and 0.62."""

from common import *
import theory as th

f, R = 0.4, 2.0
LEGEND = [
    ("(a) to (d)", [line(BLUE, "motion $A$"), line(RED, "motion $S_1$"), locked("A"), locked("S1")]),
    (
        "(b), (d)",
        [
            points("orbits on closed curves", *shades(3), *shades(3, HOT)),
            points("orbits that leave", LIGHT, LIGHT, LIGHT),
        ],
    ),
    (
        "(e), (f)",
        [
            line(RED, "before the first velocity zero"),
            line(ORANGE, "after it"),
            line(REF, "first velocity zero", ls=DASH, lw=1.2),
        ],
    ),
    ("", [IMPACTS, wall_line()]),
]
RAYS = {
    "A": (0.012, 0.028, 0.044, 0.060, 0.075, 0.089, 0.099, 0.105, -0.086, -0.088, -0.090, -0.095),
    "S1": (
        0.012,
        0.030,
        0.048,
        0.066,
        0.084,
        0.102,
        0.120,
        0.138,
        0.154,
        0.168,
        0.180,
        -0.172,
        -0.180,
        0.190,
        0.195,
        -0.193,
    ),
}
fig = figure(5.80, LEGEND)
Y0 = lambda j: 5.80 - 1.92 * (j + 1) + 0.36


def panel_t(j, z, F, n, l, title):
    ts, xs, vs, ev = motion(f, R, F, z, n * T, n=8000)
    ax = box(fig, 0.44, Y0(j), 2.50, 1.34)
    ax.set_xlim(0, n)
    ax.set_ylim(-1.38, 1.38)
    walls(ax, -1, 1)
    ax.set_yticks([-1, 0, 1])
    ax.set_ylabel(PXR, labelpad=1)
    ax.set_xlabel(TIME, labelpad=0)
    letter(ax, l, title)
    return ax, ts, xs, vs, ev


for j, (F, nm, l) in enumerate([(0.95, "A", "ab"), (0.85, "S1", "cd")]):
    b, k = f / F, R / F
    z = th.zA(b, k) if nm == "A" else th.zS1(b, k)
    tr = th.trA(b, -th.rho(b, k)) if nm == "A" else th.trS(b, k, 1)
    print(
        "F = %.2f: %s at" % (F, nm),
        z * F,
        " trace %.6f" % tr,
        " rotation number %.5f" % (np.arccos(tr / 2) / T),
        " pair exists:",
        k < th.kpf(b),
    )
    ax, ts, xs, vs, ev = panel_t(
        j, z * F, F, 4, l[0], "$F=0.95$: locked motion $A$" if nm == "A" else "$F=0.85$: locked motion $S_1$"
    )
    ax.plot(ts / T, xs, color=COL[nm], gid="motion")
    marks(ax, ev, unit=T)
    ax.set_xticks(range(5))
    ax = box(fig, 3.56, Y0(j), 1.37, 1.34)
    _, _, J = vio.flow(b, k, z, jac=True)
    w, V = np.linalg.eig(J)
    X = np.array([V[:, 0].real, V[:, 0].imag]).T
    u = np.linalg.eigh(X @ X.T)[1][:, 1]
    u = u * np.sign(u[0])  # long axis of the linear ellipses
    stay, leave = [], []
    for r in RAYS[nm]:
        o, tz = vio.strobe(b, k, z + r / F * u, 4000)
        (leave if tz >= 0 else stay).append(o * F)
        print(
            "   distance %+.3f along the long axis: %s"
            % (r, "no velocity zero in 4,000 periods" if tz < 0 else "first velocity zero at t/T = %.1f" % (tz / T))
        )
    for o in leave:
        dots(ax, o, LIGHT, ms=1.5, gid="leave")
    for o, c in zip(stay, shades(len(stay), COOL if nm == "A" else HOT)):
        dots(ax, o, c, ms=1.7, gid="orbits")
    fixed(ax, nm, z * F)
    ax.set_xlabel(PXR, labelpad=0)
    ax.set_ylabel(PVR, labelpad=3)
    letter(ax, l[1], "around $A$" if nm == "A" else "around $S_1$")
    G = np.vstack(leave)
    E = np.vstack(stay)
    if nm == "A":
        ax.set_xlim(0.09, 0.335)
        ax.set_ylim(0.545, 0.74)
        ax.set_xticks([0.1, 0.2, 0.3])
        ax.set_yticks([0.55, 0.60, 0.65, 0.70])
        label(ax, "$A$", "A", z * F, (0.258, 0.588))
        label(ax, "orbits\nthat leave", "leave", near(ax, *G.T, (0.224, 0.679)), (0.1555, 0.7125))
    else:
        ax.set_xlim(0.02, 0.46)
        ax.set_ylim(0.53, 0.93)
        ax.set_xticks([0.1, 0.2, 0.3, 0.4])
        ax.set_yticks([0.6, 0.7, 0.8, 0.9])
        label(ax, "$S_1$", "S1", z * F, (0.40, 0.615))
        label(ax, "closed\ncurves", "orbits", near(ax, *E.T, (0.215, 0.755)), (0.118, 0.845))
F = 0.62
b, k = f / F, R / F
z = th.zS1(f / 0.64, R / 0.64) * 0.64
ax, ts, xs, vs, ev = panel_t(2, z, F, 8, "e", r"$F=0.62<\pi f/2$: the lock is lost")
tz = ev[ev[:, 0] >= 3][0, 1]
print(
    "F = 0.62: start",
    z,
    " first zero of the velocity at t/T =",
    tz / T,
    " events",
    [(int(e[0]), round(e[1] / T, 3)) for e in ev[:8]],
)
i = ts <= tz
ax.plot(ts[i] / T, xs[i], color=RED, gid="before")
ax.plot(ts[~i] / T, xs[~i], color=ORANGE, gid="after")
ax.axvline(tz / T, color=REF, ls=DASH, lw=1.2, gid="zero")
imp = ev[ev[:, 0] <= 2]
marks(ax, imp, unit=T)
ax.set_xticks(range(0, 9, 2))
rs = rests(ev, 8 * T)
print(
    "   rests per period:",
    len([1 for r in rs if r[0] > 4 * T]) / 4,
    " lengths",
    [round((r[1] - r[0]) / T, 4) for r in rs[-4:]],
)
label(ax, "first zero of the velocity", "zero", (tz / T, 0.42), (4.95, 0.42))
tag(ax, 5.0, -0.12, "sliding without impacts")
ax = box(fig, 3.56, Y0(2), 1.37, 1.34)
ax.set_xlim(-1.22, 1.22)
ax.set_ylim(-0.92, 0.92)
walls(ax, -1, 1, vertical=True)
ax.axhline(0, color=LIGHT, lw=0.6)
late = segments(ts[i], xs[i], vs[i], ev[ev[:, 1] <= tz])
for x, v in late:
    ax.plot(x, v, color=RED, lw=1.4, gid="before")
    if len(x) > 40:
        arrow(ax, x, v, 0.45, color=RED)
ax.plot(xs[~i], vs[~i], color=ORANGE, lw=1.8, gid="after")
ax.set_xticks([-1, 0, 1])
ax.set_yticks([-0.5, 0, 0.5])
ax.set_xlabel(PXR, labelpad=0)
ax.set_ylabel(PVR, labelpad=1)
letter(ax, "f", "the same motion")
label(ax, "end state", "after", near(ax, xs[ts > 6 * T], vs[ts > 6 * T], (-0.42, 0.18)), (0.42, 0.32))
print(save(fig, "threshold"))
