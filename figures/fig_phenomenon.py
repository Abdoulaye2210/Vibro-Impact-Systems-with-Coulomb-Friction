"""Two motions with the same parameters, f = 0.3, R = 10, and the stroboscopic plane around S1."""

import numpy as np, vio, theory as th
from style import *

b, k = 0.3, 10.0
T = vio.TP
q1, q2 = (2.60, 3.10), (0.239, 1.998)
ts = np.linspace(0, 9 * T, 9001)
x1, v1 = vio.sample(b, k, q1, ts)
x2, v2 = vio.sample(b, k, q2, ts)
z = th.zS1(b, k)
_, t1 = vio.strobe(b, k, q1, 20000)
_, t2 = vio.strobe(b, k, q2, 50)
print("first zero of the velocity: first motion", t1, " second motion t/T =", t2 / T)


def per(z0, m, it=60):
    """periodic orbit of period m of the stroboscopic map by Newton's method"""
    y = np.array(z0, float)
    for _ in range(it):
        w = y.copy()
        J = np.eye(2)
        for _ in range(m):
            w, ev, Jk = vio.flow(b, k, w, jac=True)
            J = Jk @ J
        d = np.linalg.solve(J - np.eye(2), w - y)
        y = y - d
        if np.abs(d).max() < 1e-14:
            break
    return y, np.trace(J)


p5, tr5 = per((0.75, 3.1), 5)
print("elliptic orbit of period five:", p5, "trace", tr5)
main = [
    vio.strobe(b, k, z + r * np.array([-1.0, -0.30]), 2500)[0]
    for r in (0.10, 0.27, 0.45, 0.64, 0.83, 1.02, 1.20, 1.31)
]
isl = [vio.strobe(b, k, p5 + r * np.array([1.0, 0.0]), 3000)[0] for r in (0.06, 0.14, 0.23, 0.33, 0.44, 0.55)]
lay = [
    vio.strobe(b, k, s, 6000)[0]
    for s in [(0.10, 3.12), (-0.15, 3.12), (1.2, 4.05), (1.4, 2.6), (1.05, 2.75), (0.02, 3.10)]
]
print("periods without zero:", [len(o) for o in main], [len(o) for o in isl], [len(o) for o in lay])
zc = np.load(DATA + "/curves.npz")["z1"]
LEGEND = [
    ("(a), (b)", [line(BLUE, "never stops"), line(RED, "stops at $t=4.42\\,T$"), wall_line()]),
    (
        "(c)",
        [
            points("orbits around $S_1$", *shades(4)),
            points("in the chain", *shades(3, AMBER)),
            points("between them", LIGHT, LIGHT, LIGHT),
            locked("S1"),
            line(RED, "invariant curve, proved", lw=2.6),
            several(
                "starts of (a) and (b)",
                mark("D", fc=BLUE, ec=WHITE, mew=0.5, ms=5),
                mark("D", fc=RED, ec=WHITE, mew=0.5, ms=5),
            ),
        ],
    ),
]
fig = figure(3.72, LEGEND)
for j, (x, c, l, t) in enumerate(
    [(x1, BLUE, "a", "a motion that never stops"), (x2, RED, "b", "a motion that stops")]
):
    ax = box(fig, 0.36, 2.12 - 1.65 * j, 2.14, 1.38)
    ax.set_xlim(0, 9)
    ax.set_ylim(-6.6, 6.6)
    walls(ax, -5, 5, words=("left wall", "right wall") if j == 0 else None)
    ax.plot(ts / T, x, color=c, lw=1.5, gid="motion")
    ax.set_yticks([-5, 0, 5])
    ax.set_xticks([0, 3, 6, 9])
    ax.set_ylabel(PX, labelpad=-1)
    letter(ax, l, t)
    if j:
        ax.set_xlabel(TIME, labelpad=1)
        i = np.searchsorted(ts, t2)
        ax.plot(ts[i] / T, x[i], "o", color=TEXT, ms=4.6, mew=0, zorder=6, gid="first zero")
        label(ax, "first zero of\nthe velocity", "first zero", (ts[i] / T, x[i]), (6.7, -2.5), ha="center")
    else:
        ax.set_xticklabels([])
ax = box(fig, 2.98, 0.47, 1.98, 3.03)
ax.set_xlim(-1.35, 5.45)
ax.set_ylim(1.7, 5.05)
walls(ax, None, 5, vertical=True)
for o in lay:
    dots(ax, o, LIGHT, ms=1.5)
for c, o in zip(shades(len(main)), main):
    dots(ax, o, c, ms=1.9)
for c, o in zip(shades(len(isl), AMBER), isl):
    dots(ax, o, c, ms=1.7, gid="islands")
o = np.argsort(np.arctan2(zc[:, 1] - z[1], zc[:, 0] - z[0]))
zc = np.vstack([zc[o], zc[o[:1]]])
ax.plot(zc[:, 0], zc[:, 1], color=RED, lw=2.6, zorder=5, gid="curve")
fixed(ax, "S1", z)
ax.plot(*q1, "D", color=BLUE, mec=WHITE, mew=0.7, ms=6.4, zorder=10, gid="start a")
ax.plot(*q2, "D", color=RED, mec=WHITE, mew=0.7, ms=6.4, zorder=10, gid="start b")
ax.set_xticks([0, 1, 2, 3, 4, 5])
ax.set_xlabel(POS, labelpad=1)
ax.set_ylabel(VEL, labelpad=2)
letter(ax, "c", "states at the times $kT$")
label(ax, "proved\ninvariant curve", "curve", near(ax, zc[:, 0], zc[:, 1], (2.45, 4.1)), (0.22, 4.72))
label(ax, "start of (a)", "start a", q1, (3.86, 2.42))
label(ax, "start of (b)", "start b", q2, (1.62, 1.83), ha="center")
label(
    ax,
    "chain of\nfive islands",
    "islands",
    [near(ax, *np.vstack(isl[3:]).T, (0.62, 3.40)), near(ax, *np.vstack(isl[3:]).T, (1.55, 4.0))],
    (-0.24, 3.98),
)
print(save(fig, "phenomenon"))
