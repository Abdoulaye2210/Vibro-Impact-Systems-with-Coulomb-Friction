"""The driving force over one period, the friction threshold and the windows |c| > f, at f/F = 0.4."""

import numpy as np
from style import *

b = 0.4
a = np.arccos(b)
s = np.linspace(0, 2 * np.pi, 2001)
LEGEND = [
    (
        "",
        [
            line(BLUE, "$|c|>f$, a particle at rest starts to move", lw=2.4),
            line(RED, r"friction threshold $\pm f$", ls=DASH, lw=1.6),
            line(GRAY, r"$|c|\leq f$, a particle at rest stays at rest", lw=2.4),
            line(REF, "ends of the windows", ls=DOT, lw=0.9),
        ],
    )
]
fig = figure(2.62, LEGEND)
ax = box(fig, 0.70, 0.47, 4.20, 2.05)
ax.set_xlim(0, 2 * np.pi)
ax.set_ylim(-1.32, 1.32)
c = np.cos(s)
out = np.abs(c) > b
for q in (a, np.pi - a, np.pi + a, 2 * np.pi - a):
    ax.axvline(q, color=REF, ls=DOT, lw=0.9)
for m, y in ((c >= b, b), (c <= -b, -b)):
    ax.fill_between(s, y, c, where=m, fc=PALE_BLUE, ec="none", lw=0, zorder=0.6)
ax.axhline(0, color=LIGHT, lw=0.6)
for y in (b, -b):
    ax.axhline(y, color=RED, ls=DASH, lw=1.6, gid="threshold")
for m, col, g in ((out, BLUE, "above"), (~out, GRAY, "below")):
    ax.plot(s, np.where(m, c, np.nan), color=col, lw=2.4, zorder=4, gid=g)
ax.set_yticks([-1, -b, 0, b, 1])
ax.set_yticklabels(["$-1$", "$-f/F$", "$0$", "$f/F$", "$1$"])
ax.set_xticks([0, a, np.pi - a, np.pi, np.pi + a, 2 * np.pi - a, 2 * np.pi])
ax.set_xticklabels(["$0$", "$a$", r"$\pi-a$", r"$\pi$", r"$\pi+a$", r"$2\pi-a$", r"$2\pi$"])
ax.tick_params(labelsize=9.4)
ax.set_xlabel(r"phase $\omega t$  [radians]", labelpad=1)
ax.set_ylabel("force $c(t)$  [$F$]", labelpad=3)
for x in (0.40, np.pi, 2 * np.pi - 0.40):
    tag(ax, x, 0.62 if x != np.pi else -0.62, "window", halo=0)
label(ax, "driving force $c(t)$", "above", near(ax, s, c, (5.60, 0.77)), (3.14, 1.10))
label(ax, "friction threshold", "threshold", (3.62, b), (3.14, 0.74))
label(
    ax,
    "the particle\nstays at rest",
    "below",
    [near(ax, s, c, (1.72, -0.15)), near(ax, s, c, (4.56, -0.15))],
    (3.14, 0.0),
)
print("a =", a, " window length", 2 * a, " rest interval", np.pi - 2 * a)
print(save(fig, "forcing_windows"))
