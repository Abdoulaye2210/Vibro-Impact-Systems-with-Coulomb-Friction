"""Largest friction beta_q at which the locked motions of the type q = k/n exist, against the gap, on logarithmic axes, with the powers of the theorem."""

import json
from common import *

Q = json.load(open(os.path.join(HERE, "..", "global", "betaq_finite.json")))  # written by ../global/betaq_finite.py
STY = {
    "1/1": (INK, "$1$"),
    "3/1": (GRAY, "$3$"),
    "2/1": (BLUE, "$2$"),
    "5/3": (GREEN, r"$\frac{5}{3}$"),
    "3/2": (RED, r"$\frac{3}{2}$"),
    "4/3": (ORANGE, r"$\frac{4}{3}$"),
    "1/3": (BLUE, r"$\frac{1}{3}$"),
    "1/2": (GREEN, r"$\frac{1}{2}$"),
    "3/5": (RED, r"$\frac{3}{5}$"),
    "2/3": (ORANGE, r"$\frac{2}{3}$"),
}
ORDER = {"2/1": 2, "5/3": 3, "3/2": 4, "4/3": 6, "1/3": 3, "1/2": 4, "3/5": 5, "2/3": 6}
LEGEND = [
    (
        "(a), (b)",
        [
            line(INK, "largest friction of the type $q$", lw=2.0),
            mark("o", "a velocity zero appears", TEXT, TEXT, ms=4.6, mew=0),
            line(INK, r"power $\kappa^{-(m-1)}$ through the last point", ls=DOT, lw=1.4),
        ],
    )
]
fig = figure(2.92, LEGEND)


def triangle(ax, x, y, slope, f, dx=1.17):
    ax.plot([x, f * x, f * x, x], [y, y, y * f**slope, y], "-", color=INK, lw=1.0, zorder=6)
    tag(ax, f * x * dx, y * f ** (slope / 2), "%d" % -slope, size=8.4)


PANELS = (
    (box(fig, 0.56, 0.46, 1.90, 2.24), ("1/1", "3/1", "2/1", "5/3", "3/2", "4/3"), (1.2e-3, 1.3), "$q\\geq1$", "a"),
    (box(fig, 3.06, 0.46, 1.86, 2.24), ("1/3", "1/2", "3/5", "2/3"), (8e-11, 8e-2), "$q<1$, fast crossings", "b"),
)
for ax, keys, yl, ttl, l in PANELS:
    ax.set_xscale("log")
    ax.set_yscale("log")
    grid(ax)
    for k in keys:
        M = np.array(Q[k]["rows"])
        c, nm = STY[k]
        ax.plot(M[:, 0], M[:, 1], color=c, lw=2.0, zorder=4, gid=k)
        ax.plot(M[-1, 0], M[-1, 1], "o", mfc=c, mec=c, mew=0, ms=4.6, zorder=5)
        if k in ORDER:
            x = np.array([12.0 if l == "a" else 3.0, 70.0])
            ax.plot(x, M[0, 1] * (x / M[0, 0]) ** (1 - ORDER[k]), color=c, ls=DOT, lw=1.4, zorder=3)
        tag(
            ax,
            90 if l == "b" else 84,
            M[0, 1] * (1.0 if k in ("1/1", "3/1") else (82 / M[0, 0]) ** (-1.0)),
            nm,
            size=10.5 if "frac" in nm else 9.4,
        )
        print(
            "q = %-4s: smallest gap for the motion with the largest friction %.3f, for some friction %s; beta at kappa = 60: %.4g, local exponent there %.3f"
            % (
                k,
                Q[k]["kappa_1"],
                "%.3f" % Q[k]["kappa_0"] if Q[k]["kappa_0"] else "below 0.3",
                M[0, 1],
                np.log(M[0, 1] / M[4, 1]) / np.log(M[0, 0] / M[4, 0]),
            )
        )
    ax.set_xlim(5 if l == "a" else 0.42, 110 if l == "a" else 125)
    ax.set_ylim(*yl)
    ax.set_xticks([5, 10, 20, 50, 100] if l == "a" else [0.5, 1, 3, 10, 30, 100])
    ax.set_xticklabels(["5", "10", "20", "50", "100"] if l == "a" else ["0.5", "1", "3", "10", "30", "100"])
    ax.minorticks_off()
    ax.set_xlabel(r"gap $\kappa=R\omega^2/F$", labelpad=1)
    letter(ax, l, ttl)
    if l == "a":
        ax.set_ylabel(r"largest friction $\beta_q(\kappa)$", labelpad=1)
        ax.set_yticks([1e-2, 1e-1, 1])
        triangle(ax, 27, 0.135, -1, 1.6)
    else:
        ax.set_yticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2])
        triangle(ax, 9, 2.0e-3, -2, 2.2, 1.3)
print(save(fig, "qtypes"))
