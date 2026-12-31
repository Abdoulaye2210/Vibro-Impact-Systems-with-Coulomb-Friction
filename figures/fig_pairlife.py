"""Time until a pair of particles with slightly different masses unlocks, friction proportional to the masses, against the relative mass difference."""

import json
from common import *

q = json.load(open(os.path.join(HERE, "..", "global", "pair_scaling.json")))
rate = q["rate"]
LEGEND = [
    (
        "",
        [
            mark("o", "single pairs", LIGHT, LIGHT, ms=3.2, mew=0),
            line(RED, "median, equal rotation numbers", lw=1.8, m="o", ms=5),
            line(BLUE, "median, different rotation numbers", lw=1.8, m="s", ms=5),
            line(INK, r"$1/(0.42\,\epsilon)$", ls=DASHED, lw=1.3),
            line(INK, r"$1.40\times10^{-3}\,\epsilon^{-2}$", ls=DOT, lw=1.5),
        ],
    )
]
fig = figure(3.30, LEGEND)
rng = np.random.default_rng(1)
for x0, st, c, m_, l, ttl in (
    (0.56, "equal", RED, "o", "a", "equal rotation numbers"),
    (3.02, "different", BLUE, "s", "b", "different rotation numbers"),
):
    ax = box(fig, x0, 0.46, 1.90, 2.62)
    grid(ax)
    R = sorted([r for r in q["rows"] if r["set"] == st and r["law"] == 0], key=lambda r: r["mu"])
    x = np.array([r["mu"] for r in R])
    med = np.array([np.median(r["life"]) for r in R])
    for r in R:
        ax.loglog(
            r["mu"] * np.exp(rng.uniform(-0.05, 0.05, len(r["life"]))),
            r["life"],
            ls="none",
            marker="o",
            ms=3.0,
            color=LIGHT,
            mew=0,
            zorder=2,
            gid="single",
        )
    e = np.array([2.5e-5, 1.5e-2])
    ax.loglog(e, 1 / (rate * e), color=INK, ls=DASHED, lw=1.3, zorder=3, gid="one")
    ax.loglog(e, 1.40e-3 / e**2, color=INK, ls=DOT, lw=1.5, zorder=3, gid="two")
    ax.loglog(x, med, color=c, lw=1.8, marker=m_, ms=5, zorder=5, gid="median")
    print(st, "medians:", dict(zip(x.tolist(), med.tolist())))
    ax.set_xlim(2.5e-5, 1.5e-2)
    ax.set_ylim(8, 6e6)
    ax.set_xticks([1e-4, 1e-3, 1e-2])
    ax.set_yticks([1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
    ax.set_xlabel(r"relative mass difference $\epsilon$", labelpad=1)
    letter(ax, l, ttl)
    if l == "a":
        ax.set_ylabel("time until a velocity vanishes  [periods]", labelpad=1)
    f = 3.0
    X, Y = 7e-5, 1.7e3
    ax.plot([X, X * f, X, X], [Y, Y / f, Y / f, Y], "-", color=INK, lw=1.0, zorder=6)
    tag(ax, X * 0.72, Y / f**0.5, "1", size=8.4)
    X, Y = 1.1e-3, 1.4e5
    ax.plot([X, X * f, X * f, X], [Y, Y / f**2, Y, Y], "-", color=INK, lw=1.0, zorder=6)
    tag(ax, X * f * 1.4, Y / f, "2", size=8.4)
print(save(fig, "pairlife"))
