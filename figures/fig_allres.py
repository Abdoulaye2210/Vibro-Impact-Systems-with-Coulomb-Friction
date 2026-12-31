"""The whole conservative set at beta = 0.1, and the error of the area law with and without its first correction."""

import sys, os
from style import *

sys.path.insert(0, os.path.join(HERE, "..", "global"))
import gtools as gt

b, k = 0.1, 200.0
fn = DATA + "/allres.npz"
if not os.path.exists(fn):
    lw = np.linspace(np.log(9.0), np.log(100.0), 1201)
    lw = 0.5 * (lw[1:] + lw[:-1])
    ph = -np.pi + 2 * np.pi * (np.arange(700) + 0.5) / 700
    M = np.array([[gt.life(p, np.exp(w), b, k, 3000) for p in ph] for w in lw], dtype=np.int32)
    out = {"lw": lw, "ph": ph, "M": M}
    for bb, K in (
        (0.3, [130, 200, 320, 500, 800, 1300, 2000, 3200]),
        (0.5, [50, 80, 130, 200, 320, 500, 800, 1300, 2000, 3200]),
    ):
        q = np.array([(kk, *gt.loop_area(bb, float(kk))) for kk in K])
        A = 4 / np.pi**2 * q[:, 0] ** 1.5 * gt.I(np.pi * bb / 2)
        out["e%d" % round(10 * bb)] = np.column_stack([q[:, 0], q[:, 1] / A, q[:, 2], 1 + gt.c(1, bb) / q[:, 0]])
        print("beta %.1f: c = %.6f" % (bb, gt.c(1, bb)))
        for r in out["e%d" % round(10 * bb)]:
            print(
                "   kappa %5d  ratio - 1 = %.4e, with the correction %.3e, loop closes within %.1e"
                % (r[0], r[1] - 1, r[1] / r[3] - 1, r[2])
            )
    np.savez_compressed(fn, **out)
D_ = np.load(fn)
lw, ph, M = D_["lw"], D_["ph"], D_["M"]
TAB = np.array(
    [[20, 0.4130, 0.4263], [50, 0.7859, 0.7958], [100, 0.9045, 0.9101], [200, 0.9762, 0.9792], [500, 0.9987, 0.9999]]
)
LEVELS, SHADES = [10, 30, 100, 3000], ["#FBFDFF", "#EAF5FD", "#D3EAFA", "#A9D5F5", BLUE]
LEGEND = [
    (
        "(a)",
        [
            tile(c, n_, edge=GRAY)
            for c, n_ in zip(SHADES, ("0 to 9 flights", "10 to 29", "30 to 99", "100 to 2,999", "3,000"))
        ],
    ),
    (
        "(a)",
        [
            line(RED, "separatrices of the pendulums", lw=1.6),
            tile(BLUE, "white points: orbits in the islands", edge=BLUE),
        ],
    ),
    (
        "(b)",
        [
            mark("o", "leading term", WHITE, BLUE, ms=5, mew=1.3),
            mark("s", "with the correction", WHITE, RED, ms=4.8, mew=1.3),
        ],
    ),
    (
        "(c)",
        [
            several(
                "leading term, $\\beta=0.3$, $0.5$",
                mark("o", "", WHITE, BLUE, ms=5, mew=1.3),
                mark("^", "", WHITE, BLUE, ms=5, mew=1.3),
            ),
            several(
                "with the correction", mark("o", "", RED, RED, ms=5, mew=0), mark("^", "", RED, RED, ms=5, mew=0)
            ),
        ],
    ),
]
fig = figure(4.20, LEGEND)
ax = box(fig, 0.50, 0.46, 2.12, 3.52)
C = np.digitize(M, LEVELS)
ax.pcolormesh(
    ph,
    np.exp(lw),
    C,
    cmap=ListedColormap(SHADES),
    vmin=-0.5,
    vmax=len(SHADES) - 0.5,
    shading="nearest",
    rasterized=True,
)
ax.set_yscale("log")
print("shares of the classes of life times:", np.round(np.bincount(C.ravel(), minlength=len(SHADES)) / C.size, 4))
for m, n_ in ((1, 11), (3, 8), (5, 4)):  # orbits of the map in the islands, started above the center
    L = m * np.pi
    f1 = np.arcsin(L * b / 2)
    i = int(np.argmin(np.abs(ph - f1)))
    w0 = (k + 2 * np.cos(f1)) / L
    j = int(np.argmin(np.abs(lw - np.log(w0))))
    e = j
    while e + 1 < len(lw) and M[e + 1, i] >= 3000:
        e += 1
    for q in (np.arange(1, n_ + 1) - 0.35) / n_:
        o = gt.orbit(f1, w0 + q * (np.exp(lw[e]) - w0), b, k, 2600)
        ax.plot(
            (o[:, 0] + np.pi) % (2 * np.pi) - np.pi,
            o[:, 1],
            ".",
            ms=0.9,
            mew=0,
            color=WHITE,
            rasterized=True,
            zorder=4,
        )
for m in (1, 3, 5):
    L = m * np.pi
    bb = L * b / 2
    h = k**-0.5
    V = lambda f: -2 * np.cos(f) - L * b * f
    f2 = np.pi - np.arcsin(bb)
    from scipy.optimize import brentq

    f1 = np.arcsin(bb)
    ft = brentq(lambda f: V(f) - V(f2), f2 - 2 * np.pi, f1)
    f = f1 + (f2 - f1) * np.sin(np.linspace(0, np.pi / 2, 1500))
    f = np.r_[f1 - (f1 - ft) * np.sin(np.linspace(np.pi / 2, 0, 1500)), f]
    P = np.sqrt(np.maximum(0, 2 * (V(f2) - V(f)))) / L
    for s in (1, -1):
        ax.plot(f, k / L * np.sqrt(1 - 2 * L * h * s * P), color=RED, lw=1.6, zorder=5, gid="separatrix")
    tag(ax, {1: -2.45, 3: -1.40, 5: -0.45}[m], k / L, "$k=%d$" % m, size=9.2)
ax.set_xlim(-np.pi, np.pi)
ax.set_ylim(9, 100)
ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "$0$", r"$\pi/2$", r"$\pi$"])
ax.set_yticks([10, 20, 50, 100])
ax.set_yticklabels(["10", "20", "50", "100"])
ax.minorticks_off()
ax.set_xlabel(r"phase $\varphi$ of the departure  [radians]", labelpad=1)
ax.set_ylabel(r"speed $W$  [$F/\omega$]", labelpad=1)
letter(ax, "a", r"$\beta=0.1$, $\kappa=200$")
ax = box(fig, 3.18, 2.62, 1.75, 1.36)
grid(ax)
ax.axhline(1, color=REF, ls=DASH, lw=1.2)
ax.semilogx(TAB[:, 0], TAB[:, 1], "-", color=BLUE, lw=1.6, marker="o", ms=5, mfc=WHITE, mec=BLUE, mew=1.3, gid="lead")
ax.semilogx(TAB[:, 0], TAB[:, 2], ls="none", marker="s", ms=4.4, mfc=WHITE, mec=RED, mew=1.2, gid="corr")
ax.set_xlim(14, 720)
ax.set_ylim(0.3, 1.08)
ax.set_xticks([20, 50, 100, 200, 500])
ax.set_xticklabels(["20", "50", "100", "200", "500"])
ax.minorticks_off()
ax.set_yticks([0.4, 0.6, 0.8, 1.0])
ax.set_xlabel(r"gap $\kappa=R\omega^2/F$", labelpad=1)
ax.set_ylabel("measure / formula", labelpad=1)
letter(ax, "b", r"whole set, $\beta=0.1$")
ax = box(fig, 3.18, 0.46, 1.75, 1.52)
grid(ax)
for bb, mk in ((3, "o"), (5, "^")):
    e = D_["e%d" % bb]
    x = np.array([e[0, 0] * 0.8, 4200.0])
    c1, c2 = np.abs(e[-1, 1] - 1) * e[-1, 0], None
    j = -3
    c2 = abs(e[j, 1] / e[j, 3] - 1) * e[j, 0] ** 2
    if bb == 3:
        ax.loglog(x, c1 / x, "-", color=BLUE, lw=1.2, zorder=2, gid="one")
        ax.loglog(x, c2 / x**2, "-", color=RED, lw=1.2, zorder=2, gid="two")
    ax.loglog(e[:, 0], np.abs(e[:, 1] - 1), ls="none", marker=mk, ms=4.8, mfc=WHITE, mec=BLUE, mew=1.2, zorder=4)
    ax.loglog(e[:, 0], np.abs(e[:, 1] / e[:, 3] - 1), ls="none", marker=mk, ms=4.6, mfc=RED, mec=RED, mew=0, zorder=4)
ax.set_xlim(40, 5000)
ax.set_ylim(1e-9, 2e-2)
ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2])
ax.minorticks_off()
ax.set_xlabel(r"gap $\kappa=R\omega^2/F$", labelpad=1)
ax.set_ylabel("relative error", labelpad=1)
letter(ax, "c", "error of the area law")


def triangle(x, y, slope, f=3.0):
    """slope triangle with the corner (x, y) and the horizontal side from x to f x"""
    ax.plot([x, f * x, f * x, x], [y, y, y * f**slope, y], "-", color=INK, lw=1.0, zorder=5)
    tag(ax, x * f**0.5, y * 2.6, "1", size=8.4)
    tag(ax, f * x * 1.25, y * f ** (slope / 2), "%d" % -slope, size=8.4)


triangle(700, 2.2e-3 * 0.6, -1)
triangle(700, 1.5e-5 * 0.35, -2)
print(save(fig, "allres"))
