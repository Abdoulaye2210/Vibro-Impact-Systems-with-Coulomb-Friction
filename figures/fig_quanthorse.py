"""The horseshoe around S1 at the reference point: nodes and strips, images of the strips, number of closed orbits, exponents of the periodic orbits."""

import sys
from common import *

sys.path.insert(0, os.path.join(HERE, "..", "global"))
import gtools as gt

fn, fo = DATA + "/horse_polygons.txt", os.path.join(HERE, "..", "global", "horse_orbits.txt")
if not os.path.exists(fn):
    open(fn, "w").write(gt.program("horse", 0.4, 2, 0, 0, "polygons"))
if not os.path.exists(fo):
    open(fo, "w").write(gt.program("horse", 0.4, 2, 0, 0, "orbits", 7))
NODE, STRIP, cur = {}, [], None
for l in open(fn):
    w = l.split()
    if w[0] == "node":
        cur = NODE.setdefault(w[1], {})
    elif w[0] == "strip":
        cur = {"from": w[1], "n": int(w[2]), "to": w[3]}
        STRIP.append(cur)
    elif w[0] != "S1":
        cur[w[0]] = np.array(w[1:], float)
C_ = {1: AREA_GRAY, 7: BLUE, 9: RED}
poly = lambda s, a, b: (np.r_[a, b[::-1]], np.r_[s, s[::-1]])
P = np.array([l.split()[:3] for l in open(fo) if not l.startswith("#")], float)
loops, nf, L = P.T
chi = L / nf
print("closed orbits: %d, exponents per flight from %.4f to %.4f" % (len(P), chi.min(), chi.max()))
# number of the points x of the horseshoe with g^n(x) = x: coefficients of -n log det(1 - B(x)), det(1 - B(x)) = x^15 - x^10 - x^9 - x^8 - x^7 - x^2 + 1
a = np.zeros(200)
a[[2, 7, 8, 9, 10, 15]] = [-1, -1, -1, -1, -1, 1]
Nn = np.zeros(200)
for n in range(1, 200):
    Nn[n] = -n * a[n] - sum(a[j] * Nn[n - j] for j in range(1, n))
q = np.arange(1, 61)
print(
    "numbers of closed paths with n flights:",
    Nn[1:22].astype(int).tolist(),
    " growth %.6f per flight" % np.log(Nn[199] / Nn[198]),
)
h = 0.2670302
LEGEND = [
    (
        "(a), (b)",
        [
            tile(C_[1], "strips with 1 flight", edge=GRAY),
            tile(BLUE, "7 flights", edge=BLUE),
            tile(RED, "9 flights", edge=RED),
            line(INK, "nodes $Q_1$ to $Q_6$", lw=1.3),
            locked("S1"),
        ],
    ),
    (
        "(c)",
        [
            mark("o", "closed paths with $n$ flights", WHITE, BLUE, ms=4.4, mew=1.2),
            line(RED, r"growth $\mathrm{e}^{0.2670\,n}$", lw=1.7),
        ],
    ),
    (
        "(d)",
        [
            mark("o", "2,702 periodic orbits", GRAY, GRAY, ms=2.6, mew=0),
            line(RED, "exponent of the measure of maximal entropy", lw=1.7),
        ],
    ),
]
fig = figure(5.10, LEGEND)


def nodes(ax, names=True):
    for nm, v in NODE.items():
        x, y = poly(v["s"], v["L"], v["R"])
        ax.plot(np.r_[x, x[0]], np.r_[y, y[0]], color=INK, lw=1.1, zorder=6, gid=nm)
    ax.plot(0, 0, "x", color=TEXT, ms=7, mew=1.5, zorder=9, gid="S1")
    ax.set_xlim(-0.158, 0.122)
    ax.set_ylim(-0.115, 0.112)
    ax.set_xticks([-0.1, 0, 0.1])
    ax.set_yticks([-0.1, -0.05, 0, 0.05, 0.1])
    ax.set_xlabel("coordinate $u$", labelpad=1)


ax = box(fig, 0.56, 2.72, 1.92, 2.18)
for S in sorted(STRIP, key=lambda S: S["n"]):
    x, y = poly(S["s"], S["l"], S["r"])
    ax.fill(
        x,
        y,
        fc=C_[S["n"]],
        ec=GRAY if S["n"] == 1 else C_[S["n"]],
        lw=0.4,
        zorder=2 + (S["n"] > 1) * (1 + (S["from"] in ("Q4", "Q5", "Q6"))),
        gid="strip%d" % S["n"],
    )
nodes(ax)
ax.set_ylabel("coordinate $s$", labelpad=1)
letter(ax, "a", "nodes and strips")
for nm, x, y in (
    ("Q1", -0.086, -0.085),
    ("Q2", 0.054, -0.066),
    ("Q3", -0.090, 0.0),
    ("Q4", -0.139, 0.1025),
    ("Q5", -0.139, 0.0775),
    ("Q6", -0.112, 0.0585),
):
    tag(ax, x, y, "$Q_%s$" % nm[1], size=8.4, halo=1.6)
ax = box(fig, 3.04, 2.72, 1.88, 2.18)
for S in STRIP:
    if S["from"] == "Q3":
        ax.fill(
            S["u'"],
            S["s'"],
            fc=C_[S["n"]],
            ec=GRAY if S["n"] == 1 else C_[S["n"]],
            lw=0.5 if S["n"] == 1 else 1.2,
            zorder=2 + (S["n"] > 1),
            gid="image%d" % S["n"],
        )
nodes(ax)
letter(ax, "b", "images of the strips of $Q_3$")
ax = box(fig, 0.56, 0.46, 1.92, 1.72)
grid(ax)
ok = Nn[q] > 0
ax.semilogy(q, np.exp(h * q), color=RED, lw=1.4, zorder=5, gid="growth")
ax.semilogy(q[ok], Nn[q][ok], "o", mfc=WHITE, mec=BLUE, ms=3.8, mew=1.1, zorder=4, gid="paths")
ax.set_xlim(0, 61)
ax.set_ylim(0.6, 3e7)
ax.set_yticks([1, 1e2, 1e4, 1e6])
ax.set_xticks([0, 20, 40, 60])
ax.set_xlabel("number $n$ of flights", labelpad=1)
ax.set_ylabel("closed paths", labelpad=3)
letter(ax, "c", "growth of the periodic orbits")
x0, y0 = 32, 12.0
ax.plot([x0, x0 + 14, x0 + 14, x0], [y0, y0, y0 * np.exp(14 * h), y0], "-", color=INK, lw=1.0)
tag(ax, x0 + 7, y0 / 3.2, "14 flights", size=8.0)
tag(ax, x0 + 15, y0 * np.exp(7 * h) / 1.6, r"$\times %.0f$" % np.exp(14 * h), size=8.4, ha="left")
ax = box(fig, 3.13, 0.46, 1.79, 1.72)
grid(ax)
ax.plot(nf, chi, "o", ms=2.0, color=GRAY, mew=0, rasterized=True, gid="orbits")
ax.axhline(0.474, color=RED, lw=1.7, zorder=4, gid="mean")
ax.set_xlim(0, 66)
ax.set_ylim(0.30, 0.58)
ax.set_xticks([0, 20, 40, 60])
ax.set_yticks([0.3, 0.4, 0.5])
ax.set_xlabel("number $n$ of flights", labelpad=1)
ax.set_ylabel("exponent per flight", labelpad=5)
letter(ax, "d", "Lyapunov exponents")
print(save(fig, "quanthorse"))
