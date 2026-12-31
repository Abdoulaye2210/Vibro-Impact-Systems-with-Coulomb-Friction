"""Two results of Gendelman et al. (2019, arXiv:1903.06231v1), recomputed."""

from common import *
import theory as th

k = 20.0
bm = 2 / np.pi
b = bm * (1 - np.linspace(1, 0, 500) ** 2)
b[-1] = bm * (1 - 1e-13)
b[0] = 1e-9


def x0(b, j):
    return (th.zS1(b, k) if j == 1 else th.zS2(b, k))[0]


LEGEND = [
    (
        "(a)",
        [
            line(RED, "$S_1$, closed form", lw=1.9),
            line(ORANGE, "$S_2$, closed form", lw=1.9),
            mark("o", "integrator", WHITE, INK, ms=4.6, mew=1.0),
            wall_line(),
        ],
    ),
    (
        "(b)",
        [
            line(ORANGE, "larger multiplier of $S_2$", lw=1.9),
            mark("D", "printed value 3.1659", WHITE, TEXT, ms=6.4, mew=1.1),
            mark("o", "integrator", BLUE, BLUE, ms=3.6, mew=0),
        ],
    ),
]
fig = figure(2.78, LEGEND)
y0, h = 0.46, 2.10
D_ = dict(ls="none", marker="o", mfc=TEXT, mec=TEXT, mew=0, ms=4.8, zorder=8)
ax = box(fig, 0.52, y0, 1.90, h)
ax.set_xlim(0, 0.68)
ax.set_ylim(-11.6, 11.6)
walls(ax, -10, 10)
Q = np.arange(0.05, 0.63, 0.05)
for j, c, l, g in ((1, RED, RED, "S1"), (2, ORANGE, ORANGE, "S2")):
    ax.plot(b, [x0(q, j) for q in b], color=c, lw=1.9, zorder=6, gid=g)
    I_ = []
    for q in Q:
        z, err, J, ev = newton(q, k, th.zS1(q, k) if j == 1 else th.zS2(q, k))
        I_.append(z[0])
        if err > 1e-9:
            print("   closure", q, j, err)
    ax.plot(Q, I_, "o", mfc=WHITE, mec=INK, ms=4.6, mew=1.0, zorder=5, gid=g + " integrator")
ax.plot(bm, x0(bm * (1 - 1e-13), 1), gid="fold", **D_)
ax.set_xticks([0, 0.2, 0.4, 0.6])
ax.set_yticks([-10, -5, 0, 5, 10])
ax.set_xlabel("friction $f/F$", labelpad=1)
ax.set_ylabel(r"position $x(0)$  [$F/\omega^2$]", labelpad=1)
letter(ax, "a", "position at $t=0$, $R=20$")
tag(ax, 0.38, 7.6, "$S_1$")
tag(ax, 0.38, -7.8, "$S_2$")
label(ax, "fold at\n$f=2/\\pi$", "fold", (bm, x0(bm * (1 - 1e-13), 1)), (0.44, 0.6), gap=2.4)
ax = box(fig, 3.01, y0, 1.92, h)
grid(ax)
tr = np.array([th.trS(q, k, 2) for q in b])
mu = tr / 2 + np.sqrt(np.maximum(0, tr * tr / 4 - 1))
ax.plot(b, mu, color=ORANGE, lw=1.9, gid="S2")
z, err, J, ev = newton(0.6, k, th.zS2(0.6, k))
m = np.sort(np.linalg.eigvals(J).real)
t = th.trS(0.6, k, 2)
print(
    "saddle at f = 0.6: multipliers of the integrator %.6f, %.6f; closed form %.6f, %.6f; printed 0.3159, 3.1659"
    % (m[0], m[1], t / 2 - np.sqrt(t * t / 4 - 1), t / 2 + np.sqrt(t * t / 4 - 1)),
    " largest multiplier %.4f at f -> 0" % mu[0],
)
ax.plot(0.6, 3.1659, "D", mfc=WHITE, mec=TEXT, mew=1.1, ms=7.2, zorder=6, gid="printed")
ax.plot(0.6, m[1], "o", mfc=BLUE, mec=BLUE, mew=0, ms=3.4, zorder=7)
ax.plot(bm, 1, gid="fold", **D_)
ax.set_xlim(0, 0.68)
ax.set_ylim(0, np.ceil(mu[0]) + 0.5)
ax.set_xticks([0, 0.2, 0.4, 0.6])
ax.set_xlabel("friction $f/F$", labelpad=1)
ax.set_ylabel(r"multiplier $\mu(S_2)$", labelpad=1)
letter(ax, "b", "larger multiplier of $S_2$")
label(ax, "value 3.1659\nprinted for $f=0.6$", "printed", (0.6, 3.1659), (0.235, 2.98), gap=4.0)
label(ax, "fold", "fold", (bm, 1), (0.52, 0.45), gap=2.4)
print(save(fig, "gkr"))
