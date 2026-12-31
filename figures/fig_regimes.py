"""The four regimes of Theorem 4.5 at the reference point (0.4, 2): one motion each, and a square of side 0.02 with its image."""

from common import *

b, k = 0.4, 2.0
Z = [(0.3675, 0.1059), (-0.1559, 1.6164), (0.7421, 0.8611), (0.2502, -1.7308)]


def boundary(z, n=120):
    s = np.linspace(-0.01, 0.01, n)
    o = np.full(n, 0.01)
    return np.vstack(
        [np.column_stack([s, -o]), np.column_stack([o, s]), np.column_stack([-s, o]), np.column_stack([-o, -s])]
    ) + np.array(z)


LEGEND = [
    ("left", [line(BLUE, "motion"), IMPACTS, REVERSALS, RESTS, wall_line()]),
    (
        "right",
        [
            line(GRAY, "starting states, a square of side 0.02", ls=DASHED, lw=1.2),
            several(
                "their images one period later",
                tile(PALE_BLUE, "", edge=BLUE, lw=1.0),
                tile(PALE_ORANGE, "", edge=ORANGE, lw=1.0),
                line(RED, "", lw=2.6),
                mark("o", "", TEXT, TEXT, ms=5.4, mew=0),
            ),
        ],
    ),
]
TITLE = [
    "the velocity never vanishes: the area is kept",
    "one reversal: the area shrinks to 43%",
    "a rest in the gap: the square becomes a curve",
    "a chatter: the square becomes a point",
]
fig = figure(5.24, LEGEND)
for j, (z, l) in enumerate(zip(Z, "abcd")):
    ts, xs, vs, ev = motion(b, k, 1.0, z, T)
    zf, e2, J = vio.flow(b, k, z, jac=True)
    print(
        l,
        "events",
        [(vio.EV[int(e[0])], round(float(e[1] / T), 4)) for e in ev if e[1] < 0.37 * T or e[0] > 3 or l != "d"],
        " det %.6f" % np.linalg.det(J),
        " rank",
        np.linalg.matrix_rank(J, tol=1e-9),
    )
    y0 = 5.24 - 1.20 * (j + 1)
    ax = box(fig, 0.42, y0, 3.02, 0.96)
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.42, 1.42)
    walls(ax, -1, 1)
    ax.plot(ts / T, xs, color=BLUE, gid="motion")
    draw_rests(ax, ev, T, unit=T)
    marks(ax, ev if l != "d" else ev[:1], unit=T)
    ax.set_yticks([-1, 0, 1])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_ylabel(PX, labelpad=1)
    letter(ax, l, TITLE[j])
    if j == 3:
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlabel(TIME, labelpad=1)
    else:
        ax.set_xticklabels([])
    if l == "a":
        e = ev[ev[:, 0] == 2][0]
        label(ax, "impact", "impacts", (e[1] / T, e[2]), (0.42, -0.62), gap=2.2)
    if l == "b":
        e = ev[ev[:, 0] == 3][0]
        label(ax, "reversal", "reversals", (e[1] / T, e[2]), (0.60, 0.42), gap=2.6)
    if l in "cd":
        r = rests(ev, T)[0]
        label(
            ax,
            "rest in the gap" if l == "c" else "rest on the wall",
            "rests",
            (0.5 * (r[0] + r[1]) / T, r[2]),
            (0.30, -0.35) if l == "c" else (0.60, -0.10),
            gap=2.0,
        )
    ax = box(fig, 3.97, y0, 0.96, 0.96)
    B0 = boundary(z)
    B1 = np.array([vio.flow(b, k, q)[0] for q in B0])
    d0, d1 = (B0 - z) * 100, (B1 - zf) * 100
    ax.plot(*np.vstack([d0, d0[:1]]).T, color=GRAY, ls=DASHED, lw=1.2, gid="square")
    if j < 2:
        ax.fill(
            d1[:, 0], d1[:, 1], fc=[PALE_BLUE, PALE_ORANGE][j], ec=[BLUE, ORANGE][j], lw=1.4, zorder=3, gid="image"
        )
    elif j == 2:
        ax.plot(d1[:, 0], d1[:, 1], color=RED, lw=2.8, zorder=3, gid="image")
    else:
        ax.plot(0, 0, "o", color=TEXT, ms=6.0, mew=0, zorder=3, gid="image")
        print("   largest distance between the images:", np.abs(d1).max() / 100)
    s = lambda P: 0.5 * abs(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1)))
    print("   area ratio %.4f" % (s(d1) / s(d0)))
    ax.set_xlim(-3.3, 3.3)
    ax.set_ylim(-3.3, 3.3)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-2, 0, 2])
    ax.set_ylabel(r"$100\,\Delta\dot{x}$  [$F/\omega$]", labelpad=-1, fontsize=9.2)
    if j == 0:
        label(ax, "square", "square", (-0.55, 1.0), (-1.55, 2.55), size=8.4)
        label(ax, "image", "image", near(ax, d1[:, 0], d1[:, 1], (0.75, -1.1)), (1.75, -2.6), size=8.4)
    if j == 3:
        ax.set_xlabel(r"$100\,\Delta x$  [$F/\omega^2$]", labelpad=1, fontsize=9.2)
    else:
        ax.set_xticklabels([])
# shares of the four regimes in the first period, box |x| <= 1, |v| <= 2.2
nx, nv = 1400, 1540
X = -1 + 2 * (np.arange(nx) + 0.5) / nx
V = -2.2 + 4.4 * (np.arange(nv) + 0.5) / nv
XX, VV = np.meshgrid(X, V)
tz, f1, d1, fin, fe = vio.many(b, k, np.column_stack([XX.ravel(), VV.ravel()]), 1)
wall = (f1 & 4) > 0
rest = ((f1 & 2) > 0) & ~wall
rev = ((f1 & 1) > 0) & ~wall & ~rest
free = (f1 & 7) == 0
print(
    "shares: free %.4f  reversal %.4f  rest in the gap %.4f  chatter %.4f"
    % (free.mean(), rev.mean(), rest.mean(), wall.mean())
)
np.savez_compressed(DATA + "/first_period_flags.npz", f1=f1.reshape(nv, nx).astype(np.uint8))
print(save(fig, "regimes"))
