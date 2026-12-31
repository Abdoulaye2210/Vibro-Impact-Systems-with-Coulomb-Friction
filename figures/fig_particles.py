"""Four particles between the walls: positions against time for different masses, and for equal masses, where the motion is that of four independent particles."""

from common import *
import particles as pa

b, k, NT = 0.4, 2.0, 1.5
M1 = np.array([1.0, 1.6, 0.7, 1.3])
x, v = np.array([-0.77, -0.08, 0.22, 0.70]), np.array([-1.0, 0.69, -1.02, -1.26])
C4 = [BLUE, RED, GREEN, ORANGE]
LEGEND = [
    (
        "(a)",
        [
            several(
                "particles, thicker lines for larger masses", *[line(c, "", lw=0.9 + 1.0 * m) for c, m in zip(C4, M1)]
            )
        ],
    ),
    ("(b)", [several("four single particles with the same start", *[line(c, "", lw=1.8) for c in C4])]),
    (
        "(a), (b)",
        [
            mark("o", "collision, friction force on the pair unchanged", TEXT, TEXT, ms=4.8, mew=0),
            mark("o", "changed", WHITE, TEXT, ms=4.8, mew=1.2),
            wall_line(),
        ],
    ),
]
fig = figure(4.10, LEGEND)
for j, (m, l) in enumerate(((M1, "a"), (np.ones(4), "b"))):
    seg, ev, xe, ve = pa.simulate(x, v, m, b, k, NT * T, dt=0.003)
    t, X, V = pa.lines(seg, b, 160)
    col = [e for e in ev if e[1] == 6]
    ax = box(fig, 0.52, 2.28 - 1.82 * j, 4.40, 1.52)
    ax.set_xlim(0, NT)
    ax.set_ylim(-1.17, 1.17)
    walls(ax, -1, 1)
    if j == 0:
        for i in range(4):
            ax.plot(t / T, X[i], color=C4[i], lw=0.9 + 1.0 * m[i], zorder=3 + 0.1 * i, gid="particle")
    else:
        S = []
        for i in range(4):
            ts, xs, vs, ev1 = motion(b, k, 1.0, (x[i], v[i]), NT * T, n=6000)
            ax.plot(ts / T, xs, color=C4[i], lw=1.8, zorder=3 + 0.1 * i, gid="particle")
            S.append(np.interp(t, ts, xs))
        print(
            "   largest distance between the ordered positions of the four colliding particles and those of four single particles: %.1e"
            % np.abs(np.sort(np.array(S), 0) - np.sort(X, 0)).max()
        )
    n1 = 0
    for e in col:
        i = e[2]
        same = abs(m[i] * (np.sign(e[6]) - np.sign(e[4])) + m[i + 1] * (np.sign(e[7]) - np.sign(e[5]))) < 1e-9
        n1 += same
        ax.plot(
            e[0] / T,
            e[3],
            "o",
            mfc=TEXT if same else WHITE,
            mec=TEXT,
            mew=0 if same else 1.2,
            ms=5.0,
            zorder=8,
            gid="collision",
        )
    print(
        l,
        "masses",
        m,
        " collisions %d, impacts on walls %d, rests %d; friction force on the pair unchanged in %d collisions, %d collisions head-on"
        % (len(col), sum(e[1] <= 2 for e in ev), sum(e[1] == 4 for e in ev), n1, sum(e[4] > 0 > e[5] for e in col)),
    )
    ax.set_yticks([-1, 0, 1])
    ax.set_xticks([0, 0.5, 1, 1.5])
    ax.set_ylabel(r"positions $x_k$  [$F/\omega^2$]", labelpad=1)
    letter(ax, l, "masses 1, 1.6, 0.7 and 1.3" if j == 0 else "equal masses")
    if j:
        ax.set_xticklabels(["0", "0.5", "1", "1.5"])
        ax.set_xlabel(TIME, labelpad=1)
    else:
        ax.set_xticklabels([])
print(save(fig, "particles"))
