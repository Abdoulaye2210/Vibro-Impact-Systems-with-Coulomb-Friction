"""The three kinds of long-run motion at the reference point (0.4, 2), in the state space observed once per period and against time."""

from common import *
import theory as th, fast

b, k = 0.4, 2.0
att, _ = vio.strobe(b, k, (1.0, 0.0), 31000, stop=False)
att = att[1000:]  # released from rest on the right wall
vs_ = th.vslide(b)
sh = th.slide_shift(b)
lo, hi = -(1 - th.C(b)) + sh, (1 - th.C(b)) + sh  # the segment of the sliding family
print("sliding family: v =", vs_, " x from", lo, "to", hi)
zz, ev = vio.flow(b, k, (0.5 * (lo + hi), vs_))
print(
    "   closes to",
    np.abs(zz - [0.5 * (lo + hi), vs_]).max(),
    [(vio.EV[int(e[0])], round(float(e[1]), 4)) for e in ev],
)
zA, zB = th.zA(b, k), th.zAp(b, k)
nx = 700


def island(c, dx, dv, name):
    f = DATA + "/island_%s.npz" % name
    if not os.path.exists(f):
        X = np.linspace(c[0] - dx[0], c[0] + dx[1], nx)
        V = np.linspace(c[1] - dv[0], c[1] + dv[1], nx)
        XX, VV = np.meshgrid(X, V)
        M = fast.zero_free(b, k, np.column_stack([XX.ravel(), VV.ravel()]), 4000).reshape(nx, nx)
        np.savez_compressed(f, X=X, V=V, M=M)
    q = np.load(f)
    return q["X"], q["V"], q["M"]


isl_A = island(zA, (0.085, 0.10), (0.045, 0.075), "A")
isl_B = island(zB, (0.085, 0.06), (0.095, 0.085), "Ap")
for q, nm in ((isl_A, "A"), (isl_B, "A'")):
    print("island of", nm, " area (2000 periods) %.6f" % (q[2].mean() * (q[0][-1] - q[0][0]) * (q[1][-1] - q[1][0])))
LEGEND = [
    (
        "(a)",
        [
            tile(BLUE, "island of $A$", edge=BLUE),
            tile(SKY, r"island of $A^{\prime}$", edge=SKY),
            points("stick attractor", RED, RED, RED),
            line(ORANGE, "sliding family", lw=3.4),
            locked("S1"),
            locked("S2"),
        ],
    ),
    (
        "(b) to (d)",
        [
            twin("the three motions", (BLUE, "-", 1.5), (RED, "-", 1.5), (ORANGE, "-", 1.5)),
            RESTS,
            line(FAINT, "times $kT$", lw=0.9),
            wall_line(),
        ],
    ),
]
fig = figure(5.66, LEGEND)
ax = box(fig, 0.52, 3.30, 4.42, 2.14)
ax.set_xlim(-1.08, 1.08)
ax.set_ylim(-1.22, 1.52)
walls(ax, -1, 1, vertical=True)
ax.axhline(0, color=LIGHT, lw=0.6)
dots(ax, att, RED, ms=3.2, gid="attractor")
ax.plot([lo, hi], [vs_, vs_], color=ORANGE, lw=3.6, solid_capstyle="butt", gid="sliding")
for (X, V, M), c, g in ((isl_A, BLUE, "island A"), (isl_B, SKY, "island A'")):
    ax.contourf(X, V, M.astype(float), levels=[0.5, 1.5], colors=[c]).set_gid(g)
z1, z2 = th.zS1(b, k), th.zS2(b, k)
fixed(ax, "S1", z1)
fixed(ax, "S2", z2)
ax.set_xticks(np.arange(-1, 1.01, 0.5))
ax.set_xticklabels(["$-1$", "$-0.5$", "0", "0.5", "1"])
ax.set_yticks([-1, -0.5, 0, 0.5, 1])
ax.set_yticklabels(["$-1$", "$-0.5$", "0", "0.5", "1"])
ax.set_xlabel(POS, labelpad=1)
ax.set_ylabel(VEL, labelpad=1)
letter(ax, "a", "states observed once per period, at the times $kT$")
q = att[(att[:, 1] > 0.6) & (att[:, 0] < 0.5)]
r = att[att[:, 1] < 0]
m = att[(att[:, 1] > 0) & (att[:, 1] < 0.6)]
label(
    ax,
    "stick attractor",
    "attractor",
    [near(ax, q[:, 0], q[:, 1], (-0.12, 1.08)), near(ax, m[:, 0], m[:, 1], (-0.47, 0.46))],
    (-0.62, 1.12),
)
label(ax, "stick attractor", "attractor", near(ax, r[:, 0], r[:, 1], (0.79, -0.75)), (0.42, -0.86))
label(ax, "sliding family", "sliding", (-0.70, vs_), (-0.70, -0.33), gap=2.0)
label(ax, "island of $A$", "island A", (0.10, 0.525), (0.20, 0.17))
label(ax, r"island of $A^{\prime}$", "island A'", (0.565, 1.085), (0.64, 1.36))
tag(ax, z1[0] + 0.065, z1[1], "$S_1$", halo=0)
tag(ax, z2[0] + 0.065, z2[1] + 0.05, "$S_2$", halo=0)
Z = [(zA + np.array([0.03, 0.012]), BLUE), (att[-1], RED), (np.array([-0.62, vs_]), ORANGE)]
TITLE = [
    "in the island of $A$: the particle never stops",
    "on the stick attractor: a rest after every three half periods",
    "in the sliding family: no impacts at all",
]
for j, ((z, c), l) in enumerate(zip(Z, "bcd")):
    ts, xs, vs, ev = motion(b, k, 1.0, z, 6 * T, n=6000)
    ax = box(fig, 0.52, 2.10 - 0.86 * j, 4.42, 0.64)
    ax.set_xlim(0, 6)
    ax.set_ylim(-1.40, 1.40)
    walls(ax, -1, 1)
    for q in range(1, 6):
        ax.axvline(q, color=FAINT, lw=0.8, zorder=0.6)
    ax.plot(ts / T, xs, color=c, gid="motion")
    draw_rests(ax, ev, 6 * T, unit=T)
    print(
        l,
        "start",
        z,
        " impacts %d, reversals %d, rests %d in six periods"
        % ((ev[:, 0] <= 2).sum(), (ev[:, 0] == 3).sum(), (ev[:, 0] == 4).sum()),
        " rest intervals",
        [(round(r[0] / T, 3), round(r[1] / T, 3)) for r in rests(ev, 6 * T)],
    )
    ax.set_yticks([-1, 0, 1])
    ax.set_xticks(range(7))
    ax.set_ylabel(PX, labelpad=4, fontsize=9.2)
    letter(ax, l, TITLE[j], dy=0.03)
    if j == 2:
        ax.set_xlabel(TIME, labelpad=0)
    else:
        ax.set_xticklabels([])
    if l == "c":
        r = rests(ev, 6 * T)[1]
        label(ax, "rest", "rests", (0.5 * (r[0] + r[1]) / T, r[2]), (2.17, -0.52), gap=2.0)
print(save(fig, "overview"))
