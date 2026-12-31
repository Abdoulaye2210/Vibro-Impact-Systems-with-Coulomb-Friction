"""The stable and unstable manifolds of the saddles at the reference point, in the plane of the states at the times kT."""

from common import *
import theory as th, manifolds as mf

b, k = 0.4, 2.0
q = np.load(DATA + "/homoclinic.npz")
p, A1, A2 = q["p"], q["A1"], q["A2"]
lu, eu, ls, es = float(q["lu"]), q["eu"], float(q["ls"]), q["es"]
f = CACHE + "/manifolds.npz"  # 118 MB: not kept with the programs
if not os.path.exists(f):
    D_ = {}
    for sg, nm in ((1, "p"), (-1, "m")):
        for j, P in enumerate(mf.branch(p, eu, lu, sg * 1e-7, 60000, 24, mf.fwd)):
            D_["u%s%d" % (nm, j)] = P
        for j, P in enumerate(mf.branch(p, es, 1 / ls, sg * 1e-7, 60000, 24, mf.bwd)):
            D_["s%s%d" % (nm, j)] = P
    p2 = th.zS2(b, k)
    l2, e2, m2, f2 = mf.saddle(p2)
    for sg, nm in ((1, "p"), (-1, "m")):
        for j, P in enumerate(mf.branch(p2, e2, l2, sg * 1e-9, 200000, 3, mf.fwd)):
            D_["U%s%d" % (nm, j)] = P
        for j, P in enumerate(mf.branch(p2, f2, 1 / m2, sg * 1e-9, 200000, 3, mf.bwd)):
            D_["V%s%d" % (nm, j)] = P
    np.savez(f, **D_)
M = np.load(f)
get = lambda pre, lo=0, hi=99: np.vstack(
    [M[n] for n in M.files if n.startswith(pre) and n[len(pre) :].isdigit() and lo <= int(n[len(pre) :]) <= hi]
)
Wu, Ws = np.vstack([get("up"), get("um")]), np.vstack([get("sp"), get("sm")])
W2u, W2s = np.vstack([get("Up"), get("Um")]), np.vstack([get("Vp"), get("Vm")])
print("points: W^u(S1) %d, W^s(S1) %d, W^u(S2) %d, W^s(S2) %d" % (len(Wu), len(Ws), len(W2u), len(W2s)))
LEGEND = [
    (
        "",
        [line(RED, "unstable manifolds"), line(BLUE, "stable manifolds"), line(INK, "edges of the islands", lw=1.2)],
    ),
    (
        "",
        [
            locked("S1"),
            locked("S2"),
            locked("A"),
            locked("A'"),
            mark("o", r"homoclinic orbit $(\zeta_k)$, in (b)", TEXT, TEXT, ms=4.2, mew=0),
        ],
    ),
    (
        "",
        [
            several(
                "two orbits close to $S_1$, in (a)",
                mark("o", "", SKY, TEXT, ms=5.2, mew=0.6),
                mark("o", "", YELLOW, TEXT, ms=5.2, mew=0.6),
            ),
            line(AREA_BLUE, "stable manifold of $S_1$, in (d)", lw=2.0),
        ],
    ),
]
isl_A, isl_B = np.load(DATA + "/island_A.npz"), np.load(DATA + "/island_Ap.npz")
fig = figure(5.14, LEGEND)
zA, zB, z2 = th.zA(b, k), th.zAp(b, k), th.zS2(b, k)


def isl(ax):
    for I_ in (isl_A, isl_B):
        ax.contour(I_["X"], I_["V"], I_["M"].astype(float), levels=[0.5], colors=INK, linewidths=1.1, zorder=6)


def ends(ax, *P):
    for g, p in P:
        ax.plot(*p, ".", ms=0.1, mew=0, alpha=0, gid=g)  # where the arrows end


ax = box(fig, 0.52, 2.94, 1.94, 1.98)
[dots(ax, get(q_, 0, 17), BLUE, ms=1.7) for q_ in ("sp", "sm")]
[dots(ax, get(q_, 0, 17), RED, ms=1.7) for q_ in ("up", "um")]
isl(ax)
for q_, sg, c in (
    ("sp", 1, SKY),
    ("sm", -1, YELLOW),
):  # start next to W^s(S1), at the distance 0.085, one orbit on each side of S1; drawn until it leaves the frame
    P = get(q_, 10, 13)
    y = P[np.argmin(np.abs(np.hypot(*(P - p).T) - 0.085))]
    O = [y + sg * 1e-4 * eu]
    while np.abs(O[-1] - p).max() < 0.11:
        O.append(mf.fwd(O[-1])[0][0])
    O = np.array(O[:-1])
    ax.plot(O[:, 0], O[:, 1], "o", mfc=c, mec=TEXT, mew=0.6, ms=5.4, zorder=7, gid="orbit")
    print(
        "orbit near S1:",
        np.round(O, 4).tolist(),
        " components along e_u:",
        np.round(np.linalg.solve(np.column_stack([eu, es]), (O - p).T)[0], 4),
    )
fixed(ax, "S1", p, halo=1.0)
ax.set_xlim(p[0] - 0.11, p[0] + 0.11)
ax.set_ylim(p[1] - 0.11, p[1] + 0.11)
ax.set_xticks([0.25, 0.30, 0.35, 0.40, 0.45])
ax.set_yticks([0.70, 0.75, 0.80, 0.85])
ax.set_ylabel(VEL, labelpad=1)
letter(ax, "a", "close to $S_1$")
tag(ax, p[0] + 0.034, p[1] - 0.021, "$S_1$", plate=True)
ax = box(fig, 3.00, 2.94, 1.94, 1.98)
isl(ax)
U1, S1_ = get("um", 0, 15), get("sm", 0, 15)
dots(ax, U1, RED, ms=2.1, gid="unstable")
dots(ax, S1_, BLUE, ms=2.1, gid="stable")
O = np.vstack([A1[8:], A2[1:12]])
ax.plot(O[:, 0], O[:, 1], "o", mfc=TEXT, mec=WHITE, mew=0.6, ms=4.8, zorder=7, gid="homoclinic")
fixed(ax, "S1", p, halo=1.0)
fixed(ax, "A", zA, ms=4)
fixed(ax, "A'", zB, ms=4)
ax.set_xlim(-0.22, 0.72)
ax.set_ylim(0.44, 1.20)
ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
ax.set_yticks([0.5, 0.7, 0.9, 1.1])
letter(ax, "b", "one branch of each")
label(ax, "homoclinic orbit", "homoclinic", [near(ax, O[:, 0], O[:, 1], (0.195, 0.665))], (0.02, 0.93), gap=2.6)
label(ax, r"island of $A^{\prime}$", "island", (zB[0] - 0.045, zB[1] - 0.03), (0.235, 1.135))
ends(ax, ("island", (zB[0] - 0.045, zB[1] - 0.03)), ("island", (0.158, 0.535)))
label(ax, "island of $A$", "island", (0.158, 0.535), (0.55, 0.480))
tag(ax, p[0] - 0.055, p[1] + 0.045, "$S_1$")
for x0, U_, V_, l, tt in ((0.52, Wu, Ws, "c", "the tangle of $S_1$"), (3.00, W2u, W2s, "d", "manifolds of $S_2$")):
    ax = box(fig, x0, 0.46, 1.94, 1.98)
    isl(ax)
    if l == "d":
        dots(ax, Ws, AREA_BLUE, ms=0.9)
        ax.plot(-0.6312, 0.6809, "*", mfc=YELLOW, mec=TEXT, mew=0.8, ms=11, zorder=10, gid="crossing")
    dots(ax, V_, BLUE, ms=1.2, gid="stable")
    dots(ax, U_, RED, ms=1.2, gid="unstable")
    fixed(ax, "S1", p, halo=1.0)
    fixed(ax, "S2", z2, halo=1.0 if l == "d" else 0)
    ax.set_xlim(-0.95, 0.95)
    ax.set_ylim(0.25, 1.40)
    ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
    ax.set_yticks([0.4, 0.8, 1.2])
    ax.set_xlabel(POS, labelpad=1)
    letter(ax, l, tt)
    if l == "c":
        ax.set_ylabel(VEL, labelpad=6)
    else:
        label(ax, "one of the\ncrossings", "crossing", (-0.6312, 0.6809), (-0.615, 1.05), gap=4.0)
        tag(ax, z2[0] + 0.17, z2[1] + 0.045, "$S_2$")
print(save(fig, "manifolds"))
