"""Where the motion ends, for every starting state of the box |x| <= 1, |v| <= 2.2 at the reference point."""

from common import *
import theory as th

b, k = 0.4, 2.0
nx, nv = 1000, 1100
X = -1 + 2 * (np.arange(nx) + 0.5) / nx
V = -2.2 + 4.4 * (np.arange(nv) + 0.5) / nv
f = DATA + "/fate_reference.npz"
if not os.path.exists(f):
    XX, VV = np.meshgrid(X, V)
    tz, f1, d1, fin, fe = vio.many(b, k, np.column_stack([XX.ravel(), VV.ravel()]), 400, Nfate=150)
    np.savez_compressed(
        f,
        tz=tz.reshape(nv, nx).astype(np.float32),
        fe=fe.reshape(nv, nx).astype(np.uint8),
        fin=fin.reshape(nv, nx, 2).astype(np.float32),
    )
q = np.load(f)
tz, fe, fin = q["tz"], q["fe"], q["fin"]
lock = tz < 0
slide = ~lock & ((fe & (2 | 4 | 8)) == 0)
stick = ~lock & ((fe & 2) > 0)
other = ~(lock | slide | stick)
print(
    "stick attractor %.4f, sliding family %.4f, no velocity zero in 400 periods %.5f, none of these %d states"
    % (stick.mean(), slide.mean(), lock.mean(), other.sum())
)
vs_ = th.vslide(b)
print("   sliding states: |v - v_s| at most %.2e" % np.abs(fin[slide][:, 1] - vs_).max())
LEGEND = [
    (
        "(a)",
        [
            tile(PALE_RED, "stick attractor"),
            tile(ORANGE, "sliding family", edge=ORANGE),
            several("no velocity zero", tile(BLUE, "", edge=BLUE), tile(SKY, "", edge=SKY)),
        ],
    ),
    (
        "(a) to (c)",
        [
            locked("S1"),
            locked("S2"),
            points("orbits in the islands", *shades(4)),
            points("orbits that leave", GRAY, GRAY, GRAY),
            locked("A"),
            locked("A'"),
        ],
    ),
    (
        "(d) to (f)",
        [
            several("starts, also in (a)", *[mark("D", fc=c, ec=WHITE, ms=5, mew=0.5) for c in (RED, ORANGE, BLUE)]),
            RESTS,
            wall_line(),
        ],
    ),
]
fig = figure(5.72, LEGEND)
ax = box(fig, 0.46, 3.20, 2.56, 2.30)
C_ = np.zeros((nv, nx), int)
C_[slide] = 1
C_[lock] = 2
C_[lock & (X[None, :] > 0.4)] = 3
ax.imshow(
    C_,
    extent=(-1, 1, -2.2, 2.2),
    origin="lower",
    aspect="auto",
    cmap=ListedColormap([PALE_RED, ORANGE, BLUE, SKY]),
    vmin=0,
    vmax=3,
    interpolation="nearest",
    rasterized=True,
    zorder=0.5,
)
ax.set_xlim(-1.08, 1.08)
ax.set_ylim(-2.2, 2.2)
walls(ax, -1, 1, vertical=True)
ax.axhline(0, color=LIGHT, lw=0.6)
fixed(ax, "S1", th.zS1(b, k))
fixed(ax, "S2", th.zS2(b, k), halo=1.0)
Z = [((0.50, 1.50), RED), ((-0.22, 1.86), ORANGE), ((0.06, 0.53), BLUE)]
for (z, c), l in zip(Z, "def"):
    ax.plot(*z, "D", mfc=c, mec=WHITE, mew=0.7, ms=6.4, zorder=10, gid="start " + l)
fr = [(0.015, 0.195, 0.503, 0.615), (0.49, 0.61, 0.985, 1.135)]
for a, b2, c, d in fr:
    ax.plot([a, b2, b2, a, a], [c, c, d, d, c], color=INK, lw=1.0, zorder=11, gid="frame")
for g, p in (("sliding", (-0.60, 0.345)), ("sliding", (-0.35, -1.56))):
    ax.plot(*p, ".", ms=0.1, mew=0, alpha=0, gid=g)  # where the arrows end
ax.set_xticks([-1, -0.5, 0, 0.5, 1])
ax.set_xticklabels(["$-1$", "$-0.5$", "0", "0.5", "1"])
ax.set_yticks([-2, -1, 0, 1, 2])
ax.set_xlabel(POS, labelpad=1)
ax.set_ylabel(VEL, labelpad=0)
letter(ax, "a", "end of the motion from every state")
label(ax, "to the sliding family", "sliding", [(-0.60, 0.345), (-0.35, -1.56)], (-0.33, -0.55), back=PALE_RED)
tag(ax, 0.42, -1.05, "to the stick\nattractor", halo=0)
tag(ax, 0.60, 1.62, "(d)", size=8.4, halo=0)
tag(ax, -0.36, 1.98, "(e)", size=8.4, halo=0)
tag(ax, -0.06, 0.62, "(f)", size=8.4, halo=0)
tag(ax, 0.285, 0.52, "(b)", size=8.4, halo=0)
tag(ax, 0.72, 1.06, "(c)", size=8.4, halo=0)
z1, z2 = th.zS1(b, k), th.zS2(b, k)
tag(ax, z1[0] + 0.115, z1[1], "$S_1$", halo=0)
tag(ax, z2[0] + 0.03, z2[1] + 0.33, "$S_2$", halo=0)
e = np.load(DATA + "/edge.npz")
edge, u = float(e["edge"]), e["u"]


def sigma(z):
    w, _ = vio.flow(b, k, z, t0=0.0, t1=np.pi)
    return -w  # half a period, reflected


for (a, b2, c, d), nm, y, l, map_ in ((fr[0], "A", 4.58, "b", lambda z: z), (fr[1], "A'", 3.20, "c", sigma)):
    ax = box(fig, 3.66, y, 1.27, 0.92)
    for i, r in enumerate((0.08, 0.2, 0.32, 0.44, 0.55, 0.61, 0.70, 0.80, 0.89, 0.96, 1.012, 1.04)):
        o, _ = vio.strobe(b, k, map_(th.zA(b, k) + r * edge * u), 1500)
        dots(ax, o, shades(10)[i] if r < 1 else GRAY, ms=1.7)
    fixed(ax, nm, th.zA(b, k) if nm == "A" else th.zAp(b, k), ms=4.2)
    ax.set_xlim(a, b2)
    ax.set_ylim(c, d)
    letter(ax, l, "island of " + NAME[nm])
    if nm == "A":
        ax.set_xticks([0.05, 0.10, 0.15])
        ax.set_yticks([0.52, 0.56, 0.60])
    else:
        ax.set_xticks([0.50, 0.55, 0.60])
        ax.set_yticks([1.00, 1.05, 1.10])
        ax.set_xlabel(POS, labelpad=1)
    ax.set_ylabel(PV, labelpad=3)
TITLE = ["to the stick attractor", "to the sliding family", "in the island of $A$: no end"]
for j, ((z, c), l) in enumerate(zip(Z, "def")):
    ts, xs, vs, ev = motion(b, k, 1.0, z, 8 * T, n=8000)
    ax = box(fig, 0.46, 2.04 - 0.80 * j, 4.47, 0.58)
    ax.set_xlim(0, 8)
    ax.set_ylim(-1.40, 1.40)
    walls(ax, -1, 1)
    ax.plot(ts / T, xs, color=c, lw=1.5, gid="motion")
    draw_rests(ax, ev, 8 * T, unit=T)
    ax.plot(0, z[0], "D", mfc=c, mec=WHITE, mew=0.6, ms=6, zorder=10, clip_on=False)
    ax.set_yticks([-1, 0, 1])
    ax.set_xticks(range(9))
    ax.set_ylabel(PX, labelpad=2, fontsize=8.8)
    letter(ax, l, TITLE[j], dy=0.03)
    print(
        l,
        z,
        "impacts %d, rests %d in eight periods, rests" % ((ev[:, 0] <= 2).sum(), (ev[:, 0] == 4).sum()),
        [round(r[0] / T, 3) for r in rests(ev, 8 * T)],
    )
    if j == 2:
        ax.set_xlabel(TIME, labelpad=0)
    else:
        ax.set_xticklabels([])
print(save(fig, "fate"))
