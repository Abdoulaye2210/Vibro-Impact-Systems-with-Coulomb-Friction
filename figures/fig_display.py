"""Where the motion ends, for every starting state of the box |x| <= 5, |v| <= 6.6 at the display point (0.3, 10)."""

from common import *
import theory as th

b, k = 0.3, 10.0
nx, nv = 880, 960
X = -5 + 10 * (np.arange(nx) + 0.5) / nx
V = -6.6 + 13.2 * (np.arange(nv) + 0.5) / nv
f = DATA + "/fate_display.npz"
if not os.path.exists(f):
    XX, VV = np.meshgrid(X, V)
    tz, f1, d1, fin, fe = vio.many(b, k, np.column_stack([XX.ravel(), VV.ravel()]), 600, Nfate=150)
    np.savez_compressed(
        f,
        tz=tz.reshape(nv, nx).astype(np.float32),
        fe=fe.reshape(nv, nx).astype(np.uint8),
        fin=fin.reshape(nv, nx, 2).astype(np.float32),
    )
q = np.load(f)
tz, fe, fin = q["tz"], q["fe"], q["fin"]
lock = tz < 0
slide = ~lock & ((fe & 14) == 0)
print(
    "no velocity zero in 600 periods: %.4f of the box, area %.3f; sliding family %.5f; none of these %d"
    % (lock.mean(), lock.mean() * 132, slide.mean(), (~(lock | slide)).sum())
)
vs_, sh, c = th.vslide(b), th.slide_shift(b), 5 - th.C(b)
print(
    "sliding family: x from %.4f to %.4f at v = %.4f; states end within %.1e of it"
    % (sh - c, sh + c, vs_, np.abs(fin[slide][:, 1] - vs_).max())
)
LEGEND = [
    (
        "(a)",
        [
            tile(AREA_BLUE, "no velocity zero", edge=AREA_BLUE),
            points("orbits around $S_1$", *shades(4)),
            points("in the chain", *shades(3, AMBER)),
            tile(WHITE, "the motion stops"),
            line(ORANGE, "sliding family", lw=3.4),
            locked("S1"),
            locked("S2"),
        ],
    ),
    (
        "(b), (c)",
        [
            line(BLUE, "from $Q_1$"),
            line(ORANGE, "from $Q_2$"),
            line(REF, "first velocity zero", ls=DASH, lw=1.2),
            wall_line(),
        ],
    ),
]
fig = figure(5.86, LEGEND)
ax = box(fig, 0.48, 2.75, 4.41, 2.89)
ax.set_xlim(-5.3, 5.3)
ax.set_ylim(-6.6, 6.6)
walls(ax, -5, 5, vertical=True)
ax.imshow(
    np.where(lock, 1, 0),
    extent=(-5, 5, -6.6, 6.6),
    origin="lower",
    aspect="auto",
    cmap=ListedColormap([WHITE, AREA_BLUE]),
    vmin=0,
    vmax=1,
    interpolation="nearest",
    rasterized=True,
    zorder=0.5,
)
ax.set_xlim(-5.3, 5.3)
ax.axhline(0, color=LIGHT, lw=0.6)
ax.plot([sh - c, sh + c], [vs_] * 2, color=ORANGE, lw=3.8, solid_capstyle="butt", gid="sliding")
z1, z2 = th.zS1(b, k), th.zS2(b, k)
fixed(ax, "S1", z1)
fixed(ax, "S2", z2)


def per(z0, m):
    """periodic orbit of period m of the stroboscopic map by Newton's method"""
    y = np.array(z0, float)
    for _ in range(60):
        w = y.copy()
        J = np.eye(2)
        for _ in range(m):
            w, _, Jk = vio.flow(b, k, w, jac=True)
            J = Jk @ J
        d = np.linalg.solve(J - np.eye(2), w - y)
        y = y - d
        if np.abs(d).max() < 1e-13:
            break
    return y


p5 = per((0.75, 3.1), 5)
starts = [z1 + r * np.array([-1.0, -0.30]) for r in (0.14, 0.36, 0.60, 0.84, 1.08, 1.30)] + [
    p5 + r * np.array([1.0, 0.0]) for r in (0.10, 0.25, 0.42)
]
for z, c_ in zip(starts, shades(6) + shades(3, AMBER)):
    o, tz_ = vio.strobe(b, k, z, 4000)
    dots(ax, o, c_, ms=1.35, gid="orbits")
    print("orbit from", np.round(z, 4), "no velocity zero" if tz_ < 0 else "stops")
Q = [((1.60, 3.40), BLUE), ((0.239, 1.998), ORANGE)]
for (z, c_), g in zip(Q, ("Q1", "Q2")):
    ax.plot(*z, "D", mfc=c_, mec=WHITE, mew=0.7, ms=6.6, zorder=10, gid=g)
for g, p in (("island", (3.6, 4.15)), ("island", (4.45, -3.9))):
    ax.plot(*p, ".", ms=0.1, mew=0, alpha=0, gid=g)  # where the arrows end
ax.set_xticks([-4, -2, 0, 2, 4])
ax.set_yticks([-6, -4, -2, 0, 2, 4, 6])
ax.set_xlabel(POS, labelpad=1)
ax.set_ylabel(VEL, labelpad=1)
letter(ax, "a", "end of the motion from every state, $f/F=0.3$, $R=10$")
label(ax, "island of $S_1$", "island", (3.6, 4.15), (2.5, 5.55))
label(
    ax, "the same island beyond\nthe right wall, with the\nopposite velocity", "island", (4.45, -3.9), (1.75, -4.35)
)
label(ax, "sliding family", "sliding", (-2.6, vs_), (-3.1, -1.35), gap=2.0)
tag(ax, -2.55, -4.0, "white: the motion stops\nand ends on the sliding family")
label(ax, "$S_1$", "S1", z1, (3.95, 1.45))
tag(ax, z2[0] + 0.42, z2[1], "$S_2$")
tag(ax, 1.60, 2.70, "$Q_1$", back=AREA_BLUE)
tag(ax, 0.239 - 0.42, 1.90, "$Q_2$")
for j, ((z, c_), l) in enumerate(zip(Q, "bc")):
    ts, xs, vs, ev = motion(b, k, 1.0, z, 12 * T, n=9000)
    ax = box(fig, 0.48, 1.44 - 0.98 * j, 4.41, 0.76)
    ax.set_xlim(0, 12)
    ax.set_ylim(-6.8, 6.8)
    walls(ax, -5, 5)
    ax.plot(ts / T, xs, color=c_, lw=1.5, gid="motion")
    ax.plot(0, z[0], "D", mfc=c_, mec=WHITE, mew=0.6, ms=6, zorder=10, clip_on=False)
    e = ev[ev[:, 0] >= 3]
    print(
        l,
        z,
        "impacts:",
        (ev[:, 0] <= 2).sum(),
        " first zero of the velocity:",
        e[0, 1] / T if len(e) else None,
        " impacts after it at",
        ev[(ev[:, 0] <= 2) & (ev[:, 1] > (e[0, 1] if len(e) else 1e9))][:, 1] / T,
        " state at 12 T:",
        vio.strobe(b, k, z, 12, stop=False)[0][-1],
    )
    ax.set_yticks([-5, 0, 5])
    ax.set_xticks(range(0, 13, 2))
    ax.set_ylabel(PX, labelpad=1)
    letter(
        ax,
        l,
        (
            "from $Q_1$, in the island: two impacts per period, forever"
            if j == 0
            else "from $Q_2$: the particle stops and then slides without impacts"
        ),
        dy=0.03,
    )
    if len(e):
        ax.axvline(e[0, 1] / T, color=REF, ls=DASH, lw=1.2, gid="zero")
        label(ax, "first velocity zero", "zero", (e[0, 1] / T, 1.2), (6.95, -2.6))
    if j:
        ax.set_xlabel(TIME, labelpad=0)
    else:
        ax.set_xticklabels([])
print(save(fig, "display"))
