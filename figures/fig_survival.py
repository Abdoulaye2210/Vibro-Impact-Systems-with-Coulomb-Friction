"""How long the velocity stays away from zero at the reference point."""

from common import *
import theory as th

b, k = 0.4, 2.0
f = DATA + "/survival.npz"
w = (-0.95, 0.95, 0.25, 1.40)
nx, nv = 1120, 840
if not os.path.exists(f):
    X = w[0] + (w[1] - w[0]) * (np.arange(nx) + 0.5) / nx
    V = w[2] + (w[3] - w[2]) * (np.arange(nv) + 0.5) / nv
    XX, VV = np.meshgrid(X, V)
    tz, *_ = vio.many(b, k, np.column_stack([XX.ravel(), VV.ravel()]), 1200)
    np.savez_compressed(f, tz=tz.reshape(nv, nx).astype(np.float32))
tw = np.load(f)["tz"]
tb = np.load(DATA + "/fate_reference.npz")["tz"]


def curve(t, tt):
    t = np.sort(np.where(t < 0, np.inf, t).ravel())
    return 1 - np.searchsorted(t, tt, side="right") / t.size


g = np.geomspace(0.01, 1200, 700)
gb = g[g <= 400]
print(
    "box: zero within one period %.4f, median time %.4f T, share after 400 periods %.5f; window after 1, 10, 100, 1000 periods:"
    % (1 - curve(tb, np.array([1.0]))[0], np.median(np.where(tb < 0, 1e9, tb)), curve(tb, np.array([399.9]))[0]),
    np.round(curve(tw, np.array([1.0, 10.0, 100.0, 1000.0])), 5),
)
FOUR = ["#CDE7FA", "#9BD0F5", "#6BB8EE", "#3D9AE4"]  # the later the time, the stronger the color
LEGEND = [
    (
        "(a)",
        [
            line(GRAY, "whole box", lw=2.0),
            line(RED, "window of (b) to (e)", lw=2.2),
            several("times of (b) to (e)", *[mark("o", "", c, TEXT, ms=5.4, mew=0.6) for c in FOUR]),
        ],
    ),
    (
        "(b) to (e)",
        [several("no velocity zero so far", *[tile(c, "", edge=c) for c in FOUR]), locked("S1"), locked("S2")],
    ),
]
fig = figure(5.86, LEGEND)
ax = box(fig, 0.52, 4.10, 4.41, 1.52)
grid(ax)
ax.set_xlim(0.01, 1900)
ax.set_ylim(5e-4, 2.2)
for n, c, q in zip((1, 10, 100, 1000), "bcde", FOUR):
    ax.axvline(n, color=LIGHT, ls=DASHED, lw=1.1, gid="times")
    ax.plot(n, curve(tw, np.array([float(n)]))[0], "o", mfc=q, mec=TEXT, mew=0.7, ms=6.4, zorder=8)
    tag(ax, n, 9e-1 if n > 1 else 1.3e-3, "(" + c + ")", size=8.6)
pw, pb = curve(tw, g), curve(tb, gb)
ax.loglog(gb, pb, color=GRAY, lw=2.0, gid="box")
ax.loglog(g, pw, color=RED, lw=2.2, gid="window")
ax.set_xticks([0.01, 0.1, 1, 10, 100, 1000])
ax.set_xlabel(TIME, labelpad=0)
ax.set_ylabel("share $p(t)$", labelpad=1)
letter(ax, "a", "share of the states without velocity zero until the time $t$")
label(ax, "window of (b) to (e)", "window", near(ax, g, pw, (3.4, 0.12)), (28, 0.17))
label(ax, "whole box", "box", near(ax, gb, pb, (2.2, 0.03)), (0.33, 0.012))
label(ax, "only the islands are left", "window", near(ax, g, pw, (300, 0.0042)), (150, 0.026))
z1, z2, zA, zB = th.zS1(b, k), th.zS2(b, k), th.zA(b, k), th.zAp(b, k)
TITLE = ["after one period", "after 10 periods", "after 100 periods", "after 1,000 periods"]
for j, (n, l) in enumerate(zip((1, 10, 100, 1000), "bcde")):
    ax = box(fig, 0.52 + 2.29 * (j % 2), 2.13 - 1.67 * (j // 2), 2.12, 1.40)
    M = (tw < 0) | (tw >= n)
    ax.imshow(
        M,
        extent=w,
        origin="lower",
        aspect="auto",
        cmap=ListedColormap([WHITE, FOUR[j]]),
        vmin=0,
        vmax=1,
        interpolation="nearest",
        rasterized=True,
    )
    fixed(ax, "S1", z1, ms=5.5)
    fixed(ax, "S2", z2, ms=6, halo=0.8 if n == 1 else 0)
    ax.set_xlim(-0.95, 0.95)
    ax.set_ylim(0.25, 1.40)
    ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
    ax.set_yticks([0.4, 0.8, 1.2])
    letter(ax, l, TITLE[j])
    if n >= 100:
        for z, g_, at in ((zA, "A", (-0.20, 0.79)), (zB, "A'", (0.20, 1.24))):
            p_ = (z[0] - (0.0 if g_ == "A" else 0.05), z[1] + (0.035 if g_ == "A" else 0.03))
            ax.plot(*p_, ".", ms=0.1, mew=0, alpha=0, gid=g_)
            label(ax, "island of " + NAME[g_], g_, p_, at)
    if n == 100:
        tag(ax, z1[0] + 0.11, z1[1], "$S_1$")
        tag(ax, z2[0] + 0.12, z2[1], "$S_2$")
    if j % 2 == 0:
        ax.set_ylabel(VEL, labelpad=2)
    else:
        ax.set_yticklabels([])
    if j > 1:
        ax.set_xlabel(POS, labelpad=1)
    else:
        ax.set_xticklabels([])
print(save(fig, "survival"))
