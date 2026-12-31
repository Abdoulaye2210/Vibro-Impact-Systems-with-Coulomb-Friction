"""The window of the island of A when the walls lose the fraction 1 - e of the speed: where the motions end."""

from weak import *

w = (0.005, 0.205, 0.497, 0.607)
CASES = [("a", 1e-3, 330, 330, 9000), ("b", 2e-4, 240, 240, 30000)]
for l, q, nx, nv, N in CASES:
    f = DATA + "/weak_%s.npz" % l
    if os.path.exists(f):
        continue
    t = time.time() if "time" in globals() else 0
    X = w[0] + (w[1] - w[0]) * (np.arange(nx) + 0.5) / nx
    V = w[2] + (w[3] - w[2]) * (np.arange(nv) + 0.5) / nv
    XX, VV = np.meshgrid(X, V)
    print("loss %g, grid %d x %d" % (q, nx, nv))
    res, sinks = settle(1 - q, np.column_stack([XX.ravel(), VV.ravel()]), N, 2e-5)
    per = np.array([s[0] for s in sinks])
    np.savez_compressed(f, res=res.reshape(nv, nx).astype(np.int8), per=per)
LEGEND = [
    (
        "",
        [
            tile(WHITE, "velocity zero"),
            tile(AREA_BLUE, "focus next to $A$", edge=AREA_BLUE),
            tile(SKY, r"focus next to $A^{\prime}$", edge=SKY),
            line(INK, "edge of the island without loss", lw=1.2),
            tile(RED, "period 7", edge=RED),
            tile(ORANGE, "period 11", edge=ORANGE),
            tile(YELLOW, "period 44", edge=YELLOW),
            tile(TEXT, "period 55", edge=TEXT),
        ],
    )
]
fig = figure(5.36, LEGEND)
e_ = np.load(DATA + "/edge.npz")
o, _ = vio.strobe(b, k, th.zA(b, k) + float(e_["edge"]) * e_["u"], 20000)
zA = th.zA(b, k)
COLOR = {7: RED, 11: ORANGE, 44: YELLOW, 55: TEXT, 18: INK}
TITLE = [
    "every impact loses the fraction $10^{-3}$ of the speed",
    r"every impact loses the fraction $2\times10^{-4}$",
]
for j, (l, q, nx, nv, N) in enumerate(CASES):
    D = np.load(DATA + "/weak_%s.npz" % l)
    res, per = D["res"], D["per"]
    print(
        "loss %g: states %d; velocity zero %d; not settled %d; " % (q, res.size, (res == -1).sum(), (res == -2).sum())
        + "; ".join("sink %d of period %d: %d" % (i, p, (res == i).sum()) for i, p in enumerate(per))
    )
    cols = [WHITE] + [AREA_BLUE if i == 0 else SKY if i == 1 else COLOR.get(int(p), INK) for i, p in enumerate(per)]
    ax = box(fig, 0.58, 2.92 - 2.46 * j, 4.35, 2.20)
    ax.imshow(
        res + 1,
        extent=w,
        origin="lower",
        aspect="auto",
        cmap=ListedColormap(cols),
        vmin=-0.5,
        vmax=len(cols) - 0.5,
        interpolation="nearest",
        rasterized=True,
    )
    ax.plot(o[:, 0], o[:, 1], ".", color=INK, ms=1.4, mew=0, rasterized=True, zorder=5, gid="edge")
    fixed(ax, "A", zA)
    ax.set_xlim(w[0], w[1])
    ax.set_ylim(w[2], w[3])
    ax.set_xticks(np.arange(0.02, 0.21, 0.02))
    ax.set_yticks(np.arange(0.50, 0.61, 0.02))
    ax.set_ylabel(VEL, labelpad=2)
    letter(ax, l, TITLE[j])
    if j == 0:
        tag(ax, 0.0775, 0.5310, "attracted to the\nfocus next to $A$", back=AREA_BLUE)
        label(ax, "edge of the island\nwithout loss", "edge", near(ax, *o.T, (0.10, 0.5615)), (0.060, 0.584))
        label(ax, "$A$", "A", zA, (0.115, 0.549), back=AREA_BLUE)
    else:
        iy, ix = np.where(res == [i for i, p in enumerate(per) if p == 7][0])
        X7 = np.column_stack([w[0] + (w[1] - w[0]) * (ix + 0.5) / nx, w[2] + (w[3] - w[2]) * (iy + 0.5) / nv])
        ax.plot(*X7.T, ".", ms=0.1, mew=0, alpha=0, gid="seven", rasterized=True)
        label(
            ax,
            "attracted to a motion\nof period 7",
            "seven",
            [near(ax, *X7.T, (0.137, 0.5555)), near(ax, *X7.T, (0.133, 0.5660))],
            (0.085, 0.586),
        )
    if j:
        ax.set_xlabel(POS, labelpad=1)
    else:
        ax.set_xticklabels([])
print(save(fig, "weak"))
