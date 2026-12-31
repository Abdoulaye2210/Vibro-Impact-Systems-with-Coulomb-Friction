"""What the solution of every state of the box |x| <= 1, |v| <= 2.2 does during the first period at the reference
point, and the factor by which the stroboscopic map contracts area where the velocity only changes its sign."""

from common import *

b, k = 0.4, 2.0
nx, nv = 1000, 1100
fn = DATA + "/regimemap.npz"
if not os.path.exists(fn):
    X = -1 + 2 * (np.arange(nx) + 0.5) / nx
    V = -2.2 + 4.4 * (np.arange(nv) + 0.5) / nv
    XX, VV = np.meshgrid(X, V)
    tz, f1, d1, fin, fe = vio.many(b, k, np.column_stack([XX.ravel(), VV.ravel()]), 1)
    np.savez_compressed(fn, f1=f1.reshape(nv, nx).astype(np.uint8), d1=d1.reshape(nv, nx).astype(np.float32))
q = np.load(fn)
f1, d1 = q["f1"], q["d1"].astype(float)
wall = (f1 & 4) > 0
rest = ((f1 & 2) > 0) & ~wall
rev = ((f1 & 1) > 0) & ~wall & ~rest
free = ~(wall | rest | rev)
print(
    "shares: zero-free %.4f, reversals only %.4f, rest in the gap %.4f, chatter %.4f"
    % (free.mean(), rev.mean(), rest.mean(), wall.mean())
)
print(
    "det D Phi: zero-free from %.9f to %.9f; reversals from %.3e to %.6f (largest possible 3/7 = %.6f)"
    % (d1[free].min(), d1[free].max(), d1[rev].min(), d1[rev].max(), 3 / 7)
)
LEGEND = [
    (
        "(a)",
        [
            tile(AREA_BLUE, "no velocity zero, area kept", edge=AREA_BLUE),
            tile(AREA_ORANGE, "reversals only, area contracted", edge=AREA_ORANGE),
            tile(PALE_GRAY, "rest in the gap, rank at most one", edge=GRAY),
            tile(RED, "chatter, rank zero", edge=RED),
        ],
    )
]
C = np.where(rest, 0, np.where(free, 1, np.where(rev, 2, 3)))
fig = figure(3.62, LEGEND)
ax = box(fig, 0.46, 0.46, 1.96, 2.94)
ax.imshow(
    C,
    extent=(-1, 1, -2.2, 2.2),
    origin="lower",
    aspect="auto",
    cmap=ListedColormap([PALE_GRAY, AREA_BLUE, AREA_ORANGE, RED]),
    vmin=-0.5,
    vmax=3.5,
    interpolation="nearest",
    rasterized=True,
)
for g, p in (("free", (0.42, 0.62)), ("rev", (-0.40, -0.14)), ("chatter", (0.05, -1.565))):
    ax.plot(*p, ".", ms=0.1, mew=0, alpha=0, gid=g)  # where the arrows end
ax.set_xlim(-1, 1)
ax.set_ylim(-2.2, 2.2)
ax.set_xticks([-1, -0.5, 0, 0.5, 1])
ax.set_xticklabels(["$-1$", "$-0.5$", "0", "0.5", "1"])
ax.set_yticks([-2, -1, 0, 1, 2])
ax.set_xlabel(POS, labelpad=1)
ax.set_ylabel(VEL, labelpad=1)
letter(ax, "a", "the first period")
tag(ax, -0.42, 1.05, "rest in the gap", halo=0)
tag(ax, -0.33, -0.08, "reversals", back=AREA_ORANGE)
tag(ax, -0.26, 1.85, "reversals", back=AREA_ORANGE)
label(ax, "chatter", "chatter", (0.05, -1.565), (0.50, -0.88), back=PALE_GRAY)
tag(ax, 0.315, 0.40, "no zero", back=AREA_BLUE)
D = np.where(rev, np.log10(np.maximum(d1, 1e-12)), np.nan)
ax = box(fig, 2.68, 0.46, 1.64, 2.94)
im = ax.imshow(
    D,
    extent=(-1, 1, -2.2, 2.2),
    origin="lower",
    aspect="auto",
    cmap=TWOWAY,
    vmin=-4,
    vmax=0,
    interpolation="nearest",
    rasterized=True,
)
ax.set_xlim(-1, 1)
ax.set_ylim(-2.2, 2.2)
ax.set_xticks([-1, 0, 1])
ax.set_xticklabels(["$-1$", "0", "1"])
ax.set_yticks([-2, -1, 0, 1, 2])
ax.set_yticklabels([])
ax.set_xlabel(POS, labelpad=1)
letter(ax, "b", "contraction of area")
ca = box(fig, 4.38, 0.46, 0.13, 2.94)
cb = fig.colorbar(im, cax=ca, ticks=[-4, -3, -2, -1, 0])
cb.ax.tick_params(direction="in", length=3)
cb.outline.set_linewidth(0.7)
cb.outline.set_edgecolor(EDGE)
cb.set_label(r"$\log_{10}\det D\Phi$", fontsize=9.4, labelpad=3)
print(save(fig, "regimemap"))
