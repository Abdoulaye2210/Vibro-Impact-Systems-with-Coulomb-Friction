"""Smaller alignment index after 1000 periods around the island of A at the reference point."""

from common import *
import theory as th

b, k = 0.4, 2.0
z = th.zA(b, k)
nx, nv = 640, 420
X = np.linspace(0.01, 0.20, nx)
V = np.linspace(0.500, 0.612, nv)
XX, VV = np.meshgrid(X, V)
f = DATA + "/sali.npz"
if not os.path.exists(f):
    s = vio.sali(b, k, np.column_stack([XX.ravel(), VV.ravel()]), 1000).reshape(nv, nx)
    np.savez_compressed(f, s=s.astype(np.float32))
s = np.load(f)["s"].astype(float)
print(
    "share of the window with a zero of the velocity within 1000 periods: %.4f" % (s < 0).mean(),
    " smallest index %.2e" % s[s >= 0].min(),
)
L = np.full(s.shape, np.nan)
m = s >= 0
L[m] = np.log10(np.maximum(s[m], 1e-12))
for a, c in ((-1, 1), (-2, -1), (-3, -2), (-4, -3), (-8, -4), (-13, -8)):
    print("   log10 SALI in (%d,%d]: %.4f of the zero-free states" % (a, c, ((L > a) & (L <= c)).sum() / m.sum()))
LEGEND = [("", [tile(WHITE, "white: the velocity vanishes within 1,000 periods"), locked("A", "motion $A$")])]
fig = figure(2.98, LEGEND)
ax = box(fig, 0.56, 0.46, 3.74, 2.44)
im = ax.imshow(
    L,
    extent=(X[0], X[-1], V[0], V[-1]),
    origin="lower",
    aspect="auto",
    cmap=TWOWAY,
    vmin=-8,
    vmax=0,
    interpolation="nearest",
    rasterized=True,
)
ax.plot(*z, "o", mfc=WHITE, mec=TEXT, mew=1.2, ms=5.4, gid="A")
ax.set_xticks(np.arange(0.02, 0.21, 0.04))
ax.set_yticks(np.arange(0.50, 0.62, 0.02))
ax.set_xlabel(POS, labelpad=1)
ax.set_ylabel(VEL, labelpad=2)
for g, p in (("chain", (0.1335, 0.5665)), ("edge", (0.1535, 0.5555))):
    ax.plot(*p, ".", ms=0.1, mew=0, color=WHITE, alpha=0, gid=g)  # where the arrows end
label(ax, "$A$", "A", z, (0.118, 0.5215))
label(ax, "island chain of\nrotation number 2/7", "chain", (0.1335, 0.5665), (0.0985, 0.594))
label(ax, "layer at the edge,\nwhere neighboring\nmotions separate", "edge", (0.1535, 0.5555), (0.1715, 0.526))
tag(ax, 0.0525, 0.560, "the velocity vanishes\nwithin 1,000 periods", color=INK)
ca = box(fig, 4.36, 0.46, 0.14, 2.44)
cb = fig.colorbar(im, cax=ca, ticks=[-8, -6, -4, -2, 0])
cb.ax.tick_params(direction="in", length=3)
cb.outline.set_linewidth(0.7)
cb.outline.set_edgecolor(EDGE)
cb.set_label(r"$\log_{10}$ of the index", fontsize=9.4, labelpad=4)
print(save(fig, "sali"))
