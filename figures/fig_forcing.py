"""Larger forcing at f = 0.4, R = 2: the locked motions against F, the basins at F = 3 and the three attracting motions."""

from common import *
import theory as th
from scipy.optimize import brentq

f, R = 0.4, 2.0
b_ = lambda F: f / F
k_ = lambda F: R / F
Ff = np.pi * f / 2
Fp = brentq(lambda F: k_(F) - th.kpf(b_(F)), 0.8, 1.2, xtol=1e-14)
Fe = brentq(lambda F: k_(F) - th.kend(b_(F)), 1.0, 1.2, xtol=1e-13)
F1 = brentq(lambda F: k_(F) - th.k1(b_(F)), 1.2, 3, xtol=1e-13)
F2 = np.sqrt(1 + (np.pi * f / 2) ** 2)
print(
    "fold %.6f, pitchfork %.6f, end of A and A' %.6f (trace %.4f), end of S1 %.6f, end of S2 %.6f (k2 test %.1e)"
    % (Ff, Fp, Fe, th.trA(b_(Fe), th.rend(b_(Fe))), F1, F2, k_(F2) - th.k2(b_(F2)))
)
s1 = lambda F: th.S1(b_(F), k_(F))[0]
s2 = lambda F: th.S2(b_(F), k_(F))[0]
LEGEND = [
    (
        "(a)",
        [
            line(COL["S1"], "$S_1$", lw=1.8),
            line(COL["S2"], "$S_2$", ls=DASHED, lw=1.8),
            line(COL["A"], "$A$", lw=2.2),
            line(COL["A'"], r"$A^{\prime}$", lw=2.2),
            line(REF, "$F=1$", ls=DOT, lw=1.3),
            line(GRAY, "solid: elliptic", lw=1.5),
            line(GRAY, "dashed: hyperbolic", ls=DASHED, lw=1.5),
        ],
    ),
    (
        "(b), (c)",
        [
            several("focus", tile(BASIN, "", edge=BASIN), line(BLUE, "", lw=2.0)),
            several("$P$", tile(AREA_ORANGE, "", edge=AREA_ORANGE), line(ORANGE, "", lw=1.7)),
            several(r"$\sigma(P)$", tile(AREA_GREEN, "", edge=AREA_GREEN), line(GREEN, "", lw=2.0)),
            mark("o", "states at $t=0$", ms=4.8, mew=0.9),
            RESTS,
            wall_line(),
        ],
    ),
]
fig = figure(5.12, LEGEND)
ax = box(fig, 0.44, 3.20, 4.49, 1.70)
ax.set_xlim(0.55, 1.95)
ax.set_ylim(0, 3)
D_ = dict(ls="none", marker="o", mfc=TEXT, mec=TEXT, mew=0, ms=4.8, zorder=8)
st = lambda nm, ls="-": dict(color=COL[nm], lw=2.2 if nm[0] == "A" else 1.8, ls=ls, gid=nm)
g = Ff + (Fp - Ff) * np.linspace(0, 1, 300) ** 2
ax.plot(g, [s1(F) if F > Ff else np.pi / 2 for F in g], **st("S1"))
g = np.linspace(Fp, F1, 200)
ax.plot(g, [s1(F) for F in g], **st("S1", DASHED))
g = Ff + (F2 - Ff) * np.linspace(0, 1, 300) ** 2
ax.plot(g, [s2(F) if F > Ff else np.pi / 2 for F in g], **st("S2", DASHED))
g = Fp + (Fe - Fp) * np.linspace(0, 1, 200)[1:] ** 2
g[-1] = Fe * (1 - 1e-12)
a = np.array([th.A(b_(F), k_(F))[0] for F in g])
ap = np.array([th.Ap(b_(F), k_(F))[0] for F in g])
c = s1(Fp)
ax.plot(np.r_[Fp, g], np.r_[c, a], **st("A"))
ax.plot(np.r_[Fp, g], np.r_[c, ap], **st("A'"))
for x, y, n_ in (
    (Ff, np.pi / 2, "fold"),
    (Fp, c, "pitchfork"),
    (Fe, a[-1], "end A"),
    (Fe, ap[-1], "end A'"),
    (F1, s1(F1), "end S1"),
    (F2, s2(F2), "end S2"),
):
    ax.plot(x, y, gid=n_, **D_)
ax.axvline(1, color=REF, ls=DOT, lw=1.3, gid="reference")
ax.set_xticks(np.arange(0.6, 1.91, 0.2))
ax.set_yticks([0, 1, 2, 3])
ax.set_xlabel(r"amplitude $F$  [$\omega^2R/2$]", labelpad=1)
ax.set_ylabel(r"phase $\varphi$  [radians]", labelpad=2)
letter(ax, "a", "phase of the right impact against the amplitude of the force")
label(ax, "fold", "fold", (Ff, np.pi / 2), (0.725, 1.62), gap=2.4)
label(ax, "pitchfork", "pitchfork", (Fp, c), (0.80, 0.36), gap=2.4)
label(ax, "$A$ ends", "end A", (Fe, a[-1]), (1.185, 1.50), gap=2.4)
label(ax, r"$A^{\prime}$ ends", "end A'", (Fe, ap[-1]), (1.195, 0.225), gap=2.4)
label(ax, "$S_2$ ends", "end S2", (F2, s2(F2)), (1.335, 2.58), gap=2.4)
label(ax, "$S_1$ ends", "end S1", (F1, s1(F1)), (1.70, 0.90), gap=2.4)
label(ax, "reference value", "reference", (1.0, 1.95), (1.185, 2.02))
F = 3.0
b, k = f / F, R / F
nx, nv = 398, 440
X = -1 + 2 * (np.arange(nx) + 0.5) / nx
V = -6.6 + 13.2 * (np.arange(nv) + 0.5) / nv
fn = DATA + "/basins_F3.npz"
if not os.path.exists(fn):
    XX, VV = np.meshgrid(X, V)
    tz, f1, d1, fin, fe = vio.many(b, k, np.column_stack([XX.ravel(), VV.ravel()]) / F, 200, Nfate=200)
    np.savez_compressed(fn, tz=tz.reshape(nv, nx).astype(np.float32), fin=(fin * F).reshape(nv, nx, 2))
q = np.load(fn)
tz, fin = q["tz"], q["fin"]
at = []
for z0 in ((0.406442, -0.670759), (0.993480, 0.342954), (0.259800, 2.398388)):
    z, err, J, ev = newton(b, k, np.array(z0) / F)
    at.append(z * F)
    print(
        "attractor (%.6f, %.6f): closure %.1e, multipliers" % (z[0] * F, z[1] * F, err * F),
        np.round(np.linalg.eigvals(J), 6),
        " right, left, reversals, rests",
        counts(ev),
    )
D = np.array([np.abs(fin - a).max(axis=2) for a in at])
w = D.argmin(axis=0)
far = D.min(axis=0) > 1e-6
print(
    "no velocity zero within 200 periods: %d states; farther than 1e-6 from the three attractors after 200 periods: %d; shares"
    % ((tz < 0).sum(), far.sum()),
    [round(float((w == i).mean()), 4) for i in range(3)],
)
AREA3, C3 = [BASIN, AREA_ORANGE, AREA_GREEN], [BLUE, ORANGE, GREEN]
ax = box(fig, 0.44, 0.46, 2.36, 2.20)
ax.imshow(
    w,
    extent=(-1, 1, -6.6, 6.6),
    origin="lower",
    aspect="auto",
    cmap=ListedColormap(AREA3),
    vmin=-0.5,
    vmax=2.5,
    interpolation="nearest",
    rasterized=True,
)
for a, n_ in zip(at, ("focus", "P", "sP")):
    ax.plot(*a, "o", mfc=WHITE, mec=TEXT, mew=1.2, ms=5.4, zorder=8, clip_on=False, gid=n_)
ax.set_xlim(-1, 1)
ax.set_ylim(-6.6, 6.6)
ax.set_xticks([-1, -0.5, 0, 0.5, 1])
ax.set_xticklabels(["$-1$", "$-0.5$", "0", "0.5", "1"])
ax.set_yticks([-6, -3, 0, 3, 6])
ax.set_xlabel(POSR, labelpad=1)
ax.set_ylabel(VELR, labelpad=1)
letter(ax, "b", "three basins at $F=3$")
label(ax, "focus", "focus", at[0], (0.44, -2.75), plate=True)
label(ax, "$P$", "P", at[1], (0.80, 1.75), plate=True)
label(ax, r"$\sigma(P)$", "sP", at[2], (0.02, 4.15), plate=True)
ax = box(fig, 3.26, 0.46, 1.67, 2.20)
ax.set_xlim(0, 1)
ax.set_ylim(-1.28, 1.28)
walls(ax, -1, 1)
M_ = []
for a, c, n_ in reversed(list(zip(at, C3, ("focus", "P", "sP")))):
    ts, xs, vs, ev = motion(f, R, F, a, T)
    ax.plot(ts / T, xs, color=c, lw=2.0 if c != ORANGE else 1.7, gid=n_)
    draw_rests(ax, ev, T, unit=T)
    M_.append((ts / T, xs))
ax.set_xticks([0, 0.5, 1])
ax.set_xticklabels(["0", "0.5", "1"])
ax.set_yticks([-1, 0, 1])
ax.set_xlabel(TIME, labelpad=1)
ax.set_ylabel(PXR, labelpad=0)
letter(ax, "c", "the attracting motions")
label(ax, "focus", "focus", near(ax, *M_[2], (0.705, -0.52)), (0.79, -0.78), size=8.4)
label(ax, "$P$", "P", near(ax, *M_[1], (0.70, 0.55)), (0.565, 0.80))
label(ax, r"$\sigma(P)$", "sP", near(ax, *M_[0], (0.175, -0.35)), (0.095, -0.72))
print(save(fig, "forcing"))
