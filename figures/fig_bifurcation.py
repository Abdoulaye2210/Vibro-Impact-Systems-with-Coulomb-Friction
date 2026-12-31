"""The locked motions against the friction at F = omega = 1, R = 2: phase of the right impact and residue."""

from common import *
import theory as th
from scipy.optimize import brentq

k = 2.0
bp = th.bpf(k)
bend = brentq(lambda b: th.kend(b) - k, 0.3, 0.4, xtol=1e-14)
bf = 2 / np.pi
B = np.concatenate([np.linspace(1e-6, 0.6, 1500), bf - np.geomspace(bf - 0.6, 1e-12, 400)])
BA = np.concatenate([np.linspace(bend, 0.46, 400), bp - np.geomspace(bp - 0.46, 1e-11, 200)])
p1 = np.arcsin(np.pi * B / 2)
r1 = np.array([(2 - th.trS(b, k, 1)) / 4 for b in B])
r2 = np.array([(2 - th.trS(b, k, 2)) / 4 for b in B])
hyp = B < bp
pa = np.array([th.A(b, k)[0] for b in BA])
pb = np.array([th.Ap(b, k)[0] for b in BA])
ra = np.array([(2 - th.trA(b, -th.rho(b, k))) / 4 for b in BA])
print(
    "S1 zero-free for all f in the figure:",
    bool(np.all(th.k1(B) < k)),
    " S2:",
    bool(np.all(th.k2(B)[1:] <= k)),
    " pitchfork",
    bp,
    " end",
    bend,
    "\nresidue of S1: at f=0 %.4f, at 0.4 %.4f, largest %.4f; S2 at 0.4: %.2f; A: end %.4f, at 0.4 %.4f"
    % (
        r1[0],
        (2 - th.trS(0.4, k, 1)) / 4,
        r1.max(),
        (2 - th.trS(0.4, k, 2)) / 4,
        ra[0],
        (2 - th.trA(0.4, -th.rho(0.4, k))) / 4,
    ),
)
LEGEND = [
    (
        "",
        [
            line(COL["S1"], "$S_1$", lw=1.8),
            line(COL["S2"], "$S_2$", ls=DASHED, lw=1.8),
            line(COL["A"], "$A$", lw=2.2),
            line(COL["A'"], r"$A^{\prime}$", lw=2.2),
            line(GRAY, "solid: elliptic", lw=1.4),
            line(GRAY, "dashed: hyperbolic", ls=DASHED, lw=1.4),
            line(REF, "$f/F=0.4$", ls=DOT, lw=1.2),
        ],
    )
]
fig = figure(2.98, LEGEND)
D_ = dict(ls="none", marker="o", mfc=TEXT, mec=TEXT, mew=0, ms=4.8, zorder=8)
ax = box(fig, 0.58, 0.46, 1.86, 2.30)
s1, s2 = dict(color=COL["S1"], lw=1.8), dict(color=COL["S2"], lw=1.8)
ax.plot(B[hyp], p1[hyp], ls=DASHED, gid="S1", **s1)
ax.plot(B[~hyp], p1[~hyp], gid="S1", **s1)
ax.plot(B, np.pi - p1, ls=DASHED, gid="S2", **s2)
ax.plot(BA, pa, color=COL["A"], lw=2.2, gid="A")
ax.plot(BA, pb, color=COL["A'"], lw=2.2, gid="A'")
ax.plot(bp, np.arcsin(np.pi * bp / 2), gid="pitchfork", **D_)
ax.plot(bf, np.pi / 2, gid="fold", **D_)
ax.plot([bend] * 2, [pa[0], pb[0]], gid="ends", **D_)
ax.axvline(0.4, color=REF, ls=DOT, lw=1.2)
ax.set_xlim(0, 0.7)
ax.set_ylim(0, np.pi)
ax.set_yticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
ax.set_yticklabels(["$0$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
ax.set_xticks([0, 0.2, 0.4, 0.6])
ax.set_xlabel("friction $f/F$", labelpad=1)
ax.set_ylabel(r"phase $\varphi$  [radians]", labelpad=2)
letter(ax, "a", "phase of the right impact")
tag(ax, 0.27, 2.87, "$S_2$")
tag(ax, 0.13, 0.42, "$S_1$")
label(ax, "fold", "fold", (bf, np.pi / 2), (0.545, 1.88), gap=2.4)
label(ax, "pitchfork", "pitchfork", (bp, np.arcsin(np.pi * bp / 2)), (0.575, 0.46), gap=2.4)
label(ax, "$A$ ends", "ends", (bend, pa[0]), (0.235, 1.42), gap=2.4)
label(ax, r"$A^{\prime}$ ends", "ends", (bend, pb[0]), (0.535, 0.17), gap=2.4)
ax = box(fig, 3.07, 0.46, 1.86, 2.30)
ax.set_xlim(0, 0.7)
ax.set_ylim(-1.5, 1.25)
ax.axhspan(0, 1, fc=PALE_GRAY, ec="none", lw=0, zorder=0.4)
for y in (0, 1):
    ax.axhline(y, color=LIGHT, lw=0.8)
ax.plot(B[hyp], r1[hyp], ls=DASHED, gid="S1", **s1)
ax.plot(B[~hyp], r1[~hyp], gid="S1", **s1)
ax.plot(B, r2, ls=DASHED, gid="S2", **s2)
ax.plot(BA, ra, color=COL["A"], lw=2.2, gid="A")
ax.plot(bp, 0, gid="pitchfork", **D_)
ax.plot(bf, 0, gid="fold", **D_)
ax.plot(bend, ra[0], gid="ends", **D_)
ax.axvline(0.4, color=REF, ls=DOT, lw=1.2)
ax.set_xticks([0, 0.2, 0.4, 0.6])
ax.set_yticks([-1.5, -1, -0.5, 0, 0.5, 1])
ax.set_xlabel("friction $f/F$", labelpad=1)
ax.set_ylabel(r"residue $(2-\mathrm{tr}\,D\Phi)/4$", labelpad=1)
letter(ax, "b", "residue")
tag(ax, 0.188, 0.50, "elliptic: residue\nbetween 0 and 1", halo=0, size=8.4)
label(ax, "$S_1$", "S1", near(ax, B[hyp], r1[hyp], (0.33, -0.75)), (0.43, -0.98))
label(ax, "$S_2$", "S2", (B[np.argmin(np.abs(r2 + 0.95))], -0.95), (0.565, -1.17))
label(ax, r"$A$, $A^{\prime}$", "A", near(ax, BA, ra, (0.365, 0.86)), (0.475, 1.13))
print(save(fig, "bifurcation"))
