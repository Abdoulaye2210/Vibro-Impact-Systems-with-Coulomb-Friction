"""The branch of A at kappa = 2: position at t = 0 (Newton's method on the integrator) and rotation number (closed form)."""

from common import *
import theory as th
from scipy.optimize import brentq

k = 2.0
bend = brentq(lambda b: th.kend(b) - k, 0.30, 0.40, xtol=1e-14)
bp = th.bpf(k)
print("end of the branch", bend, " pitchfork", bp)
B = np.concatenate([np.linspace(bend + 1e-7, 0.46, 220), bp - np.geomspace(bp - 0.46, 1e-9, 80)])
cl = np.array([th.zA(b, k) for b in B])
rot = np.array([np.arccos(np.clip(th.trA(b, -th.rho(b, k)) / 2, -1, 1)) / T for b in B])
# independent continuation with the integrator
nb = np.linspace(0.3485, 0.4655, 40)
z = th.zA(0.4, k)
pts = {}
for direction in (nb[nb >= 0.4], nb[nb < 0.4][::-1]):
    y = th.zA(0.4, k).copy()
    for b in direction:
        for _ in range(40):
            w, ev, J = vio.flow(b, k, y, jac=True)
            d = np.linalg.solve(J - np.eye(2), w - y)
            y = y - d
            if np.abs(d).max() < 1e-13:
                break
        pts[b] = (y.copy(), np.trace(J), len(ev))
key = sorted(pts)
err = max(np.abs(pts[b][0] - th.zA(b, k)).max() for b in key)
print(
    "largest distance between the continued points and the closed form",
    err,
    " every motion has two impacts and no other event:",
    all(pts[b][2] == 2 for b in key),
)
LEGEND = [
    (
        "",
        [
            line(BLUE, "closed form", lw=1.8),
            mark("o", "integrator", WHITE, INK, ms=4.4, mew=1.0),
            line(REF, "$f/F=0.4$", ls=DOT, lw=1.2),
            line(RED, "pitchfork of $S_1$", ls=DASH, lw=1.4),
        ],
    )
]
fig = figure(2.62, LEGEND)
Q = np.array(key)
ax = box(fig, 0.52, 0.46, 1.86, 1.94)
ax.plot(B, cl[:, 0], color=BLUE, lw=1.8, zorder=5, gid="closed form")
ax.plot(
    Q[::2], [pts[b][0][0] for b in key][::2], "o", mfc=WHITE, mec=INK, ms=4.4, mew=1.0, zorder=4, gid="integrator"
)
ax.axvline(0.4, color=REF, ls=DOT, lw=1.2, gid="reference")
ax.axvline(bp, color=RED, ls=DASH, lw=1.4, gid="pitchfork")
ax.set_xlim(0.329, 0.475)
ax.set_ylim(0.04, 0.265)
ax.set_xticks([0.35, 0.40, 0.45])
ax.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25])
ax.set_xlabel("friction $f/F$", labelpad=1)
ax.set_ylabel(POS, labelpad=1)
letter(ax, "a", "position at $t=0$")
label(ax, "$A$ ends where\nits velocity\ntouches zero", "closed form", (B[0], cl[0, 0]), (0.3635, 0.150))
label(ax, "$A$ leaves $S_1$\nat the pitchfork", "pitchfork", (bp, 0.256), (0.3645, 0.243))
ax = box(fig, 2.98, 0.46, 1.86, 1.94)
ax.plot(B, rot, color=BLUE, lw=1.8, zorder=5, gid="closed form")
ax.plot(
    Q[::2],
    [np.arccos(pts[b][1] / 2) / T for b in key][::2],
    "o",
    mfc=WHITE,
    mec=INK,
    ms=4.4,
    mew=1.0,
    zorder=4,
    gid="integrator",
)
ax.set_xlim(0.329, 0.475)
ax.set_ylim(0, 0.43)
for q, w, y in ((1 / 3, "1/3", 0.0), (2 / 7, "2/7", 0.004), (1 / 4, "1/4", -0.004), (1 / 5, "1/5", 0.0)):
    ax.axhline(q, color=LIGHT, lw=1.0, zorder=1, gid="resonances")
    tag(ax, 0.4535, q + y, w, size=8.4)
ax.axvline(0.4, color=REF, ls=DOT, lw=1.2, gid="reference")
ax.axvline(bp, color=RED, ls=DASH, lw=1.4, gid="pitchfork")
ax.set_xticks([0.35, 0.40, 0.45])
ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
ax.set_xlabel("friction $f/F$", labelpad=1)
ax.set_ylabel(r"$\theta/2\pi$  [turns per period]", labelpad=1)
letter(ax, "b", "rotation number")
label(ax, "reference\npoint", "reference", (0.4, 0.055), (0.3655, 0.085))
label(ax, "resonances", "resonances", (0.432, 1 / 3), (0.4335, 0.392))
print("rotation numbers: end %.7f, reference %.9f" % (rot[0], np.arccos(th.trA(0.4, -th.rho(0.4, k)) / 2) / T))
print(save(fig, "branchA"))
