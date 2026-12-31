"""The twist of A along its branch at kappa = 2: rotation number, first Birkhoff coefficient, rotation angle against action."""

from common import *
import theory as th, birkhoff as bk, curves as cu
from scipy.optimize import brentq

k = 2.0
bend = brentq(lambda b: th.kend(b) - k, 0.3, 0.4, xtol=1e-14)
bp = th.bpf(k)
f = DATA + "/twist_b1.npz"
if not os.path.exists(f):
    B = np.concatenate(
        [
            np.linspace(bend + 1e-6, 0.3785, 28),
            0.3791788 - np.geomspace(6e-4, 1e-5, 14),
            0.3791788 + np.geomspace(1e-5, 6e-4, 14),
            np.linspace(0.38, 0.41, 40),
            np.linspace(0.412, 0.4635, 40),
        ]
    )
    b1 = np.array([float(bk.A(repr(float(b)), 2)[1]) for b in B])
    np.savez(f, B=B, b1=b1)
B, b1 = np.load(f)["B"], np.load(f)["b1"]
tab = {b: bk.A(b, 2) for b in ("0.37", "0.38", "0.39", "0.3998", "0.4", "0.40003", "0.4002", "0.41", "0.42", "0.44")}
for b, r in tab.items():
    print(
        "f = %-8s rotation number %.6f  b1 = %.12g   (real part of conj(lambda) c1: %.1e)"
        % (b, float(r[0] / (2 * bk.mp.pi)), float(r[1]), float(r[2]))
    )
print("zero of b1 at", brentq(lambda b: float(bk.A(repr(b), 2)[1]), 0.39999, 0.40005, xtol=1e-13))


# rotation angle against action on orbits of the return map
def measured(b, radii, N=20000):
    a = th.A(b, k)
    c = (a[0], a[2])
    c2 = np.array([c[0], c[1] ** 2 / 2])
    Bm, t0 = cu.norm_frame(cu.g_jac(b, k, c[0], c[1], 2))
    g = t0 / T
    out = []
    for r in radii:
        z = c2 + Bm @ np.array([r, 0.0])
        if z[1] <= 0:
            continue
        Pn, ok = cu.orbitE(b, k, z[0], np.sqrt(2 * z[1]), N, 2)
        if not ok:
            continue
        rot = cu.rot_number(Pn, c2, Bm, g)
        y = np.linalg.solve(Bm, (Pn - c2).T)
        an = np.arctan2(y[1], y[0])
        o = np.argsort(an)
        q = y[:, o]
        s = 0.5 * abs(np.sum(q[0] * np.roll(q[1], -1) - q[1] * np.roll(q[0], -1)))
        out.append((s / T, abs(rot) * T, r))
    return np.array(out), abs(t0)


f = DATA + "/twist_angles.npz"
if not os.path.exists(f):
    D_ = {}
    for b in (0.390, 0.395, 0.400, 0.405, 0.410):
        m, t0 = measured(b, np.linspace(0.0035, 0.054, 506))
        D_["m%.3f" % b] = m
        D_["t%.3f" % b] = t0
    np.savez(f, **D_)
FIVE = {0.390: ORANGE, 0.395: YELLOW, 0.400: BLUE, 0.405: GREEN, 0.410: GRAY}
LEGEND = [
    (
        "(a), (b)",
        [
            line(BLUE, "motion $A$", lw=2.0),
            line(REF, "$f/F=0.4$", ls=DOT, lw=1.2),
            line(LIGHT, "strong resonances and 1/5", lw=1.1),
        ],
    ),
    ("(b)", [line(RED, "pole of $b_1$", ls=DASH, lw=1.4), mark("o", "zero of $b_1$", RED, RED, ms=5.0, mew=0)]),
    (
        "(c)",
        [
            *[
                line(FIVE[b], ("$f/F=%.3f$" if b == 0.39 else "%.3f") % b, lw=2.6 if b == 0.4 else 1.6)
                for b in sorted(FIVE)
            ]
        ],
    ),
]
q = np.load(f)
fig = figure(5.06, LEGEND)
ax = box(fig, 0.50, 3.10, 1.86, 1.74)
bb = np.linspace(bend + 1e-9, bp - 1e-9, 600)
ax.set_xlim(0.338, 0.475)
ax.set_ylim(0, 0.43)
for v, w in ((1 / 3, "1/3"), (1 / 4, "1/4"), (1 / 5, "1/5")):
    ax.axhline(v, color=LIGHT, lw=1.1, zorder=1)
    tag(ax, 0.4555, v, w, size=8.4)
ax.axvline(0.4, color=REF, ls=DOT, lw=1.2)
ax.plot(
    bb, [np.arccos(np.clip(th.trA(b, -th.rho(b, k)) / 2, -1, 1)) / T for b in bb], color=BLUE, lw=2.0, gid="rotation"
)
ax.set_xticks([0.35, 0.40, 0.45])
ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
ax.set_xlabel("friction $f/F$", labelpad=1)
ax.set_ylabel(r"$\theta/2\pi$  [turns per period]", labelpad=1)
letter(ax, "a", "rotation number of $A$")
ax = box(fig, 3.06, 3.10, 1.86, 1.74)
ax.set_xlim(0.338, 0.475)
ax.set_ylim(-600, 600)
ax.axhline(0, color=LIGHT, lw=0.8)
ax.axvline(0.3791788, color=RED, ls=DASH, lw=1.4, gid="pole")
ax.axvline(0.4, color=REF, ls=DOT, lw=1.2)
for i in (B < 0.3791788, B > 0.3791788):
    ax.plot(B[i], b1[i], color=BLUE, lw=2.0, gid="b1")
ax.plot(0.4000286, 0, "o", mfc=RED, mec=RED, mew=0, ms=5.0, zorder=8, gid="zero")
ax.set_xticks([0.35, 0.40, 0.45])
ax.set_yticks([-600, -300, 0, 300, 600])
ax.set_xlabel("friction $f/F$", labelpad=1)
ax.set_ylabel(r"$b_1$  [$\omega^3/F^2$]", labelpad=-3)
letter(ax, "b", "first Birkhoff coefficient")
label(ax, "pole:\n" + r"$\theta/2\pi$" + "\n$=1/3$", "pole", (0.3791788, 90), (0.3575, 330))
label(ax, "$b_1=0$ at\n$f/F=0.400029$", "zero", (0.4000286, 0), (0.4365, 270), gap=2.6)
ax = box(fig, 0.50, 0.46, 4.42, 2.06)
grid(ax)
ax.set_xlim(0, 7.8)
ax.set_ylim(-9.4, 3)
ax.axhline(0, color=LIGHT, lw=0.8)
for b in (0.390, 0.395, 0.405, 0.410, 0.400):
    M, t0 = q["m%.3f" % b], float(q["t%.3f" % b])
    d = (M[:, 1] - t0) * 100
    I_ = M[:, 0] * 1e4
    lock = np.zeros(len(M), bool)
    for w in range(3, 61):
        r_ = M[:, 1] / T * w
        lock |= np.abs(r_ - np.round(r_)) < 1e-6 * w  # orbits of an island chain have a rational rotation number
    lock[1:] |= (
        M[1:, 0] <= np.maximum.accumulate(M[:, 0])[:-1]
    )  # so does an action that does not grow with the distance
    j = np.where(~lock)[0]
    ax.plot(I_[j], d[j], "-", color=FIVE[b], lw=2.6 if b == 0.4 else 1.6, gid="angle")
    e = j[-1]
    tag(ax, I_[e] + 0.09, d[e] - 0.05, "$f/F=0.390$" if b == 0.39 else "%.3f" % b, ha="left", size=8.6)
    print(
        "f = %.3f: %d orbits, %d locked in a chain, last action %.3e, largest rise %.4e rad"
        % (b, len(M), lock.sum(), M[-1, 0], (M[:, 1] - t0).max()),
        " slope of the first orbits",
        np.polyfit(M[:3, 0], M[:3, 1] - t0, 1)[0],
    )
    if b == 0.39:
        tag(ax, 2.35, 1.18, "the angle first rises", size=8.6)
ax.set_yticks([-8, -6, -4, -2, 0, 2])
ax.set_xlabel(r"action $10^4\,I$  [$F^2/\omega^3$]", labelpad=1)
ax.set_ylabel(r"$100\,(\theta(I)-\theta(0))$  [radians]", labelpad=1)
letter(ax, "c", "change of the rotation angle across the island of $A$")
tag(ax, 1.55, -6.3, "above $f/F=0.400029$\nthe angle falls from the start", size=8.6)
print(save(fig, "twist"))
