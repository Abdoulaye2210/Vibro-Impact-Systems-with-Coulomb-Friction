"""The washboard: potential, area of the island against the gap, and the reduced map at beta = 0.3, kappa = 50."""

from common import *
import theory as th

LEGEND = [
    (
        "(a)",
        [
            line(GRAY, "$b=0$", ls=DASH),
            line(BLUE, "$b=0.47$", lw=2.2),
            line(GREEN, "$b=0.9$"),
            line(BLUE, "height of the hilltop", ls=DOT, lw=1.3),
        ],
    ),
    (
        "(b)",
        [
            line(GREEN, r"$\beta=0.1$", lw=1.6, m="s", mfc=WHITE, mew=1.1),
            line(BLUE, r"$\beta=0.3$", lw=1.8, m="o", mfc=WHITE, mew=1.1),
            line(ORANGE, r"$\beta=0.5$", lw=1.6, m="^", mfc=WHITE, mew=1.1),
            line(REF, "ratio one", ls=DASH, lw=1.2),
        ],
    ),
    (
        "(c)",
        [
            points("orbits in the well", *shades(4)),
            points("outside", GRAY, GRAY, GRAY, ms=6),
            line(RED, "separatrix", lw=2.2),
            locked("S1"),
            locked("S2"),
        ],
    ),
]
fig = figure(5.52, LEGEND)
ax = box(fig, 0.44, 3.44, 1.96, 1.86)
ax.set_xlim(-0.25, 3.35)
ax.set_ylim(-1.5, 8.5)
p = np.linspace(-0.9, 3.4 * np.pi, 1500)
bb = np.pi * 0.3 / 2
I_, pt = th.Iwell(bb)
ph = np.arcsin(bb)
q = np.linspace(ph, pt, 400)
ax.fill_between(q / np.pi, np.cos(q) + bb * q, np.cos(ph) + bb * ph, fc=PALE_BLUE, ec="none", lw=0, zorder=0.6)
ax.plot([ph / np.pi, pt / np.pi], [np.cos(ph) + bb * ph] * 2, color=BLUE, lw=1.3, ls=DOT, gid="height")
ax.plot(ph / np.pi, np.cos(ph) + bb * ph, "+", color=TEXT, ms=7, mew=1.7, zorder=8, gid="S2")
for b_, c, l, w in ((0.0, GRAY, DASH, 1.5), (bb, BLUE, "-", 2.2), (0.9, GREEN, "-", 1.6)):
    ax.plot(p / np.pi, np.cos(p) + b_ * p, color=c, ls=l, lw=w, gid="b=%.2f" % b_)
print(
    "well for b = %.4f from psi_h = %.4f to psi_t = %.4f (in units of pi: %.4f, %.4f)"
    % (bb, ph, pt, ph / np.pi, pt / np.pi)
)
ax.set_xticks([0, 1, 2, 3])
ax.set_xticklabels(["$0$", r"$\pi$", r"$2\pi$", r"$3\pi$"])
ax.set_yticks([0, 2, 4, 6, 8])
ax.set_xlabel(r"phase $\psi$  [radians]", labelpad=1)
ax.set_ylabel(r"potential $\cos\psi+b\psi$", labelpad=1)
letter(ax, "a", "tilted potential")
tag(ax, 1.95, 7.75, "$b=0.9$")
tag(ax, 2.72, 4.72, "$b=0.47$")
tag(ax, 1.62, -1.05, "$b=0$")
label(ax, "hilltop $S_2$", "S2", (ph / np.pi, np.cos(ph) + bb * ph), (0.42, 3.15))
tab = np.load(DATA + "/table_area.npz")
K_ = tab["K"]
ax = box(fig, 2.97, 3.44, 1.96, 1.86)
ax.set_xlim(3.3, 230)
ax.set_ylim(0, 1.1)
grid(ax)
ax.axhline(1, color=REF, ls=DASH, lw=1.2)
for j, (c, w, m_) in enumerate(((GREEN, 1.6, "s"), (BLUE, 1.8, "o"), (ORANGE, 1.6, "^"))):
    ax.semilogx(
        K_, tab["R"][:, j], "-", color=c, lw=w, marker=m_, ms=4.4, mfc=WHITE, mec=c, mew=1.1, gid="beta %d" % j
    )
ax.set_xticks([10, 100])
ax.set_xticklabels(["$10$", "$100$"])
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
ax.set_xlabel(r"gap $\kappa=R\omega^2/F$", labelpad=1)
ax.set_ylabel(r"$\mathrm{area}/\mathcal{A}$", labelpad=1)
letter(ax, "b", "area over its limit")
label(
    ax,
    r"$\beta=0.5$",
    "beta 2",
    (np.exp(0.5 * np.log(K_[0] * K_[1])), 0.5 * (tab["R"][0, 2] + tab["R"][1, 2])),
    (5.5, 0.86),
)
label(ax, r"$\beta=0.3$", "beta 1", near(ax, K_, tab["R"][:, 1], (26, 0.84)), (52, 0.70))
label(ax, r"$\beta=0.1$", "beta 0", near(ax, K_, tab["R"][:, 0], (24, 0.57)), (52, 0.45))
b, k = 0.3, 50.0
s1, s2 = th.S1(b, k), th.S2(b, k)
ax = box(fig, 0.44, 0.46, 4.49, 2.42)
ax.set_xlim(-np.pi, np.pi)
ax.set_ylim(9, 23.5)
c = np.array(s1)
rr = np.linspace(0.06, 0.955, 18)
phs = c[0] + rr * (s2[0] - c[0])
esc = 0
for i, p0 in enumerate(phs):
    o, n = vio.gorbit(b, k, p0, s1[1] + (s2[1] - s1[1]) * (p0 - c[0]) / (s2[0] - c[0]), 3000)
    dots(ax, o, shades(len(phs))[i], ms=1.9, gid="orbits")
    esc += n < 3000
for p0, W0 in (
    (-2.6, 16.4),
    (-2.2, 18.5),
    (-1.2, 21.5),
    (0.3, 22.3),
    (2.9, 15.6),
    (1.9, 12.4),
    (0.6, 11.6),
    (-1.0, 12.4),
    (-2.9, 14.6),
    (-1.7, 20.2),
):
    o, n = vio.gorbit(b, k, p0, W0, 3000)
    o = np.vstack([[p0, W0], o])
    o[:, 0] = np.mod(o[:, 0] + np.pi, T) - np.pi
    dots(ax, o, GRAY, ms=4.4, gid="outside")
V_ = lambda f: -2 * np.cos(f) - np.pi * b * f
ft = np.pi - pt
f_ = np.linspace(ft, s2[0], 3000)
P_ = np.sqrt(np.maximum(0, 2 * (V_(s2[0]) - V_(f_)))) / np.pi
for s in (1, -1):
    ax.plot(
        f_, k / np.pi + 2 / np.pi * np.cos(f_) - s * np.sqrt(k) * P_, color=RED, lw=2.2, zorder=6, gid="separatrix"
    )
fixed(ax, "S1", s1)
fixed(ax, "S2", s2)
print("orbits inside the well that stop:", esc, "of", len(phs))
ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "$0$", r"$\pi/2$", r"$\pi$"])
ax.set_yticks([10, 15, 20])
ax.set_xlabel(r"phase $\varphi$ of the departure  [radians]", labelpad=1)
ax.set_ylabel(r"speed $W$  [$F/\omega$]", labelpad=1)
letter(ax, "c", r"orbits of the reduced map at $\beta=0.3$, $\kappa=50$")
x_, y_ = f_, k / np.pi + 2 / np.pi * np.cos(f_) + np.sqrt(k) * P_
label(ax, "separatrix of the pendulum", "separatrix", near(ax, x_, y_, (1.55, 18.9)), (2.02, 21.4))
label(ax, "saddle $S_2$", "S2", s2, (2.62, 13.4), gap=3.4)
label(ax, "center $S_1$", "S1", s1, (-1.70, 13.2), gap=3.4)
label(ax, "these motions stop\nafter a few impacts", "outside", (-2.2, 18.5), (-2.25, 21.6), gap=1.8)
print(save(fig, "washboard"))
