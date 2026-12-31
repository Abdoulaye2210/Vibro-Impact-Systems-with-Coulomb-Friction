"""Above the threshold: the plane of the parameters, the width of the window of coexistence, the function e_beta and the map T_kappa."""

from common import *
from scipy.optimize import brentq

bar = 2 / np.pi
a_ = np.arccos
u0 = lambda b, t: np.sin(t) + np.sin(a_(b)) - b * (t + a_(b))  # speed after the release at -a
X0 = lambda b, t: -np.cos(t) + b + np.sin(a_(b)) * (t + a_(b)) - b * (t + a_(b)) ** 2 / 2  # distance travelled
s1 = lambda b: brentq(
    lambda t: u0(b, t), a_(b) + 1e-9, np.pi - a_(b) * 0.999 if b > bar + 1e-12 else np.pi - a_(b) + 1e-12
)
D_ = lambda b: X0(b, s1(b))
g_ = lambda s: (1 - np.cos(s)) / s
sg = brentq(lambda s: np.sin(s) * s - (1 - np.cos(s)), 1.5, 3.0)
bg = g_(sg)


def kg(b):
    if b >= bg:
        return D_(b)
    a = a_(b)
    f = lambda t: 2 + np.sqrt(1 - b * b) - np.sin(t) - b * (t + a)
    t = brentq(f, np.pi / 2, np.pi - a + 1e-12)
    return b + np.cos(t) + 2 * t - np.pi + (t + a) * np.sqrt(1 - b * b) - b * (t + a) ** 2 / 2


print("beta_g = %.7f, D(2/pi) = %.7f, kappa_g(2/pi) = %.7f" % (bg, D_(bar), kg(bar)))


def e(b, d):
    """rest distance from the right wall at the phase pi - a after the release at the phase -a at the distance d (left wall far away)"""
    a = a_(b)
    K = 60.0
    z, ev = vio.flow(b, K, (K / 2 - d, 0.0), t0=-a + 1e-12, t1=np.pi - a, maxev=100000)
    return K / 2 - z[0]


LEGEND = [
    (
        "(a), (b)",
        [
            line(RED, r"$\kappa_g(\beta)$", lw=2.2),
            line(BLUE, r"$D(\beta)$", lw=1.8),
            mark("o", r"$\beta=\beta_g$", TEXT, TEXT, ms=4.8, mew=0),
        ],
    ),
    (
        "(c)",
        [
            line(BLUE, r"$\beta=2/\pi$", lw=2.0),
            line(GREEN, r"$\beta=0.68$", lw=1.7),
            line(ORANGE, r"$\beta=0.75$", lw=1.7),
        ],
    ),
    (
        "(d)",
        [
            line(BLUE, r"$T_\kappa$ and orbit, $\kappa=0.55$", lw=1.8),
            line(RED, r"the same, $\kappa=0.62$", lw=1.8),
            line(LIGHT, "diagonal", lw=1.1),
        ],
    ),
]
fig = figure(4.72, LEGEND)
B = np.linspace(bar, 0.999, 500)
d_, k_ = np.array([D_(b) for b in B]), np.array([kg(b) for b in B])
ax = box(fig, 0.50, 2.76, 1.90, 1.76)
ax.set_xlim(bar, 1)
ax.set_ylim(0, 0.8)
ax.fill_between(B, k_, 0.8, fc=PALE_BLUE, ec="none", lw=0, zorder=0.5)
ax.plot(B, k_, color=RED, lw=2.2, gid="kg", zorder=3)
ax.plot(B, d_, color=BLUE, lw=1.4, gid="D", zorder=4)
ax.plot(bg, kg(bg), "o", mfc=TEXT, mec=TEXT, mew=0, ms=4.8, zorder=8, gid="bg")
ax.set_xticks([0.7, 0.8, 0.9, 1.0])
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
ax.set_xlabel(r"friction $\beta=f/F$", labelpad=1)
ax.set_ylabel(r"gap $\kappa=R\omega^2/F$", labelpad=1)
letter(ax, "a", "plane of the parameters")
tag(ax, 0.845, 0.62, "every motion ends on\nthe sliding family", halo=0, size=8.4)
tag(ax, 0.708, 0.105, "impacts\nin every\nhalf period", halo=0, size=8.4)
label(ax, r"$\beta_g$", "bg", (bg, kg(bg)), (0.80, 0.475), gap=2.4)
ax = box(fig, 3.02, 2.76, 1.90, 1.76)
grid(ax)
b2 = np.linspace(bar, 0.76, 600)
w = np.array([kg(b) - D_(b) for b in b2])
ax.fill_between(b2, 0, w * 100, fc=PALE_RED, ec="none", lw=0)
ax.plot(b2, w * 100, color=RED, lw=2.2, gid="width")
ax.plot(bg, 0, "o", mfc=TEXT, mec=TEXT, mew=0, ms=4.8, zorder=8, gid="bg", clip_on=False)
ax.set_xlim(bar, 0.755)
ax.set_ylim(0, 1.85)
ax.set_xticks([0.64, 0.68, 0.72])
ax.set_yticks([0, 0.5, 1, 1.5])
ax.set_xlabel(r"friction $\beta=f/F$", labelpad=1)
ax.set_ylabel(r"$100\,(\kappa_g-D)$", labelpad=1)
letter(ax, "b", "width of the window")
label(
    ax,
    r"$\beta_g=0.7246$" if abs(bg - 0.7246) < 5e-5 else r"$\beta_g=%.4f$" % bg,
    "bg",
    (bg, 0),
    (0.722, 0.55),
    gap=2.6,
)
ax.plot(0.6445, 0.62, ".", ms=0.1, mew=0, alpha=0, gid="window")
label(ax, "coexistence with a motion\nthat has impacts", "window", (0.6445, 0.62), (0.7045, 1.32), size=8.4)
print("width at the threshold: %.6f" % w[0])
ax = box(fig, 0.50, 0.46, 1.90, 1.76)
grid(ax)
d = np.linspace(1e-4, 0.8, 500)
E = {}
for b, c, l in ((bar + 1e-9, BLUE, 2.0), (0.68, GREEN, 1.7), (0.75, ORANGE, 1.7)):
    E[b] = np.array([e(b, x) for x in d])
    ax.plot(d, E[b], color=c, lw=l, gid="e%.2f" % b)
    print(
        "beta %.4f: largest e on [0, D] %.5f, D = %.5f, e(0.8) - (0.8 - D) = %.1e"
        % (b, E[b][d <= D_(b)].max(), D_(b), E[b][-1] - (0.8 - D_(b)))
    )
ax.set_xlim(0, 0.8)
ax.set_ylim(-0.012, 0.42)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
ax.set_xlabel(r"release distance $d$  [$F/\omega^2$]", labelpad=1)
ax.set_ylabel(r"rest distance $e_\beta(d)$  [$F/\omega^2$]", labelpad=1)
letter(ax, "c", r"the function $e_\beta$")
k3 = list(E)
label(ax, r"$\beta=0.75$", "e0.75", near(ax, d, E[k3[2]], (0.68, 0.24)), (0.40, 0.33))
ax = box(fig, 3.02, 0.46, 1.90, 1.76)
b = 0.65
ax.plot([0.4, 0.7], [0.4, 0.7], color=LIGHT, lw=1.2)
for k, c in ((0.55, BLUE), (0.62, RED)):
    dd = np.linspace(1e-4, k, 400)
    Tk = np.array([k - e(b, x) for x in dd])
    ax.plot(dd, Tk, color=c, lw=1.9, zorder=4, gid="T%.2f" % k)
    x = 0.435
    cw = [(x, 0.4)]
    for _ in range(14):
        y = k - e(b, x)
        cw += [(x, y), (y, y)]
        x = y
    ax.plot(*np.array(cw).T, color=c, lw=0.9, zorder=3)
    print(
        "kappa %.2f at beta 0.65: D = %.5f, kappa_g = %.5f, orbit" % (k, D_(b), kg(b)),
        np.round([q[1] for q in cw[1::2]], 5),
    )
ax.set_xlim(0.42, 0.64)
ax.set_ylim(0.42, 0.64)
ax.set_xticks([0.45, 0.5, 0.55, 0.6])
ax.set_yticks([0.45, 0.5, 0.55, 0.6])
ax.set_xlabel(r"$d_j$  [$F/\omega^2$]", labelpad=1)
ax.set_ylabel(r"$d_{j+1}=T_\kappa(d_j)$  [$F/\omega^2$]", labelpad=1)
letter(ax, "d", r"the map $T_\kappa$ at $\beta=0.65$")
print(save(fig, "above"))
