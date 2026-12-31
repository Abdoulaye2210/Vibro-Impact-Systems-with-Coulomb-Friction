"""The stick attractor at the reference point: motion, stroboscopic plane, stick map with the orbit of period five, density of the rests."""

from common import *
import theory as th
from scipy.optimize import brentq

b, k = 0.4, 2.0
G = lambda s: vio.stick(b, k, s)
I0, I1 = -0.7640, -0.4379
ps = brentq(lambda s: G(s) - s, -0.70, -0.66, xtol=1e-15)
h = 1e-6
print("fixed point of Gamma %.12f, slope %.6f" % (ps, (G(ps + h) - G(ps - h)) / (2 * h)))


def G5(s):
    for _ in range(5):
        s = G(s)
    return s


p5 = brentq(lambda s: G5(s) - s, -0.7559 - 2e-4, -0.7559 + 2e-4, xtol=1e-15)
orb = [p5]
for _ in range(5):
    orb.append(G(orb[-1]))
print("orbit of period five:", np.round(orb, 9))
s = np.linspace(-0.80, -0.40, 2001)
g = np.array([G(q) for q in s])
i = np.argmin(g)
print(
    "minimum of Gamma %.7f at %.5f; Gamma(I) in [%.6f, %.6f]"
    % (g[i], s[i], g[(s >= I0) & (s <= I1)].min(), g[(s >= I0) & (s <= I1)].max())
)
info = np.array([vio.stick(b, k, q, info=True)[1] for q in np.linspace(I0, I1, 400)])
print(
    "events between release and rest on I: right impacts",
    set(info[:, 0]),
    "left",
    set(info[:, 1]),
    "reversals",
    set(info[:, 2]),
    "rest begins at",
    info[:, 3].min(),
    info[:, 3].max(),
)
o = vio.stick_orbit(b, k, 0.3, 1000, 1000000)
print("rest positions over 10^6 rests: from %.6f to %.6f" % (o.min(), o.max()))
d = np.abs((np.array([G(q + 1e-7) for q in o[:200000]]) - np.array([G(q - 1e-7) for q in o[:200000]])) / 2e-7)
print("mean of log|Gamma'| over 200000 rests: %.4f" % np.log(d).mean())
att, _ = vio.strobe(b, k, (1.0, 0.0), 31000, stop=False)
att = att[1000:]
LEGEND = [
    ("(a)", [line(RED, "motion on the attractor"), RESTS, wall_line()]),
    (
        "(b)",
        [
            points("stick attractor", RED, RED, RED),
            line(ORANGE, "sliding family", lw=3.4),
            locked("S1"),
            locked("S2"),
            locked("A"),
            locked("A'"),
        ],
    ),
    (
        "(c)",
        [
            line(RED, r"$\Gamma$", lw=2.4),
            line(GRAY, r"$I\times I$", lw=1.2),
            line(BLUE, "orbit of period 5", lw=1.3),
            mark("o", "$p_*$", TEXT, TEXT, ms=4.8, mew=0),
            line(LIGHT, "diagonal", lw=1.1),
        ],
    ),
    ("(d)", [line(RED, "density of the rest positions, $10^6$ rests", lw=1.3)]),
]
fig = figure(5.50, LEGEND)
ax = box(fig, 0.48, 4.22, 4.45, 1.06)
z = att[500]
ts, xs, vs, ev = motion(b, k, 1.0, z, 7 * T, n=8000)
ax.set_xlim(0, 7)
ax.set_ylim(-1.40, 1.40)
walls(ax, -1, 1)
ax.plot(ts / T, xs, color=RED, lw=1.6, gid="motion")
draw_rests(ax, ev, 7 * T, unit=T)
r = rests(ev, 7 * T)
print("rests in panel (a) at t/T =", [(round(q[0] / T, 3), round(q[1] / T, 3)) for q in r])
ax.set_yticks([-1, 0, 1])
ax.set_xticks(range(8))
ax.set_xlabel(TIME, labelpad=0)
ax.set_ylabel(POS, labelpad=2, fontsize=9.4)
letter(ax, "a", "a rest in the gap after every three half periods")
label(ax, "rest", "rests", (0.5 * (r[0][0] + r[0][1]) / T, r[0][2]), (0.86, 0.45), gap=2.0)
label(ax, "rest", "rests", (0.5 * (r[1][0] + r[1][1]) / T, r[1][2]), (2.28, -0.42), gap=2.0)
ax = box(fig, 0.48, 0.46, 2.06, 3.14)
ax.set_xlim(-1.10, 1.10)
ax.set_ylim(-1.25, 1.45)
walls(ax, -1, 1, vertical=True)
ax.axhline(0, color=LIGHT, lw=0.6)
dots(ax, att, RED, ms=3.4, gid="attractor")
vs_ = th.vslide(b)
sh = th.slide_shift(b)
c = 1 - th.C(b)
ax.plot([sh - c, sh + c], [vs_] * 2, color=ORANGE, lw=3.6, solid_capstyle="butt", gid="sliding")
for nm, q, at in (
    ("S1", th.zS1(b, k), (0.13, 0.0)),
    ("S2", th.zS2(b, k), (0.0, 0.115)),
    ("A", th.zA(b, k), (0.12, 0.0)),
    ("A'", th.zAp(b, k), (0.14, 0.0)),
):
    fixed(ax, nm, q)
    tag(ax, q[0] + at[0], q[1] + at[1], NAME[nm])
q = att[(att[:, 1] > 0.6) & (att[:, 0] < 0.5)]
r_ = att[att[:, 1] < 0]
m = att[(att[:, 1] > 0) & (att[:, 1] < 0.6)]
label(
    ax, "stick\nattractor", "attractor", [near(ax, *q.T, (-0.22, 1.0)), near(ax, *m.T, (-0.42, 0.45))], (-0.68, 0.88)
)
label(ax, "stick attractor", "attractor", near(ax, *r_.T, (0.715, -0.78)), (0.05, -0.80))
label(ax, "sliding family", "sliding", (-0.66, vs_), (-0.42, -0.28), gap=2.0)
ax.set_xticks([-1, -0.5, 0, 0.5, 1])
ax.set_xticklabels(["$-1$", "$-0.5$", "0", "0.5", "1"])
ax.set_yticks([-1, -0.5, 0, 0.5, 1])
ax.set_yticklabels(["$-1$", "$-0.5$", "0", "0.5", "1"])
ax.set_xlabel(POS, labelpad=1)
ax.set_ylabel(VEL, labelpad=0)
letter(ax, "b", "states at the times $kT$")
ax = box(fig, 3.04, 1.80, 1.80, 1.80)
ax.set_xlim(-0.8, -0.4)
ax.set_ylim(-0.8, -0.4)
ax.plot([-0.8, -0.4], [-0.8, -0.4], color=LIGHT, lw=1.1, gid="diagonal")
ax.plot([I0, I1, I1, I0, I0], [I0, I0, I1, I1, I0], color=GRAY, lw=1.2, gid="interval")
cw = []
for q0, q1 in zip(orb[:-1], orb[1:]):
    cw += [(q0, q0), (q0, q1), (q1, q1)]
ax.plot(*np.array(cw).T, color=BLUE, lw=1.3, gid="period 5")
ax.plot(s, g, color=RED, lw=2.4, gid="map")
ax.plot(ps, ps, "o", mfc=TEXT, mec=TEXT, mew=0, ms=5.0, zorder=9, gid="fixed point")
tk = ["$-0.8$", "$-0.7$", "$-0.6$", "$-0.5$", "$-0.4$"]
ax.set_xticks([-0.8, -0.7, -0.6, -0.5, -0.4])
ax.set_xticklabels([])
ax.set_yticks([-0.8, -0.7, -0.6, -0.5, -0.4])
ax.set_yticklabels(tk)
ax.set_ylabel(r"$\Gamma(s)$  [$F/\omega^2$]", labelpad=0)
letter(ax, "c", r"stick map $\Gamma$")
label(ax, r"$\Gamma$", "map", near(ax, s, g, (-0.445, -0.655)), (-0.468, -0.598))
label(ax, "orbit of\nperiod 5", "period 5", (-0.585, orb[1]), (-0.617, -0.528))
label(ax, "$p_*$", "fixed point", (ps, ps), (-0.7285, -0.664), gap=2.6)
ax = box(fig, 3.04, 0.46, 1.80, 0.96)
H, E = np.histogram(o, bins=200, range=(-0.8, -0.4), density=True)
ax.set_xlim(-0.8, -0.4)
ax.set_ylim(0, 30)
ax.stairs(H, E, fill=True, color=PALE_RED, lw=0)
ax.stairs(H, E, color=RED, lw=1.2, gid="density")
ax.set_yticks([0, 10, 20, 30])
ax.set_xticks([-0.8, -0.7, -0.6, -0.5, -0.4])
ax.set_xticklabels(tk)
ax.set_xlabel(r"rest position $s$  [$F/\omega^2$]", labelpad=1)
ax.set_ylabel(r"$\rho(s)$  [$\omega^2/F$]", labelpad=6, fontsize=9.2)
letter(ax, "d", "where the particle rests")
print("largest value of the histogram %.2f" % H.max())
print(save(fig, "stick"))
