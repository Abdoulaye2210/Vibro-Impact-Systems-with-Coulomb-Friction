"""The island of A at the reference point: orbits of the stroboscopic map, their rotation numbers, and a motion that leaves."""

from common import *
import theory as th, curves as cu

b, k = 0.4, 2.0
z = th.zA(b, k)
_, _, J = vio.flow(b, k, z, jac=True)
Bm, t0 = cu.norm_frame(J)
g = t0 / T
w, V = np.linalg.eigh(Bm @ Bm.T)
u = V[:, 1]
u = u * np.sign(u[0])
print("long axis of the linear ellipses:", u, " axis ratio %.3f" % np.sqrt(w[1] / w[0]))


def last(N=20000):
    r = np.linspace(0.05, 0.09, 81)
    s = [len(vio.strobe(b, k, z + q * u, N)[0]) for q in r]
    i = max(j for j in range(81) if s[j] == N)
    lo, hi = r[i], r[i] + 5e-4
    for _ in range(14):
        m = 0.5 * (lo + hi)
        if len(vio.strobe(b, k, z + m * u, N)[0]) == N:
            lo = m
        else:
            hi = m
    return lo


edge = last()
print("edge of the island along this axis:", edge)
fr = [0.06, 0.13, 0.21, 0.29, 0.37, 0.45, 0.52, 0.598, 0.622, 0.635, 0.68, 0.74, 0.80, 0.86, 0.91, 0.955, 0.985]
orb = [vio.strobe(b, k, z + q * edge * u, 4000)[0] for q in fr]
out = []
for q in (1.012, 1.03, 1.06, 1.10, 1.15):
    o, tz = vio.strobe(b, k, z + q * edge * u, 4000)
    out.append(o)
    print("start at %.3f of the edge: first zero of the velocity at t/T = %.3f" % (q, tz / T))
th0 = np.array([z[0], z[1]])
fr2 = np.linspace(0.02, 0.995, 60)
rn = []
for q in fr2:
    o, _ = vio.strobe(b, k, z + q * edge * u, 20000)
    rn.append(abs(cu.rot_number(np.vstack([z + q * edge * u, o]), z, Bm, g)))
rn = np.array(rn)
print(
    "rotation number: near A %.8f (closed form %.8f), at %.3f of the edge %.6f; orbits locked at 2/7:"
    % (rn[0], abs(g), fr2[-1], rn[-1]),
    fr2[np.abs(rn - 2 / 7) < 1e-9],
)
LEGEND = [
    (
        "(a)",
        [
            points("orbits in the island", *shades(4)),
            points("island chain", RED, RED, RED),
            points("orbits that leave", GRAY, GRAY, GRAY),
            locked("A"),
        ],
    ),
    (
        "(b)",
        [
            mark("o", "rotation numbers of 60 orbits", WHITE, BLUE, ms=4.2, mew=1.1),
            line(RED, "2/7, the island chain", lw=1.4),
        ],
    ),
    ("(c)", [line(BLUE, "before the first velocity zero"), line(RED, "after it"), REVERSALS, RESTS, wall_line()]),
]
fig = figure(5.25, LEGEND)
ax = box(fig, 0.58, 2.55, 4.35, 2.48)
ax.set_xlim(0.015, 0.195)
ax.set_ylim(0.503, 0.615)
rot = [abs(cu.rot_number(np.vstack([z + q * edge * u, o]), z, Bm, g)) for q, o in zip(fr, orb)]
chain = [abs(r - 2 / 7) < 1e-6 for r in rot]
print("drawn orbits in the chain 2/7:", [q for q, c in zip(fr, chain) if c])
for o in out:
    dots(ax, o, GRAY, ms=2.2, gid="leave")
for q, o, c, s_ in zip(fr, orb, chain, shades(len(fr))):
    dots(ax, o, RED if c else s_, ms=2.4 if c else 1.9, gid="chain" if c else "orbits")
fixed(ax, "A", z)
ax.set_xticks(np.arange(0.02, 0.19, 0.02))
ax.set_yticks(np.arange(0.52, 0.61, 0.02))
ax.set_xlabel(POS, labelpad=1)
ax.set_ylabel(VEL, labelpad=2)
letter(ax, "a", "orbits of the stroboscopic map around $A$")
O = np.vstack([o for o, c in zip(orb, chain) if c])
G = np.vstack(out)
E = orb[-1]
label(ax, "$A$", "A", z, (0.1245, 0.5115))
label(
    ax,
    "chain of seven islands\nwith rotation number 2/7",
    "chain",
    [near(ax, *O.T, (0.127, 0.566)), near(ax, *O.T, (0.061, 0.532))],
    (0.066, 0.581),
)
label(ax, "orbits that leave", "leave", near(ax, *G.T, (0.1665, 0.5965)), (0.132, 0.6075))
label(ax, "last closed\ncurves", "orbits", near(ax, *E.T, (0.152, 0.549)), (0.172, 0.534))
ax = box(fig, 0.58, 0.46, 1.84, 1.58)
ax.set_xlim(0, 1.02)
ax.set_ylim(0.2745, 0.2882)
ax.axhline(2 / 7, color=RED, lw=1.4, zorder=1, gid="chain")
ax.plot(fr2, rn, "o", mfc=WHITE, mec=BLUE, ms=3.6, mew=1.0, zorder=4, gid="rotation")
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_yticks([0.276, 0.280, 0.284, 0.288])
ax.set_xlabel(r"distance $d/d_{\max}$ from $A$", labelpad=1)
ax.set_ylabel(r"$\theta/2\pi$  [turns per period]", labelpad=1)
letter(ax, "b", "rotation number")
label(ax, "2/7", "chain", (0.20, 2 / 7), (0.135, 0.2836))
label(ax, "island chain", "rotation", near(ax, fr2, rn, (0.615, 2 / 7)), (0.36, 0.2806))
zz = np.round(z + 1.10 * edge * u, 6)
print("panel (c) starts from", zz)
_, tz = vio.strobe(b, k, zz, 400)
n0 = max(0, int(tz / T) - 3)
ts, xs, vs, ev = motion(b, k, 1.0, zz, (n0 + 7) * T, n=16000)
ax = box(fig, 3.09, 0.46, 1.84, 1.58)
ax.set_xlim(n0, n0 + 7)
ax.set_ylim(-1.36, 1.36)
walls(ax, -1, 1)
i = ts <= tz
ax.plot(ts[i] / T, xs[i], color=BLUE, lw=1.6, gid="before")
ax.plot(ts[~i] / T, xs[~i], color=RED, lw=1.6, gid="after")
draw_rests(ax, ev, (n0 + 7) * T, unit=T)
e3 = ev[(ev[:, 0] == 3)]
ax.plot(e3[:, 1] / T, e3[:, 2], "o", mfc=TEXT, mec=TEXT, mew=0, ms=4.6, zorder=6, gid="reversals")
ax.set_yticks([-1, 0, 1])
ax.set_xlabel(TIME, labelpad=1)
ax.set_ylabel(POS, labelpad=0)
letter(ax, "c", "a motion that leaves")
print(
    "panel (c): first zero at t/T = %.4f; rests" % (tz / T),
    [(round(r[0] / T, 3), round(r[1] / T, 3)) for r in rests(ev, (n0 + 7) * T)],
    " reversals",
    np.round(e3[:, 1] / T, 3),
)
np.savez(DATA + "/edge.npz", edge=edge, u=u)
print(save(fig, "island"))
