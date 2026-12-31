"""Figure 2: which color is the chain of five islands; where the motion of (b) hits the walls after its first zero."""

import numpy as np, aud as A, readfig as R

f = R.Fig("phenomenon.pdf")
p = A.par(0.3, 10.0)
T = A.T
S1 = A.fixed(p, (1.2, 3.1))[0]
sx = R.scale(f, 1, "x")
sy = R.scale(f, 1, "y")
E = A.events(p, (0.239, 1.998), 12 * T)
print("events of (b):")
print(
    "\n".join(
        "  %.4f T %-8s x=%.4f v=%.4f" % (e[0] / T, A.KIND[int(e[1])], e[2], e[3]) for e in E if 3.0 < e[0] / T < 9
    )
)
a, b, _ = R.picture(f, 0)
px, py = R.pixel_xy(f, 0, sx, sy, a.shape)
on = a[:, :, 3] > 200
col = a[:, :, :3].astype(int)


def unw(
    z,
):  # the reduced picture: angle around S1 in coordinates in which the two pieces at the right wall are joined
    x, v = z[:, 0], z[:, 1]
    q = np.where(v > 0, x, 2 * p.r - x)
    return np.c_[q, np.abs(v)]


for x in ((255, 0, 0), (0, 128, 0), (0, 0, 255), (0, 191, 191), (191, 0, 191)):
    M = on & (np.abs(col - np.array(x)).max(2) == 0)
    iy, ix = np.where(M)
    z = np.array([px[ix[len(ix) // 2]], py[iy[len(iy) // 2]]])
    o, _ = A.strobe(p, z, 20000)
    u = unw(np.vstack([z, o]))
    c = unw(S1[None])[0]
    r = u - c
    th = np.unwrap(np.arctan2(r[:, 1], r[:, 0]))
    rot = abs(th[-1] - th[0]) / 2 / np.pi / 20000
    k = u[::5]
    spread = np.ptp(k, 0)
    full = np.ptp(u, 0)
    print(
        x,
        "one state (%.3f, %.3f)" % tuple(z),
        "rotation number %.6f" % rot,
        " extent of every fifth state / extent of all: %.2f, %.2f" % tuple(spread / full),
        "speed range %.2f..%.2f" % (u[:, 1].min(), u[:, 1].max()),
    )
