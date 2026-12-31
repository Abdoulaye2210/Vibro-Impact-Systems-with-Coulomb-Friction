"""Figure 2(c): rotation numbers of many dots of each color."""

import numpy as np, aud as A, readfig as R

f = R.Fig("phenomenon.pdf")
p = A.par(0.3, 10.0)
S1 = A.fixed(p, (1.2, 3.1))[0]
sx = R.scale(f, 1, "x")
sy = R.scale(f, 1, "y")
a, b, _ = R.picture(f, 0)
px, py = R.pixel_xy(f, 0, sx, sy, a.shape)
on = a[:, :, 3] > 200
col = a[:, :, :3].astype(int)
rng = np.random.default_rng(3)


def unw(z):
    x, v = z[:, 0], z[:, 1]
    return np.c_[np.where(v > 0, x, 2 * p.r - x), np.abs(v)]


c = unw(S1[None])[0]
for x in ((255, 0, 0), (0, 128, 0), (0, 0, 255), (0, 191, 191), (191, 0, 191), (140, 140, 140)):
    M = on & (np.abs(col - np.array(x)).max(2) == 0)
    iy, ix = np.where(M)
    s = rng.choice(len(ix), 40, replace=False)
    ro = []
    for i in s:
        z = (px[ix[i]], py[iy[i]])
        o, fz = A.strobe(p, z, 4000)
        if fz:
            ro.append(np.nan)
            continue
        r = unw(np.vstack([z, o])) - c
        th = np.unwrap(np.arctan2(r[:, 1], r[:, 0]))
        ro.append(abs(th[-1] - th[0]) / 2 / np.pi / 4000)
    print(x, "rotation numbers of 40 dots:", np.round(np.sort(ro), 4))
