"""Figure 30: the basins in the window of the island of A when the walls lose a small fraction of the speed."""

import numpy as np, aud as A, readfig as R, orb as O, time

src = open("a19_22.py").read()
exec(src[src.index("pi=np.pi; T=2*pi") : src.index("p=A.par(.4,2.); print('--- Figure 23')")])
f = R.Fig("weak.pdf")
print(
    "frames",
    [tuple(round(float(v), 1) for v in a) for a in f.axes],
    "pictures",
    [(i["width"], i["height"], [round(v) for v in i["bbox"]]) for i in f.images],
)
pal = {
    "blue": (0, 0, 255),
    "green": (0, 128, 0),
    "red": (255, 0, 0),
    "magenta": (191, 0, 191),
    "olive": (191, 191, 0),
    "teal": (0, 191, 191),
    "black": (0, 0, 0),
}
order = sorted(range(2), key=lambda j: f.axes[j][2])
w = (0.005, 0.205, 0.497, 0.607)
zA = A.fixed(A.par(0.4, 2.0), (0.10028, 0.541943))[0]
for j, q, n1, n2, N in ((order[0], 1e-3, 330, 330, 5000), (order[1], 2e-4, 240, 240, 20000)):
    t0 = time.time()
    p = A.par(0.4, 2.0, er=1 - q)
    z = grid(w[0], w[1], n1, w[2], w[3], n2)
    o, fz = A.lock_many(p, z, N)
    live = np.where(fz == 0)[0]
    lab = np.zeros(len(z), int)
    Z = o[live]
    D = np.full((len(Z), 61), 9.0)
    W = Z
    a1, _ = A.fixed(p, zA)
    a2, _ = A.fixed(p, A.fixed(A.par(0.4, 2.0), (0.559163, 1.06697))[0])
    per = np.zeros(len(Z), int)
    tol = 2.5e-4
    for m in range(1, 61):
        W, g = A.lock_many(p, W, 1)
        d = np.hypot(*(W - Z).T)
        D[:, m] = d
    for m in range(1, 61):
        per[(per == 0) & (D[:, m] < tol)] = m
    far = np.where(per == 1, np.where(np.hypot(*(Z - a1).T) < np.hypot(*(Z - a2).T), 1, -1), per)
    vals, cn = np.unique(far, return_counts=True)
    print(
        "loss %g: velocity zero %d of %d; others by period of the end (1: A, -1: A'): %s; no period up to 60: %d; %.0f s"
        % (q, (fz != 0).sum(), len(z), dict(zip(vals.tolist(), cn.tolist())), (per == 0).sum(), time.time() - t0)
    )
    cl = np.zeros(len(z), int)
    cl[live] = np.where(per == 0, 99, far)
    cl = cl.reshape(n2, n1)
    np.save("tmp/aud_weak_%d.npy" % n1, cl)
    sx = R.scale(f, order[1], "x")
    sy = R.scale(f, j, "y")
    i = [
        m
        for m in range(len(f.images))
        if f.images[m]["bbox"][1] > f.axes[j][2] - 3 and f.images[m]["bbox"][3] < f.axes[j][3] + 3
    ]
    i = max(i, key=lambda m: f.images[m]["width"] * f.images[m]["height"])
    im, ix, iy = look(f, i, sx, sy, w[0], w[1], n1, w[2], w[3], n2)
    c = im[:, :, :3].astype(int)
    white = (im[:, :, 3] < 128) | (c.min(2) > 240)
    C_ = np.full(white.shape, -9)
    C_[white] = 0
    for nm, v in pal.items():
        C_[(~white) & (np.abs(c - np.array(v)).max(2) < 30)] = {
            "blue": 1,
            "green": -1,
            "red": 7,
            "magenta": 11,
            "olive": 44,
            "teal": 55,
            "black": -7,
        }[nm]
    G = cl[np.ix_(iy, ix)]
    m = (C_ != -7) & (C_ != -9)
    print(
        "    picture %s: colors agree with the recomputed ends on %.3f%% of the %d pixels off the black curve; pixels by color"
        % (C_.shape, 100 * (C_ == G)[m].mean(), m.sum()),
        {int(k): int(v) for k, v in zip(*np.unique(C_, return_counts=True))},
    )
    bad = m & (C_ != G)
    print(
        "    where they differ: (drawn, recomputed) counts",
        {
            (int(a_), int(b_)): int(((C_ == a_) & (G == b_) & bad).sum())
            for a_ in np.unique(C_[bad])
            for b_ in np.unique(G[bad])
            if ((C_ == a_) & (G == b_) & bad).any()
        },
    )
    print(
        "    circle",
        [
            (round(float(sx(R.center(q_)[0])), 4), round(float(sy(R.center(q_)[1])), 4))
            for q_ in R.marks(f, j, "black", "white")
        ],
        "multipliers of A: modulus %.6f, (1-q)^2 = %.6f" % (np.abs(np.linalg.eigvals(A.jac(p, a1)))[0], (1 - q) ** 2),
    )
