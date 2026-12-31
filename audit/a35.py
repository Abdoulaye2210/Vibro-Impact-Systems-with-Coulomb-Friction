"""Figure 41: the manifolds again with the audit integrator, from the same starting segments, compared pixel by pixel in both directions; the orbits of (a), (b); the star of (d)."""

import numpy as np, aud as A, readfig as R, orb as O, time
from scipy.spatial import cKDTree

pi = np.pi
T = 2 * pi
p = A.par(0.4, 2.0)
t0 = time.time()
f = R.Fig("manifolds.pdf")
S1 = A.fixed(p, O.state(0.4, 2.0, O.sym(0.4, 2.0, 1)))[0]
S2 = A.fixed(p, O.state(0.4, 2.0, O.sym(0.4, 2.0, 2)))[0]


def eig(z):
    l, V = [q.real for q in np.linalg.eig(A.tangent(p, z))]
    i = int(np.argmax(np.abs(l)))
    a, b = V[:, i], V[:, 1 - i]
    return l[i], a * np.sign(a[0]), l[1 - i], b * np.sign(b[0])


lu, eu, ls, es = eig(S1)
l2, e2, m2, f2 = eig(S2)
q = np.array([[0.36, 0.79], [0.5, 0.9], [0.2, 0.6], [0.34, 0.77], [0.1, 0.545]])
o, fz = A.lock_many(p, q, 3)
ok = fz == 0
b_, g = A.back_many(p, o[ok], 3)
print("three periods forward and back: %d states, error %.1e" % (ok.sum(), np.abs(b_ - q[ok]).max()))


def branch(z, e, lam, s0, n, m, step):
    P = z + (np.sign(s0) * np.geomspace(abs(s0), abs(s0 * lam), n))[:, None] * e
    out = [P]
    for _ in range(m):
        Q, k = step(p, P, 1)
        P = Q[k == 0]
        out.append(P)
        if not len(P):
            break
    return out


U = {s: branch(S1, eu, lu, s * 1e-7, 60000, 24, A.lock_many) for s in (1, -1)}
W = {s: branch(S1, es, 1 / ls, s * 1e-7, 60000, 24, A.back_many) for s in (1, -1)}
U2 = {s: branch(S2, e2, l2, s * 1e-9, 200000, 3, A.lock_many) for s in (1, -1)}
W2 = {s: branch(S2, f2, 1 / m2, s * 1e-9, 200000, 3, A.back_many) for s in (1, -1)}
al = lambda D, hi, sg=(1, -1): np.vstack([np.vstack(D[s][: hi + 1]) for s in sg])
print("points", [len(al(D, 99)) for D in (U, W, U2, W2)], "%.0f s" % (time.time() - t0))
sets = {
    "a": (("red", al(U, 17)), ("blue", al(W, 17))),
    "b": (("red", al(U, 15, (-1,))), ("blue", al(W, 15, (-1,)))),
    "c": (("red", al(U, 24)), ("blue", al(W, 24))),
    "d": (("red", al(U2, 3)), ("blue", al(W2, 3)), ("green", al(W, 24))),
}
C = {"red": (255, 0, 0), "blue": (0, 0, 255), "green": (0, 128, 0)}
for k, nm in enumerate("abcd"):
    a = f.axes[k]
    sx = R.scale(f, k, "x")
    sy = R.scale(f, k, "y")
    i = [
        i
        for i in range(len(f.images))
        if a[0] - 4 < (f.images[i]["bbox"][0] + f.images[i]["bbox"][2]) / 2 < a[1] + 4
        and a[2] - 4 < (f.images[i]["bbox"][1] + f.images[i]["bbox"][3]) / 2 < a[3] + 4
    ][0]
    im, _, _ = R.picture(f, i)
    px, py = R.pixel_xy(f, i, sx, sy, im.shape)
    c = im[:, :, :3].astype(int)
    on = im[:, :, 3] > 200
    w = np.array([px[1] - px[0], abs(py[1] - py[0])])
    any_ = np.where(on)
    anyT = cKDTree(np.c_[px[any_[1]], py[any_[0]]] / w)
    for cn, P in sets[nm]:
        iy, ix = np.where(on & (np.abs(c - np.array(C[cn])).max(2) < 10))
        D = np.c_[px[ix], py[iy]] / w
        x0, x1 = sorted((float(sx(a[0])), float(sx(a[1]))))
        y0, y1 = sorted((float(sy(a[2])), float(sy(a[3]))))
        Q = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)]
        d1 = cKDTree(Q / w).query(D)[0]
        d2 = anyT.query(Q / w)[0]
        print(
            "(%s) %-5s %6d pixels: within 5 pixels of the recomputed manifold %.3f%%, farthest %.1f; %d recomputed points in the frame, farthest from a drawn pixel %.1f (pixel %.5f)"
            % (nm, cn, len(D), 100 * (d1 < 5).mean(), d1.max(), len(Q), d2.max(), w[0])
        )
# orbits of (a)
sx = R.scale(f, 0, "x")
sy = R.scale(f, 0, "y")
for sg, cn in ((9e-6, "green"), (-9e-6, "#bf00bf")):
    y = S1 + 0.085 * es + sg * eu
    o, fz = A.strobe(p, y, 60)
    n = int(fz) if fz else 60
    o = np.vstack([y, o[:n]])
    print("(a) %s orbit, first zero in period %s; distances to S1:" % (cn, fz), np.round(np.hypot(*(o - S1).T), 3))
    m = [q for q in f.paths if q["stroke"] == cn and q["fill"] == "white"]
    M = np.array([[float(sx(R.center(q)[0])), float(sy(R.center(q)[1]))] for q in m])
    d = cKDTree(o[:19]).query(M)[0]
    print(
        "    circles %d, off the orbit by at most %.5f; which states are drawn" % (len(M), d.max()),
        sorted(set(cKDTree(o[:19]).query(M)[1].tolist())),
    )
    print(
        "    in the frame, in the order of time:",
        [(j, round(float(q[0]), 4), round(float(q[1]), 4)) for j, q in enumerate(o[:19]) if abs(q - S1).max() < 0.11],
    )
# the star of (d): a point of W^u(S2) and of W^s(S1)?
sX = R.scale(f, 3, "x")
sY = R.scale(f, 3, "y")
st = np.array([-0.6312, 0.6809])
s = [q for q in f.paths if q["stroke"] == "black" and q["fill"] == "white" and R.inside(f, 3, q, 3)]
print(
    "(d) star drawn at",
    [
        (
            round(float(sX((q["rect"].x0 + q["rect"].x1) / 2)), 4),
            round(float(sY((q["rect"].y0 + q["rect"].y1) / 2)), 4),
        )
        for q in s
    ],
    "caption",
    st,
)
for a_, A_, b_n, B_ in (("W^u(S2)", al(U2, 3), "W^s(S1)", al(W, 24)), ("W^u(S1)", al(U, 24), "W^s(S2)", al(W2, 3))):
    print(
        "    distance of the star to %s %.5f, to %s %.5f"
        % (a_, cKDTree(A_).query(st)[0], b_n, cKDTree(B_).query(st)[0])
    )
np.savez("tmp/aud_man.npz", U=al(U, 24), W=al(W, 24), U2=al(U2, 3), W2=al(W2, 3))
print("%.0f s" % (time.time() - t0))
