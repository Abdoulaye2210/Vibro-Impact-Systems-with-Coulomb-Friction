"""Figure 16: the edge of the island along the ray, on a fine grid; the figure with the edge that its program used."""

import numpy as np, aud as A

q = np.load("../figures/data/edge.npz")
print("edge used by the program of the figure:", float(q["edge"]), "axis", q["u"])
p = A.par(0.4, 2.0)
z = A.fixed(p, (0.10028, 0.541943))[0]
J = A.jac(p, z, h=1e-6)
a, b, c, d = J.ravel()
Q = np.array([[c, (d - a) / 2], [(d - a) / 2, -b]])
Q = Q * np.sign(np.trace(Q))
w, V = np.linalg.eigh(Q)
u = V[:, 0] * np.sign(V[0, 0])
print("axis of the audit", u)
g = np.arange(0.0630, 0.0660, 5e-6)
for N in (4000, 20000, 100000):
    fz = A.first_zero_many(p, z + g[:, None] * u, N) >= N
    e = np.where(np.diff(fz.astype(int)))[0]
    print(
        "zero-free for %6d periods on the ray: from the center to %.5f; then pieces" % (N, g[e[0]]),
        [(round(float(g[e[i] + 1]), 5), round(float(g[e[i + 1]]), 5)) for i in range(1, len(e) - 1, 2)][:12],
    )
ed = float(q["edge"])
for d in (1.012, 1.03, 1.06, 1.10, 1.15):
    print("start at %.3f of the edge: first zero at %.4f T" % (d, A.first_zero(p, z + d * ed * u, 4000)))
s = z + 1.10 * ed * u
print(
    "state of (c):",
    s,
    " first zero with the state rounded to 4, 5, 6 digits:",
    [round(A.first_zero(p, np.round(s, n), 4000), 3) for n in (4, 5, 6)],
)
