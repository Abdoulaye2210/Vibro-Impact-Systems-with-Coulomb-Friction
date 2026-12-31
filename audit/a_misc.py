"""Numbers in the text that go with the figures: Sections 8 and 12, Appendix S."""

import numpy as np, aud as A, orb as O, time

pi = np.pi
T = 2 * pi
p = A.par(0.4, 2.0)
t0 = time.time()
S1 = A.fixed(p, O.state(0.4, 2.0, O.sym(0.4, 2.0, 1)))[0]
# angle of the two manifolds at zeta_15 (text with Figure 41)
l, V = [q.real for q in np.linalg.eig(A.tangent(p, S1))]
i = int(np.argmax(np.abs(l)))
lu, eu, ls, es = l[i], V[:, i], l[1 - i], V[:, 1 - i]
D = np.load("../figures/data/homoclinic.npz")
z = D["A1"][15]
b = z.copy()
n = 0
B = [z]
for _ in range(14):
    b, g = A.back_many(p, b[None], 1)
    assert g[0] == 0
    b = b[0]
    B.append(b)
t = eu.copy()
q = B[-1]
print("zeta_15", z, "; 14 periods back at distance %.1e from S1" % np.hypot(*(q - S1)))
t = eu / np.hypot(*eu)
for q in B[:0:-1]:
    t = A.tangent(p, q) @ t
    t /= np.hypot(*t)
F = [z]
for _ in range(12):
    F.append(A.Phi(p, F[-1]))
s = es / np.hypot(*es)
for q in F[-2::-1]:
    s = np.linalg.solve(A.tangent(p, q), s)
    s /= np.hypot(*s)
print("angle between the manifolds at zeta_15: %.2f degrees (text 49.1)" % np.degrees(np.arccos(abs(t @ s))))
O_ = np.vstack([D["A1"], D["A2"][1:]])
d = np.hypot(*(O_ - S1).T)
print("points of the orbit farther than 0.004 from S1: k =", np.where(d > 0.004)[0].tolist())
# share of the states with negative velocity that lose it within one period (text with Figure 40)
tb = np.load("tmp/aud_zero.npz")["tb"].reshape(1100, 1000)
v = -2.2 + 4.4 * (np.arange(1100) + 0.5) / 1100
print(
    "states with negative velocity whose velocity vanishes within one period: %.2f%% (text 94)"
    % (100 * (tb[v < 0] < 1).mean()),
    " edge -%.4f" % (np.sin(np.arccos(0.4)) + 0.4 * (pi - np.arccos(0.4))),
)
# four motions near A: one impact on each wall per period before the first zero
zA = A.fixed(p, (0.10028, 0.541943))[0]
for d in (0, 0.005, 0.012, 0.019):
    n = 99 if d > 0.015 else 800
    E = A.events(p, zA + np.array([0, d]), n * T)
    h = [np.bincount(np.floor(E[E[:, 1] == k, 0] / T).astype(int), minlength=n)[:n] for k in (1, 2)]
    print(
        "d = %.3f: impacts per period on the right wall %s, on the left wall %s"
        % (d, sorted(set(h[0].tolist())), sorted(set(h[1].tolist())))
    )
# display point: swing and center of the final sliding motion of Q2
P = A.par(0.3, 10.0)
E = A.events(P, (0.239, 1.998), 60 * T)
im = E[(E[:, 1] == 1) | (E[:, 1] == 2)]
print(
    "Q2: impacts",
    len(im),
    "last at %.4f T" % (im[-1, 0] / T),
    "; impacts before the first zero",
    int((im[:, 0] < E[(E[:, 1] == 3) | (E[:, 1] == 4), 0][0]).sum()),
    "first zero %.4f T" % (E[(E[:, 1] == 3) | (E[:, 1] == 4), 0][0] / T),
)
w = A.trace(P, (0.239, 1.998), np.linspace(400 * T, 401 * T, 20001))
print(
    "    final motion: swing %.4f (text 1.764), center %.4f (text 2.68)"
    % (np.ptp(w[:, 0]), (w[:, 0].max() + w[:, 0].min()) / 2)
)
print("Q1: first zero in 5,000 periods:", A.first_zero(P, (1.6, 3.4), 5000))
print("%.0f s" % (time.time() - t0), flush=True)
# areas of the islands of the reference point in the state space
zB = A.fixed(p, (0.559163, 1.06697))[0]
for nm, z, w1, w2 in (("A", zA, 0.10, 0.07), ("A'", zB, 0.08, 0.09)):
    n = 360
    X = z[0] - w1 + 2 * w1 * (np.arange(n) + 0.5) / n
    V_ = z[1] - w2 + 2 * w2 * (np.arange(n) + 0.5) / n
    a, b = np.meshgrid(X, V_)
    G = np.c_[a.ravel(), b.ravel()]
    f1 = A.first_zero_many(p, G, 500)
    m = f1 >= 500
    f2 = A.first_zero_many(p, G[m], 20000)
    ar = 4 * w1 * w2 / n**2
    M = m.reshape(n, n)
    print(
        "island of %s: no velocity zero in 500 periods %.5f, in 20,000 periods %.5f; touches the edge of the window: %s; %.0f s"
        % (
            nm,
            m.sum() * ar,
            (f2 >= 20000).sum() * ar,
            bool(M[0].any() or M[-1].any() or M[:, 0].any() or M[:, -1].any()),
            time.time() - t0,
        ),
        flush=True,
    )
# areas in the plane of the impact data
nx, ny = 2000, 1400
ph = -pi + T * (np.arange(nx) + 0.5) / nx
E_ = 3.2 * (np.arange(ny) + 0.5) / ny
a, b = np.meshgrid(ph, E_)
c = T * 3.2 / nx / ny
s, _ = A.wall_many(p, np.c_[a.ravel(), np.sqrt(2 * b.ravel())], 10000)
print(
    "area of the impact states without a zero during n flights:",
    {n: round(float((s >= n).sum() * c), 5) for n in (6, 20, 63, 1000, 10000)},
    " text 0.42, 0.071, 0.015, 0.0093, 0.0090; %.0f s" % (time.time() - t0),
)
N = np.arange(20, 61)
y = np.array([(s >= n).sum() * c for n in N]) - (s >= 1000).sum() * c
print("    rate of the decay between 20 and 60 flights: %.4f (text 0.06)" % -np.polyfit(N, np.log(y), 1)[0])
