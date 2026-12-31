"""Numbers of Appendix U.9 that no table holds: the alignment index after 15 periods on a grid of 22 x 22 states, and the basin entropy of the whole box of Figure 23."""

import numpy as np, aud as A, time

t0 = time.time()
p = A.par(0.4, 2.0)
z = A.fixed(p, (0.10028, 0.541943))[0]
for name, X, V in (
    ("ends included", z[0] + np.linspace(-0.07, 0.07, 22), z[1] + np.linspace(-0.05, 0.05, 22)),
    (
        "centers of cells",
        z[0] - 0.07 + 0.14 * (np.arange(22) + 0.5) / 22,
        z[1] - 0.05 + 0.1 * (np.arange(22) + 0.5) / 22,
    ),
):
    a, b = np.meshgrid(X, V)
    S = np.c_[a.ravel(), b.ravel()]
    q = A.first_zero_many(p, S, 20000)
    alive = q >= 15
    s = A.sali_many(p, S, 15)
    low = alive & (s < 10**-2.5)
    high = alive & ~low
    print(
        "%s: velocity zero in the first 15 periods %d of %d; index below 10^-2.5: %d, all lose: %s, the last after %.0f periods; others %d, of which %d without velocity zero in 20,000 periods; %.0f s"
        % (
            name,
            (~alive).sum(),
            len(q),
            low.sum(),
            bool((q[low] < 20000).all()),
            q[low].max() if low.any() else -1,
            high.sum(),
            (q[high] >= 20000).sum(),
            time.time() - t0,
        ),
        flush=True,
    )
g = np.load("tmp/aud_fate.npy")
print("fate", g.shape, g.dtype, np.unique(g, return_counts=True))
for shape in ((1000, 1100), (1100, 1000)):
    try:
        G = g.reshape(shape)
    except Exception:
        continue
    n, m = (shape[0] // 5) * 5, (shape[1] // 5) * 5
    G = G[:n, :m]
    P = np.stack([(G == k).reshape(n // 5, 5, m // 5, 5).mean((1, 3)) for k in np.unique(G)])
    S = -np.where(P > 0, P * np.log(np.where(P > 0, P, 1)), 0).sum(0)
    B = S > 0
    print("   boxes of 5 x 5 on", shape, ": S_b %.4f, S_bb %.4f" % (S.mean(), S[B].mean()))
