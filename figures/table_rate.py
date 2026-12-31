"""Rate of the area law (Section 10): the area inside the loop of the unstable manifold of S2 in the canonical impact coordinates (phi, E).
For wide gaps the splitting of the loop is exponentially small in kappa^(1/2), so that this is the area of the island up to rounding.
The points of a fundamental segment of the unstable manifold are followed around the well until they come back to S2; the area is that of
the polygon through all these points and S2."""

from common import *
import theory as th, fast


def step(b, k, P):
    s, l = fast.survive(b, k, P, 1)
    assert (s == 1).all()
    return l


def loop(b, k, M=4000, s0=1e-8):
    z = np.array(th.S2(b, k)[:2], float)
    J = np.empty((2, 2))
    for i in range(2):
        h = np.zeros(2)
        h[i] = 1e-5
        J[:, i] = (step(b, k, (z + h)[None])[0] - step(b, k, (z - h)[None])[0]) / 2e-5
    lam, U = np.linalg.eig(J)
    i = int(np.argmax(np.abs(lam)))
    lam_u = float(lam[i].real)
    u = U[:, i].real
    u = u * np.sign(-u[0])  # toward smaller phases: into the well
    s = s0 * lam_u ** (np.arange(M) / M)
    P = z + s[:, None] * u
    C = [P]
    best = None
    for n in range(100000):
        P = step(b, k, P)
        C.append(P)
        d = np.hypot(P[:, 0] - z[0], P[:, 1] - z[1])
        if n > 5 and P[0, 0] > z[0] - 1.0 and C[-2][0, 0] < P[0, 0] and d.min() < 2e-6:
            break
        if P[:, 0].max() > z[0] + 0.5:
            break
    Q = np.vstack(C)
    d = np.hypot(Q[:, 0] - z[0], Q[:, 1] - z[1])
    half = len(Q) // 2
    j = half + int(np.argmin(d[half:]))
    Q = np.vstack([z, Q[: j + 1]])
    x, E = Q[:, 0], 0.5 * Q[:, 1] ** 2
    return abs(0.5 * np.sum(x * np.roll(E, -1) - np.roll(x, -1) * E)), d[j], lam_u, len(Q)


if __name__ == "__main__":
    for b in (0.1, 0.3, 0.5):
        for k in (80.0, 130.0, 200.0, 320.0, 500.0, 1000.0, 2000.0):
            r = [loop(b, k, M) for M in (1000, 2000)]
            q = [x[0] / th.area(b, k) for x in r]
            e = q[1] + (q[1] - q[0]) / 3
            print(
                "beta %.1f kappa %5g: ratio %.8f (1000 points per step %.8f, extrapolated %.8f), kappa (ratio - 1) = %.5f; return to S2 within %.1e, multiplier %.4f"
                % (b, k, q[1], q[0], e, k * (e - 1), r[1][1], r[1][2]),
                flush=True,
            )
