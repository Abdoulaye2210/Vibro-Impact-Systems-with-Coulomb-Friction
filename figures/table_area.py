"""Table 7: area of the set of states near S1 without velocity zero during 3000 iterations of the reduced map, divided by the area (9.6)."""

from common import *
import theory as th, fast

KK = [8, 12, 16, 20, 30, 50, 80, 130, 200]
BB = [0.1, 0.3, 0.5]


def grid(b, k, n=400, N=3000):
    """count on an n x n grid of the plane (phase, energy) in a box around the pendulum well"""
    p1, W1 = th.S1(b, k)
    p2, _ = th.S2(b, k)
    I_, pt = th.Iwell(np.pi * b / 2)
    ft = np.pi - pt
    V_ = lambda f: -2 * np.cos(f) - np.pi * b * f
    P = np.sqrt(2 * (V_(p2) - V_(p1))) / np.pi
    a, c = ft - 0.12 * (p2 - ft), p2 + 0.12 * (p2 - ft)
    lo, hi = k / np.pi - 1.3 * np.sqrt(k) * P - 0.8, k / np.pi + 1.3 * np.sqrt(k) * P + 0.8
    lo = max(lo, 0.02)
    E0, E1 = lo**2 / 2, hi**2 / 2
    X = a + (c - a) * (np.arange(n) + 0.5) / n
    E = E0 + (E1 - E0) * (np.arange(n) + 0.5) / n
    XX, EE = np.meshgrid(X, E)
    s = fast.survive(b, k, np.column_stack([XX.ravel(), np.sqrt(2 * EE.ravel())]), N)[0] == N
    M = s.reshape(n, n)
    touch = M[0].any() or M[-1].any() or M[:, 0].any() or M[:, -1].any()
    return M.mean() * (c - a) * (E1 - E0), touch


def rays(b, k, n=720, N=3000):
    """outermost zero-free point on rays from S1 (bisection next to the edge of the pendulum well), for wide gaps, where the boundary is sharp;
    the first ray points to S2, the corner of the island"""
    p1, W1 = th.S1(b, k)
    p2, _ = th.S2(b, k)
    V_ = lambda f: -2 * np.cos(f) - np.pi * b * f
    an = 2 * np.pi * np.arange(n) / n
    sq = np.sqrt(k)

    # directions in the scaled plane (phi, P), where the well has size of order one
    def pt(r, t):
        f = p1 + r * np.cos(t)
        return f, k / np.pi + 2 / np.pi * np.cos(f) - sq * r * np.sin(t)

    H = lambda r, t: 0.5 * np.pi**2 * (r * np.sin(t)) ** 2 + V_(p1 + r * np.cos(t)) - V_(p2)
    r0 = np.empty(n)
    for i, t in enumerate(an):
        g = np.linspace(1e-3, 7, 4000)
        v = H(g, t)
        j = np.where(v > 0)[0][0] if (v > 0).any() else len(g) - 1
        r0[i] = min(g[j], abs((p2 - p1) / np.cos(t)) if np.cos(t) > 0 else 9)
    lo, hi = 0.80 * r0, 1.12 * r0
    ok = lambda r: fast.survive(b, k, np.column_stack(pt(r, an)), N)[0] == N
    a, c = ok(lo), ok(hi)
    if not a.all() or c.any():
        print("   bracket not valid for", (~a).sum(), c.sum(), "rays")
    for _ in range(24):
        m = 0.5 * (lo + hi)
        q = ok(m)
        lo, hi = np.where(q, m, lo), np.where(q, hi, m)
    f, W_ = pt(lo, an)
    E = W_**2 / 2
    return 0.5 * abs(np.sum(f * np.roll(E, -1) - E * np.roll(f, -1)))


if __name__ == "__main__":
    R = np.zeros((len(KK), 3))
    R2 = np.zeros_like(R)
    for i, k in enumerate(KK):
        for j, b in enumerate(BB):
            A0 = th.area(b, k)
            if k <= 50:
                a, t = grid(b, k)
                R[i, j] = a / A0
                a2, t2 = grid(b, k, n=283)
                R2[i, j] = a2 / A0
                print(
                    "kappa %4d beta %.1f grid 400: %.4f   grid 283: %.4f   set touches the box: %s"
                    % (k, b, R[i, j], R2[i, j], t),
                    flush=True,
                )
            else:
                R[i, j] = rays(b, k) / A0
                R2[i, j] = rays(b, k, n=360) / A0
                print("kappa %4d beta %.1f rays 720: %.5f   rays 360: %.5f" % (k, b, R[i, j], R2[i, j]), flush=True)
    np.savez(DATA + "/table_area.npz", K=np.array(KK, float), B=np.array(BB), R=R, R2=R2)
