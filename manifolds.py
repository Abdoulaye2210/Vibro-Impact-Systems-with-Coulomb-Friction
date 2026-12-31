"""The stable and unstable manifolds of the saddles S1 and S2 at the reference point (Section 14.1, Figure 41).

Points on a fundamental segment of the unstable (stable) eigenline are followed with Phi (with the inverse map); a point is dropped as soon
as its velocity vanishes.  The pieces in the window |x| <= 0.95, 0.25 <= v <= 1.4 are written to data/manifolds.npz.  The program prints
the first crossing of the two manifolds of S1 and a crossing of W^u(S2) and W^s(S1).  Run:  python3 manifolds.py"""

import math
import os

import asym_closed as ac
import numpy as np
import vio
from numba import njit, prange

HERE = os.path.dirname(os.path.abspath(__file__))


@njit(cache=True, parallel=True)
def images(p, Z, n, forward):
    """n images of the points Z under Phi or its inverse; nan after the first velocity zero"""
    T = 2 * math.pi / p[1]
    q = p.copy()
    if not forward:
        q[2] = -p[2]
    out = np.full((n + 1, len(Z), 2), np.nan)
    for i in prange(len(Z)):
        D, c, log = np.zeros((2, 2)), np.zeros(8), np.zeros((0, 4))
        x, v = Z[i, 0], Z[i, 1]
        out[0, i, 0], out[0, i, 1] = x, v
        for k in range(1, n + 1):
            c[:] = 0.0
            c[6] = c[7] = 1e300
            if forward:
                x, v, _ = vio.core(q, 0.0, x, v, T, D, c, log)
            else:
                x, v, _ = vio.core(q, -T, x, -v, 0.0, D, c, log)
                v = -v
            if c[6] < 1e299:
                break
            out[k, i, 0], out[k, i, 1] = x, v
    return out


def saddle(p, beta, kappa, j):
    z = vio.newton(p, ac.state_S(beta, kappa, j))
    _, D, _ = vio.dstrobe(p, z)
    w, V = np.linalg.eig(D)
    u, s = (0, 1) if abs(w[0]) > abs(w[1]) else (1, 0)
    return z, w[u].real, V[:, u].real, V[:, s].real


def segments(z, lam, e, s0, m):
    s = s0 * abs(lam) ** (np.arange(m) / m)
    return [z + sg * s[:, None] * e for sg in (-1, 1)]


def curves(p, Z, n, forward):
    """the images as one curve with nan at the breaks, inside the window"""
    q = images(p, Z, n, forward).reshape(-1, 2)
    q[(abs(q[:, 0]) > 0.95) | (q[:, 1] < 0.25) | (q[:, 1] > 1.4)] = np.nan
    return q


def near(c, target, r=0.03):
    """the part of a curve near a state; the rest becomes nan"""
    q = c.copy()
    q[np.hypot(c[:, 0] - target[0], c[:, 1] - target[1]) > r] = np.nan
    ok = np.isfinite(q[:, 0])
    keep = ok | np.roll(ok, 1)  # one nan after every piece keeps the pieces apart
    return q[keep]


def crossings(a, b, limit=0.004):
    """crossings of two curves given by points (segments shorter than the limit)"""
    from scipy.spatial import cKDTree

    A, B = np.hstack([a[:-1], a[1:]]), np.hstack([b[:-1], b[1:]])
    ok = lambda S: np.isfinite(S).all(1) & (np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1]) < limit)
    A, B = A[ok(A)], B[ok(B)]
    tree = cKDTree(0.5 * (B[:, :2] + B[:, 2:]))
    out = []
    for s, near in zip(A, tree.query_ball_point(0.5 * (A[:, :2] + A[:, 2:]), limit)):
        for j in near:
            t = B[j]
            u, w, d = s[2:] - s[:2], t[2:] - t[:2], t[:2] - s[:2]
            det = u[0] * w[1] - u[1] * w[0]
            if det == 0:
                continue
            al, be = (d[0] * w[1] - d[1] * w[0]) / det, (d[0] * u[1] - d[1] * u[0]) / det
            if 0 <= al < 1 and 0 <= be < 1:
                out.append((*(s[:2] + al * u), abs(det) / (np.hypot(*u) * np.hypot(*w))))
    return out


def main():
    p = vio.par(0.4, 2.0)
    z1, l1, u1, s1 = saddle(p, 0.4, 2.0, 1)
    z2, l2, u2, s2 = saddle(p, 0.4, 2.0, 2)
    print("S1 = (%.9f, %.9f), multiplier %.6f; S2 = (%.9f, %.9f), multiplier %.4f" % (*z1, l1, *z2, l2))
    out = {}
    for name, z, lam, e, s0, m, n, fw in (
        ("Wu_S1", z1, l1, u1, 1e-7, 60_000, 24, True),
        ("Ws_S1", z1, l1, s1, 1e-7, 60_000, 24, False),
        ("Wu_S2", z2, l2, u2, 1e-9, 200_000, 3, True),
        ("Ws_S2", z2, l2, s2, 1e-9, 200_000, 3, False),
    ):
        for k, Z in enumerate(segments(z, lam, e, s0, m)):
            out["%s_%d" % (name, k)] = curves(p, Z, n, fw)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    np.savez_compressed(
        os.path.join(HERE, "data", "manifolds.npz"), **{k: v.astype(np.float32) for k, v in out.items()}
    )
    for k, v in out.items():
        print("   %s: %d points in the window" % (k, np.isfinite(v[:, 0]).sum()))
    # crossings near the state zeta_15 of the homoclinic orbit and near a state of the heteroclinic tangle
    for name, first, second, target in (
        ("manifolds of S1", "Wu_S1", "Ws_S1", (-0.0466363, 0.5052146)),
        ("W^u(S2) and W^s(S1)", "Wu_S2", "Ws_S1", (-0.6312, 0.6809)),
    ):
        found = []
        for i in (0, 1):
            for j in (0, 1):
                u, w = near(out["%s_%d" % (first, i)], target), near(out["%s_%d" % (second, j)], target)
                found += [tuple(q) for q in crossings(u, w)]
        c = np.array(found)
        d = np.hypot(c[:, 0] - target[0], c[:, 1] - target[1])
        i = d.argmin()
        print(
            "%s cross at (%.5f, %.5f), at the distance %.1e from (%.4f, %.4f), with the angle %.3f rad; %d crossings within 0.02 of this state"
            % (name, *c[i, :2], d[i], *target, math.asin(min(1.0, c[i, 2])), (d < 0.02).sum())
        )


if __name__ == "__main__":
    main()
