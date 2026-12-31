"""Construction of the chain of parallelograms N_1, ..., N_n along a homoclinic orbit of S1 (choices only, no part of a proof).

The orbit of the point S1 + eps*s_*e_u is computed with the midpoints of 200-bit balls, so that it is the same on every machine, and the
centers, tangents and widths are rounded to double precision.  Run without arguments the program writes hom_chain.npz for the reference
point: P = (e_u e_s), s_*, the centers of N_1, ..., N_12 and their matrices, whose columns are l_j t_j and d_j n_j."""

import math
import os

import numpy as np
from cap_homoclinic import Region, cover, start_region
from vmap import ZERO, Failure, System, approx_fixed, arb, evaluate, symmetric_state

HERE = os.path.dirname(os.path.abspath(__file__))
RHO = 1e-3


def eigenvectors(D):
    """unit eigenvectors of a 2 x 2 matrix with determinant one, the unstable one first, and the unstable multiplier"""
    t = D[0][0] + D[1][1]
    lam = ((t + (t * t - 4).sqrt()) / 2).mid()
    out = []
    for m in (lam, (1 / lam).mid()):
        x, y = D[0][1], m - D[0][0]
        n = (x * x + y * y).sqrt()
        s = -1 if float((x / n).mid()) < 0 else 1
        out.append((float((x / n * s).mid()), float((y / n * s).mid())))
    return [[out[0][0], out[1][0]], [out[0][1], out[1][1]]], float(lam.mid())


def orbit_of(S, z, P, eps, sstar, steps):
    """points and derivatives along the orbit, midpoints with 200 bits"""
    s = arb(sstar) * eps
    y = [(z[i] + P[i][0] * s).mid() for i in (0, 1)]
    pts, ders = [y], []
    for _ in range(steps):
        try:
            q = evaluate(S, y[0], y[1], ZERO, ZERO)
        except Failure:  # after its return the orbit leaves again, and its velocity may vanish
            break
        y = [q.phi[0].mid(), q.phi[1].mid()]
        pts.append(y)
        ders.append([[e.mid() for e in row] for row in q.Dc])
    return pts, ders


def coordinates(z, P, y):
    """(a, b) in double precision"""
    d = [float((y[i] - z[i]).mid()) for i in (0, 1)]
    det = P[0][0] * P[1][1] - P[0][1] * P[1][0]
    return (P[1][1] * d[0] - P[0][1] * d[1]) / det, (-P[1][0] * d[0] + P[0][0] * d[1]) / det


def build(S, z, P, eps, sstar, longest=6e-4, last=7.6e-4, steps=45, fixed=False):
    """indices j0 and jr and the chain; with fixed = True every half-length is 6e-4 as at the reference point"""
    pts, ders = orbit_of(S, z, P, eps, sstar, steps)
    ab = [coordinates(z, P, y) for y in pts]
    out = next(i for i, y in enumerate(pts) if math.hypot(*(float((y[k] - z[k]).mid()) for k in (0, 1))) > 0.12)
    j0 = max(i for i in range(out) if 0.2 * RHO <= abs(ab[i][0]) <= 0.75 * RHO)
    jr = next(i for i in range(out, len(pts)) if abs(ab[i][0]) < 0.5 * RHO and abs(ab[i][1]) < 0.6 * RHO)
    n = jr - j0 - 1
    t = [P[0][0], P[1][0]]
    h = math.hypot(*t)
    t = [t[0] / h, t[1] / h]
    # reach of the image of the previous set on both sides of the next center, along the tangent
    reach = min(RHO - abs(ab[j0][0]), abs(ab[j0][0]) - 0.2 * RHO)
    c = [arb(z[i].mid(), arb("1e-50")) for i in (0, 1)]
    A0 = [[arb(P[i][j]) for j in (0, 1)] for i in (0, 1)]
    prev, chain = start_region(c, A0, eps), []
    for j in range(1, n + 1):
        D = ders[j0 + j - 1]
        w = [float((D[i][0] * t[0] + D[i][1] * t[1]).mid()) for i in (0, 1)]
        stretch = math.hypot(*w)
        t = [w[0] / stretch, w[1] / stretch]
        ell = longest if fixed else min(longest, reach * stretch / 1.4)
        if j == n and not fixed:
            D = ders[j0 + j]
            nxt = math.hypot(*(float((D[i][0] * t[0] + D[i][1] * t[1]).mid()) for i in (0, 1)))
            ell = max(ell, min(last, reach * stretch / 1.15, (1.6 * RHO + abs(ab[jr][0])) / nxt))
        reach = ell
        ctr = [float(q) for q in pts[j0 + j]]
        nrm = [-t[1], t[0]]
        frame = lambda d: [[arb(ell * t[0]), arb(d * nrm[0])], [arb(ell * t[1]), arb(d * nrm[1])]]
        unit = Region([arb(q) for q in ctr], frame(1.0))
        smax = cover(S, prev, unit, check=False)[2]
        d = 1.25 * float(smax)
        prev = Region(unit.c, frame(d))
        chain.append(prev)
    return j0, jr, ab, chain


def main():
    S = System("0.4", "2")
    z = approx_fixed(S, symmetric_state(0.4, 2.0))
    P = [[0.79665101227305635, 0.42150486203375798], [0.60443954589711846, 0.90682614170628251]]
    sstar = "3.0422216e-8"
    q = evaluate(S, z[0], z[1], ZERO, ZERO)
    E, lam = eigenvectors(q.Dc)
    print(
        "eigenvectors of D Phi(S1) in double precision: %r; largest difference from P: %.1e"
        % (E, max(abs(E[i][j] - P[i][j]) for i in (0, 1) for j in (0, 1)))
    )
    j0, jr, ab, chain = build(S, z, P, -1, sstar, fixed=True)
    print(
        "orbit of S1 - s e_u, s = %s: zeta_%d has a = %.2e; farthest point zeta_15; zeta_%d has (a, b) = (%.2e, %.2e)"
        % (sstar, j0, ab[j0][0], jr, *ab[jr])
    )
    np.savez(
        os.path.join(HERE, "hom_chain.npz"),
        P=np.array(P),
        s_star=np.array(float(sstar)),
        centers=np.array([[float(v) for v in N.c] for N in chain]),
        columns=np.array([[[float(v) for v in row] for row in N.A] for N in chain]),
    )
    for j, N in enumerate(chain, 1):
        print(
            "N_%-2d center (%.7f, %.7f), half-thickness %.2e"
            % (j, float(N.c[0]), float(N.c[1]), math.hypot(float(N.A[0][1]), float(N.A[1][1])))
        )


if __name__ == "__main__":
    main()
