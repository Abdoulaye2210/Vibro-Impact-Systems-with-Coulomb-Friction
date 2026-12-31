"""Orbits in the island of A at the reference point (Figure 16).

Orbits of Phi are started on the ray from A along the long axis of the linearized ellipses.  The program finds the distance to the edge
of the island on this ray, the rotation numbers of sixty orbits, and the first velocity zero of a motion that starts just outside.
Run:  python3 isl_orbits.py"""

import math
import os

import asym_closed as ac
import numpy as np
import vio
from island_grids import life
from twist_num import weights

HERE = os.path.dirname(os.path.abspath(__file__))


def ray(D):
    """unit vector along the long axis of the ellipses that D leaves invariant"""
    # D preserves the quadratic form of the matrix J (D - D^{-1}) up to a factor
    M = np.array([[0.0, 1.0], [-1.0, 0.0]]) @ (D - np.linalg.inv(D))
    M = 0.5 * (M + M.T)
    w, V = np.linalg.eigh(M if M[0, 0] > 0 else -M)
    return V[:, 0] * (1 if V[0, 0] > 0 else -1)


def orbit(p, z, n):
    out = np.empty((n, 2))
    for i in range(n):
        out[i] = z
        z = vio.strobe(p, z)
    return out


def rotation(pts, c, D):
    """rotation number around c in the coordinates in which D is a rotation"""
    w, V = np.linalg.eig(D)
    v = V[:, 0]
    B = np.stack([v.real, v.imag], axis=1)
    y = np.linalg.solve(B, (pts - c).T)
    a = np.angle(y[0] + 1j * y[1])
    d = np.diff(a) % (2 * math.pi)
    r = float((weights(len(d)) * d).sum()) / (2 * math.pi)
    return min(r, 1 - r)


def main():
    p = vio.par(0.4, 2.0)
    A = vio.newton(p, ac.state(0.4, 2.0, -ac.rho_of(0.4, 2.0)))
    _, D, _ = vio.dstrobe(p, A)
    e = ray(D)
    d = np.linspace(0.060, 0.070, 1001)
    alive = np.array([life(p, A[:1] + q * e[:1], A[1:] + q * e[1:], 20_000)[0, 0] == 20_000 for q in d])
    dmax = d[np.nonzero(~alive)[0][0] - 1]
    print(
        "ray from A in the direction (%.4f, %.4f): the states up to the distance %.4f have no velocity zero during 20,000 periods"
        % (*e, dmax)
    )
    rows = []
    for q in np.linspace(0.02, 0.995, 60) * dmax:
        rows.append((q, rotation(orbit(p, A + q * e, 4000), A, D)))
    rows = np.array(rows)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    np.savez(os.path.join(HERE, "data", "island_rotation.npz"), distance=rows[:, 0], rotation=rows[:, 1])
    print("rotation numbers: %.4f near A, %.4f at 99.5 percent of the edge distance" % (rows[0, 1], rows[-1, 1]))
    m = abs(rows[:, 1] - 2 / 7) < 1e-6
    print(
        "orbits with the rotation number 2/7: distances from %.2f to %.2f of the edge distance"
        % (rows[m, 0].min() / dmax, rows[m, 0].max() / dmax)
        if m.any()
        else "no orbit of the ray is locked at 2/7"
    )
    z = np.array([0.165477, 0.570863])
    print("state (0.165477, 0.570863): distance %.2f of the edge distance" % (np.hypot(*(z - A)) / dmax))
    _, _, n = vio.flow(p, 0.0, z, 60 * math.pi)
    print("   first velocity zero at t = %.2f periods" % (n[6] / (2 * math.pi)))


if __name__ == "__main__":
    main()
