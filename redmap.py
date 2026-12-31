"""The reduced map g of Section 8.1 in floating point: from a departure from the right wall at the phase phi with the speed W
to the departure from the left wall, reflected by the symmetry.

    phi', W', ok = g(beta, kappa, phi, W)           ok is False if the velocity vanishes during the flight
    dg(beta, kappa, phi, W)                         the derivative in the variables (phi, W)
    survive(beta, kappa, phi, W, n)                 number of flights before the first velocity zero, at most n"""

import math

import numpy as np
from numba import njit, prange
from vio import leg, velocity


@njit(cache=True)
def g(beta, kappa, phi, W):
    end, t, _ = leg(1.0, 1.0, beta, math.acos(beta), -1, phi, -W, kappa, phi + 1e6)
    if end != 1:
        return phi, W, False
    return t - math.pi, -velocity(1.0, 1.0, beta, -1, phi, -W, t), True


@njit(cache=True)
def survive(beta, kappa, phi, W, n):
    for k in range(n):
        phi, W, ok = g(beta, kappa, phi, W)
        if not ok:
            return k
    return n


@njit(cache=True, parallel=True)
def survive_grid(beta, kappa, phis, Ws, n):
    out = np.empty((len(Ws), len(phis)), np.int64)
    for i in prange(len(Ws)):
        for j in range(len(phis)):
            out[i, j] = survive(beta, kappa, phis[j], Ws[i], n)
    return out


@njit(cache=True)
def orbit(beta, kappa, phi, W, n):
    """points (phi, E), E = W^2/2, as long as the velocity does not vanish"""
    out = np.empty((n + 1, 2))
    out[0, 0], out[0, 1] = phi, 0.5 * W * W
    for k in range(1, n + 1):
        phi, W, ok = g(beta, kappa, phi, W)
        if not ok:
            return out[:k]
        out[k, 0], out[k, 1] = phi, 0.5 * W * W
    return out


def dg(beta, kappa, phi, W):
    """from the implicit equation of the flight time, whose derivative is the arrival speed"""
    p1, W1, ok = g(beta, kappa, phi, W)
    if not ok:
        raise ValueError("the velocity vanishes")
    th = p1 + math.pi - phi
    s0, c0, s1, c1 = math.sin(phi), math.cos(phi), math.sin(phi + th), math.cos(phi + th)
    tp = (s1 - s0 - th * c0) / W1  # d theta / d phi
    tw = -th / W1
    return np.array([[1 + tp, tw], [c0 - c1 * (1 + tp) - beta * tp, 1 - c1 * tw - beta * tw]])


def S(beta, kappa, j=1):
    """phase and speed of the fixed point S_j"""
    ph = math.asin(math.pi * beta / 2)
    ph = ph if j == 1 else math.pi - ph
    return ph, (kappa + 2 * math.cos(ph)) / math.pi


def main():
    for b, k in ((0.4, 2.0), (0.55, 2.0), (0.3, 10.0)):
        for j in (1, 2):
            ph, W = S(b, k, j)
            q = g(b, k, ph, W)
            M = dg(b, k, ph, W)
            # in the coordinates (phi, E) the determinant is one
            print(
                "(%.2f, %4.1f) S%d: |g(z) - z| = %.1e, det Dg in (phi, E) - 1 = %.1e, trace %.10f"
                % (b, k, j, max(abs(q[0] - ph), abs(q[1] - W)), np.linalg.det(M) * q[1] / W - 1, np.trace(M))
            )


if __name__ == "__main__":
    main()
