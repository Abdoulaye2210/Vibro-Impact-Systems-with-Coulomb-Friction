"""Third pass, P8-13: the Birkhoff coefficients b1, b2 of A measured on orbits, without any normal form.
For orbits of the return map G started at several distances from A the rotation angle (weighted Birkhoff average) and
the enclosed area 2 pi I (Fourier coefficients of the conjugacy) are computed, and the angle is fitted as a polynomial in I.
"""

import math, numpy as np


def G(phi, E, b, k):
    """one passage right wall -> left wall -> right wall; Newton's method for the flight times"""
    W = math.sqrt(2 * E)
    th = math.pi
    for _ in range(60):
        F = W * th + math.cos(phi + th) - math.cos(phi) + th * math.sin(phi) - b * th * th / 2 - k
        d = W - math.sin(phi + th) + math.sin(phi) - b * th
        s = F / d
        th -= s
        if abs(s) < 1e-16 * abs(th):
            break
    WL = W - math.sin(phi + th) + math.sin(phi) - b * th
    p = phi + th
    tau = math.pi
    for _ in range(60):
        F = WL * tau - math.cos(p + tau) + math.cos(p) - tau * math.sin(p) - b * tau * tau / 2 - k
        d = WL + math.sin(p + tau) - math.sin(p) - b * tau
        s = F / d
        tau -= s
        if abs(s) < 1e-16 * abs(tau):
            break
    V = WL + math.sin(p + tau) - math.sin(p) - b * tau
    return p + tau - 2 * math.pi, V * V / 2


def fixed_point(b, k, x):
    x = np.array(x, float)
    for _ in range(50):
        h = 1e-6
        f = np.array(G(*x, b, k)) - x
        J = np.array(
            [
                (np.array(G(x[0] + h, x[1], b, k)) - np.array(G(x[0] - h, x[1], b, k))) / (2 * h),
                (np.array(G(x[0], x[1] + h, b, k)) - np.array(G(x[0], x[1] - h, b, k))) / (2 * h),
            ]
        ).T
        s = np.linalg.solve(J - np.eye(2), f)
        x = x - s
        if np.abs(s).max() < 1e-15:
            break
    return x, J


def measure(b, k, x0, dists, N=2**15):
    x, J = fixed_point(b, k, x0)
    c = (J[0, 0] + J[1, 1]) / 2
    s = math.sqrt(1 - c * c)
    sg = 1.0 if J[1, 0] > 0 else -1.0
    m11, m21 = J[0, 0], sg * J[1, 0]
    g = math.sqrt(s / m21)
    L = np.array([[g, (m11 - c) * g / s], [0, m21 * g / s]])
    Li = np.linalg.inv(L)  # after the reflection E -> sg E
    t = (np.arange(N) + 0.5) / N
    w = np.exp(-1 / (t * (1 - t)))
    w /= w.sum()
    out = []
    for d in dists:
        y = L @ np.array([d, 0.0])
        p = [x[0] + y[0], x[1] + sg * y[1]]
        Z = np.empty(N + 1, complex)
        for n in range(N + 1):
            u = Li @ np.array([p[0] - x[0], sg * (p[1] - x[1])])
            Z[n] = complex(u[0], u[1])
            p = G(p[0], p[1], b, k)
        dphi = np.angle(Z[1:] / Z[:-1])
        dphi = np.where(dphi < 0, dphi + 2 * math.pi, dphi)
        rot = float((w * dphi).sum())
        n = np.arange(N)
        area = 0.0
        for q in range(-12, 13):
            cq = (w * Z[:-1] * np.exp(-1j * q * rot * n)).sum()
            area += math.pi * q * abs(cq) ** 2
        out.append((area / (2 * math.pi), rot))
    return math.acos(c), np.array(out)
