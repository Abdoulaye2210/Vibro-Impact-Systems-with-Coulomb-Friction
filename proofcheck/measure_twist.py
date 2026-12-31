"""The first Birkhoff coefficient of the motion A at kappa = 2, measured without a normal form (double precision).

Orbits of the return map to the right wall are computed close to A.  The rotation number of an orbit is the mean increment of the angle
around A, with the smooth weights exp(-1/(t(1 - t))); the area is that of the polygon through its points, ordered by the angle and
corrected for the curvature between them.  The slope of the rotation angle against the action, extrapolated to the action zero, is b1.
The flights are coded here again; no other module is used.  Run:  python3 measure_twist.py"""

import math

import numpy as np

KAPPA = 2.0


def crossing(b, s, t0, w0):
    """duration and arrival speed of a flight between the walls in the direction s, by Newton's method from a bracket"""
    X = lambda d: w0 * d - s * (math.cos(t0 + d) - math.cos(t0) + math.sin(t0) * d) - 0.5 * b * d * d - KAPPA
    V = lambda d: w0 + s * (math.sin(t0 + d) - math.sin(t0)) - b * d
    d = 0.0
    while X(d + 0.05) < 0:
        d += 0.05
        if V(d) <= 0 or d > 20:
            return None
    lo, hi = d, d + 0.05
    d = 0.5 * (lo + hi)
    for _ in range(50):
        e = X(d) / V(d)
        d -= e
        if abs(e) < 4e-16 * d:
            break
    return d, V(d)


def back_to_right(b, t, w):
    q = crossing(b, -1, t, w)
    if q is None:
        return None
    r = crossing(b, 1, t + q[0], q[1])
    if r is None:
        return None
    return t + q[0] + r[0] - 2 * math.pi, r[1]


def center(b, t, w):
    """fixed point of the return map by Newton's method with difference quotients"""
    for _ in range(30):
        f = back_to_right(b, t, w)
        h = 1e-6
        a, c = back_to_right(b, t + h, w), back_to_right(b, t - h, w)
        d, e = back_to_right(b, t, w + h), back_to_right(b, t, w - h)
        J = np.array(
            [
                [(a[0] - c[0]) / (2 * h) - 1, (d[0] - e[0]) / (2 * h)],
                [(a[1] - c[1]) / (2 * h), (d[1] - e[1]) / (2 * h) - 1],
            ]
        )
        s = np.linalg.solve(J, [t - f[0], w - f[1]])
        t, w = t + s[0], w + s[1]
        if abs(s).max() < 1e-15:
            break
    return t, w


def orbit(b, t, w, n):
    out = np.empty((n, 2))
    for i in range(n):
        out[i] = t, 0.5 * w * w
        t, w = back_to_right(b, t, w)
    return out


def angle_and_action(b, t, w, d, n=12_000):
    q = orbit(b, t + d, w, n) - np.array([t, 0.5 * w * w])
    # coordinates in which the curve is close to a circle: the square root of the covariance matrix
    C = np.cov(q.T)
    L = np.linalg.cholesky(C)
    y = np.linalg.solve(L, q.T)
    a = np.arctan2(y[1], y[0])
    s = np.diff(a) % (2 * math.pi)
    x = (np.arange(n - 1) + 0.5) / (n - 1)
    g = np.exp(-1 / (x * (1 - x)))
    th = float((g * s).sum() / g.sum())
    # area 1/2 int r^2 da: trapezoidal rule in the ordered angle with the derivative correction of the third order
    r2 = (y**2).sum(0)
    i = np.argsort(a)
    a, r2 = a[i], r2[i]
    k = np.arange(-40, 41)
    # Fourier fit of r^2(angle), whose constant term gives the area
    M = np.exp(1j * np.outer(a, k[np.abs(k) <= 16]))
    c = np.linalg.lstsq(M, r2.astype(complex), rcond=None)[0]
    area = math.pi * c[16].real * np.linalg.det(L)
    return min(th, 2 * math.pi - th), area / (2 * math.pi)


def main():
    for b, start, printed in (
        (0.42, (1.05, 1.0), -89.1857),
        (0.40, (1.099, 0.993), 0.2270),
        (0.40003, (1.099, 0.993), -0.0114),
    ):
        t, w = center(b, *start)
        d = np.array([0.0012, 0.0018, 0.0024, 0.0030, 0.0036, 0.0042])
        q = np.array([angle_and_action(b, t, w, e) for e in d])
        # cubic polynomial in the action: rotation angle at A, b1, b2, b3
        I = q[:, 1]
        c = np.polyfit(I / I.max(), q[:, 0], 3)
        b1, b2 = c[2] / I.max(), c[1] / I.max() ** 2
        print("beta = %.5f: actions %.1e to %.1e, b1 = %+.4f, b2 = %.3e" % (b, I.min(), I.max(), b1, b2))
        assert abs(b1 - printed) < 0.001 * max(1.0, abs(printed))


if __name__ == "__main__":
    main()
