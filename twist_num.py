"""The first Birkhoff coefficient in 60-digit arithmetic with finite differences, and its measurement on orbits.

b1_jet(beta, kappa, "S1" or "A")    rotation angle and b1 from difference quotients of the reduced map g (for S1) or of the return map
                                    G (for A) in the canonical coordinates (phase, W^2/2)
measure(beta, kappa, kind, d)       rotation angle and action of the orbit that starts at the distance d (in the normalized coordinates)
fit(...)                            polynomial fit of the rotation angle in the action

The formulas are those of Appendix E.  Run:  python3 twist_num.py   (the values of Table 21 in floating point)"""

import cmath
import math

import asym_closed as ac
import mpmath as mp
import numpy as np
from numba import njit
from redmap import g

mp.mp.dps = 60


def fixed_point(beta, kappa, kind):
    """phase of the right impact, speed, and durations of the two flights, with 60 digits"""
    b, k = mp.mpf(str(beta)), mp.mpf(str(kappa))
    if kind == "S1":
        ph = mp.asin(mp.pi * b / 2)
        return b, k, ph, (k + 2 * mp.cos(ph)) / mp.pi, mp.pi, mp.pi
    cp = lambda r: mp.sqrt(1 - (mp.pi * b / (2 * mp.cos(r))) ** 2)
    f = lambda r: cp(r) * (mp.pi**2 * mp.sin(r) / (2 * r) - 2 * mp.cos(r) - 2 * r * mp.sin(r)) - k
    r = -mp.findroot(f, mp.mpf(ac.rho_of(float(b), float(k))))
    psi = mp.asin(mp.pi * b / (2 * mp.cos(r)))
    W = mp.pi * cp(r) * mp.sin(r) / (2 * r) + b * r
    return b, k, psi - r, W, mp.pi + 2 * r, mp.pi - 2 * r


def flight(b, k, s, ph, W, tau):
    """a flight between the walls that starts at the phase ph with the speed W; Newton's method from the duration tau"""
    for _ in range(8):
        x = W * tau - s * (mp.cos(ph + tau) - mp.cos(ph) + mp.sin(ph) * tau) - b * tau**2 / 2 - k
        v = W + s * (mp.sin(ph + tau) - mp.sin(ph)) - b * tau
        d = x / v
        tau -= d
        if abs(d) < mp.mpf(10) ** -58:
            break
    return tau, W + s * (mp.sin(ph + tau) - mp.sin(ph)) - b * tau


def map_of(beta, kappa, kind):
    b, k, ph0, W0, t1, t2 = fixed_point(beta, kappa, kind)
    E0 = W0**2 / 2

    def T(x, y):
        ph, W = ph0 + x, mp.sqrt(2 * (E0 + y))
        tau, V = flight(b, k, -1, ph, W, t1)
        if kind == "S1":
            return ph + tau - mp.pi - ph0, V**2 / 2 - E0
        ph += tau
        tau, V = flight(b, k, 1, ph, V, t2)
        return ph + tau - 2 * mp.pi - ph0, V**2 / 2 - E0

    return T


def jet(T, h=mp.mpf(10) ** -14):
    """Taylor coefficients up to degree three from central differences; the errors are of the order h^2"""
    v = {(i, j): T(i * h, j * h) for i in range(-2, 3) for j in range(-2, 3) if abs(i) + abs(j) <= 2}
    out = []
    for c in (0, 1):
        f = lambda i, j: v[i, j][c]
        a = {}
        a[1, 0], a[0, 1] = (f(1, 0) - f(-1, 0)) / (2 * h), (f(0, 1) - f(0, -1)) / (2 * h)
        a[2, 0], a[0, 2] = (f(1, 0) - 2 * f(0, 0) + f(-1, 0)) / (2 * h**2), (f(0, 1) - 2 * f(0, 0) + f(0, -1)) / (
            2 * h**2
        )
        a[1, 1] = (f(1, 1) - f(1, -1) - f(-1, 1) + f(-1, -1)) / (4 * h**2)
        a[3, 0], a[0, 3] = (f(2, 0) - 2 * f(1, 0) + 2 * f(-1, 0) - f(-2, 0)) / (12 * h**3), (
            f(0, 2) - 2 * f(0, 1) + 2 * f(0, -1) - f(0, -2)
        ) / (12 * h**3)
        a[2, 1] = (f(1, 1) - 2 * f(0, 1) + f(-1, 1) - f(1, -1) + 2 * f(0, -1) - f(-1, -1)) / (4 * h**3)
        a[1, 2] = (f(1, 1) - 2 * f(1, 0) + f(1, -1) - f(-1, 1) + 2 * f(-1, 0) - f(-1, -1)) / (4 * h**3)
        out.append(a)
    return out


def normal_form(a, b):
    """theta and b1 from the Taylor coefficients of the two components; also g02 and lambda"""
    if b[1, 0] < 0:
        a = {(i, j): x * (-1) ** j for (i, j), x in a.items()}
        b = {(i, j): x * (-1) ** (j + 1) for (i, j), x in b.items()}
    m11, m21, m22 = a[1, 0], b[1, 0], b[0, 1]
    co = (m11 + m22) / 2
    si = mp.sqrt(1 - co**2)
    ga = mp.sqrt(si / m21)
    l12, l22 = (m11 - co) * ga / si, m21 * ga / si
    # X1 = ga Y1 + l12 Y2, X2 = l22 Y2, Y1 = (z + w)/2, Y2 = (z - w)/(2i), w the conjugate of z
    p, q = {(1, 0): mp.mpc(ga / 2, -l12 / 2), (0, 1): mp.mpc(ga / 2, l12 / 2)}, {
        (1, 0): mp.mpc(0, -l22 / 2),
        (0, 1): mp.mpc(0, l22 / 2),
    }

    def mul(u, v):
        r = {}
        for (i, j), x in u.items():
            for (m, n), y in v.items():
                if i + j + m + n <= 3:
                    r[i + m, j + n] = r.get((i + m, j + n), 0) + x * y
        return r

    pw = [[{(0, 0): mp.mpc(1)}], [{(0, 0): mp.mpc(1)}]]
    for _ in range(3):
        pw[0].append(mul(pw[0][-1], p))
        pw[1].append(mul(pw[1][-1], q))
    A = {}
    for (i, j), x in a.items():
        y = b[i, j]
        for key, w in mul(pw[0][i], pw[1][j]).items():
            # L^{-1} = ((l22, -l12), (0, ga))
            A[key] = A.get(key, 0) + w * (l22 * x - l12 * y + mp.mpc(0, 1) * ga * y)
    lam = mp.mpc(co, si)
    lb = mp.conj(lam)
    g20, g11, g02, g21 = 2 * A[2, 0], A[1, 1], 2 * A[0, 2], 2 * A[2, 1]
    c1 = (
        g20 * g11 * (lb - 3 + 2 * lam) / (2 * (lam**2 - lam) * (lb - 1))
        + abs(g11) ** 2 / (1 - lb)
        + abs(g02) ** 2 / (2 * (lam**2 - lb))
        + g21 / 2
    )
    return mp.acos(co), 2 * (lb * c1).imag, g02, lam


def b1_jet(beta, kappa, kind):
    th, b1, _, _ = normal_form(*jet(map_of(beta, kappa, kind)))
    return th, b1


# measurement on orbits


@njit(cache=True)
def run_orbit(beta, kappa, phi, W, two, n):
    """n points (phi, E) of the orbit of g (two = False) or of G = g o g"""
    out = np.empty((n, 2))
    for i in range(n):
        out[i, 0], out[i, 1] = phi, 0.5 * W * W
        phi, W, ok = g(beta, kappa, phi, W)
        if ok and two:
            phi, W, ok = g(beta, kappa, phi, W)
        if not ok:
            return out[:i]
    return out


def weights(n):
    t = (np.arange(n) + 0.5) / n
    w = np.exp(-1 / (t * (1 - t)))
    return w / w.sum()


def setup(beta, kappa, kind):
    """fixed point in floating point and the matrix L of the normalization, with the orientation sign"""
    b, k, ph, W, _, _ = fixed_point(beta, kappa, kind)
    a, c = jet(map_of(beta, kappa, kind))
    m11, m21, m22 = float(a[1, 0]), float(c[1, 0]), float(c[0, 1])
    s = 1 if m21 > 0 else -1
    m21 *= s
    co = 0.5 * (m11 + m22)
    si = math.sqrt(1 - co * co)
    ga = math.sqrt(si / m21)
    return float(ph), float(W), s, np.array([[ga, (m11 - co) * ga / si], [0.0, m21 * ga / si]]), math.acos(co)


def measure(beta, kappa, kind, d, n=200_000, modes=24, data=None):
    """rotation angle and action (enclosed area / 2 pi) of the orbit at the distance d from the fixed point

    The angle is a weighted mean of the increments of the polar angle; the area is that of the curve with the Fourier coefficients
    given by weighted means along the orbit.  Returns None if the orbit meets a velocity zero."""
    ph, W, s, L, _ = data or setup(beta, kappa, kind)
    E = 0.5 * W * W + 0.0
    q = run_orbit(beta, kappa, ph + L[0, 0] * d, math.sqrt(2 * E), kind == "A", n)
    if len(q) < n:
        return None
    X = np.stack([q[:, 0] - ph, s * (q[:, 1] - E)])
    Y = np.linalg.solve(L, X)
    z = Y[0] + 1j * Y[1]
    inc = np.angle(z[1:] / z[:-1])
    inc = np.where(inc < 0, inc + 2 * math.pi, inc)
    th = float((weights(n - 1) * inc).sum())
    w, k = weights(n), np.arange(n)
    area = 0.0
    for m in range(-modes, modes + 1):
        c = (w * z * np.exp(-1j * m * th * k)).sum()
        area += m * abs(c) ** 2
    return th, 0.5 * area  # det L = 1: areas are preserved; area / (2 pi) = sum m |c_m|^2 / 2


def fit(beta, kappa, kind, ds, degree):
    """least-squares fit of the measured angle by a polynomial in the action; returns the coefficients of I, I^2, ..."""
    data = setup(beta, kappa, kind)
    pts = [measure(beta, kappa, kind, d, data=data) for d in ds]
    I, th = np.array([p[1] for p in pts]), np.array([p[0] for p in pts])
    sc = I.max()
    c = np.polynomial.polynomial.polyfit(I / sc, (th - data[4]), degree, w=1 / (I / sc) ** 0.5)
    return [c[j] / sc**j for j in range(1, degree + 1)], I


def main():
    print("60 digits, central differences with the step 1e-14")
    for kind, b, k in (
        ("S1", "0.50", "2"),
        ("S1", "0.55", "2"),
        ("S1", "0.60", "2"),
        ("S1", "0.45", "3.5"),
        ("S1", "0.20", "8"),
        ("A", "0.42", "2"),
        ("A", "0.44", "2"),
        ("A", "0.3998", "2"),
        ("A", "0.40", "2"),
        ("A", "0.40003", "2"),
        ("A", "0.4002", "2"),
    ):
        th, b1 = b1_jet(b, k, kind)
        print("%-2s (%s, %s): theta = %s, b1 = %s" % (kind, b, k, mp.nstr(th, 15), mp.nstr(b1, 13)))
    assert abs(cmath.exp(1j * float(th))) > 0


if __name__ == "__main__":
    main()
