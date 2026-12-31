"""The splitting constant omega_0(kappa) of the saddle S2 near the fold in the limit of small gaps (floating point).

With x = kappa y the difference equation of the orbits at the fold becomes, for kappa -> 0,

    D2(y - y^2) = pi^2 y^2,      D2 z(tau) = z(tau + 1) - 2 z(tau) + z(tau - 1).

Its formal solution y = sum a_{2k} tau^{-2k} has the Borel transform i Y(xi) at the point i xi, and Y solves

    4 sin^2(xi/2) (Y + Y*Y) = pi^2 Y*Y,      Y(xi) = (6/pi^2) xi + ...

Y is positive on (0, 2 pi).  Near xi = 2 pi it behaves like C (2 pi - xi)^{-5}.  The program computes the Taylor
coefficients of Y, then C from their growth, and compares 7 C / pi^4 with the limit of |omega_0(kappa)| / kappa^4,
where omega_0(kappa) comes from the independent program stokes.py.
"""

import mpmath as mp

import stokes


def taylor(n_max):
    """Coefficients c_k of xi^(2k-1) in Y, k = 1, ..., n_max."""
    s = [mp.mpf(0)] + [mp.mpf(2) * (-1) ** (m + 1) / mp.factorial(2 * m) for m in range(1, n_max + 3)]
    fac = [mp.factorial(n) for n in range(2 * n_max + 6)]
    b = [mp.mpf(0)] * (n_max + 2)  # Y = sum b_k xi^(2k-1)/(2k-1)!
    y = [mp.mpf(0)] * (n_max + 2)
    conv = [mp.mpf(0)] * (n_max + 3)  # Y*Y = sum conv_j xi^(2j-1)
    b[1] = y[1] = 6 / mp.pi**2
    conv[2] = b[1] ** 2 / fac[3]
    for n in range(2, n_max + 1):
        known = sum((b[k] * b[n + 1 - k] for k in range(2, n)), mp.mpf(0)) / fac[2 * n + 1]
        left = sum(s[m] * y[n + 1 - m] for m in range(2, n + 1))
        right = mp.pi**2 * known - sum(s[m] * conv[n + 1 - m] for m in range(1, n))
        y[n] = (right - left) / (1 - 2 * mp.pi**2 * b[1] * fac[2 * n - 1] / fac[2 * n + 1])
        b[n] = y[n] * fac[2 * n - 1]
        conv[n + 1] = known + 2 * b[1] * b[n] / fac[2 * n + 1]
    return y


def singular_part(y, start, points):
    """C from the ratio of the coefficients to those of (2 pi - xi)^(-5) - (2 pi + xi)^(-5), extrapolated in 1/n."""
    ks = [start + i for i in range(points)]
    x = [mp.mpf(1) / (2 * k) for k in ks]
    t = [y[k] / (2 * mp.binomial(2 * k + 3, 4) * (2 * mp.pi) ** (-4 - 2 * k)) for k in ks]
    for j in range(1, points):
        t = [(x[i] * t[i + 1] - x[i + j] * t[i]) / (x[i] - x[i + j]) for i in range(points - j)]
    return t[0]


def main():
    mp.mp.dps = 80
    y = taylor(260)
    for start, points in ((150, 20), (200, 30), (225, 30)):
        c = singular_part(y, start, points)
        print(
            "coefficients %d to %d: C = %s, 7 C/pi^4 = %s"
            % (start, start + points, mp.nstr(c, 18), mp.nstr(7 * c / mp.pi**4, 18))
        )
    grid = [mp.mpf(j) * 2 * mp.pi / 40 for j in range(1, 38)]
    val = [sum(y[k] * z ** (2 * k - 1) for k in range(1, 261)) for z in grid]
    print("smallest value of Y at 37 points of (0, 1.85 pi]:", mp.nstr(min(val), 8))
    limit = 7 * c / mp.pi**4
    for k in ("0.001", "0.01", "0.1", "0.3", "0.7", "1", "2"):
        out = stokes.omega0(k)[0]
        q = abs(out[-1]) / mp.mpf(k) ** 4
        print(
            "kappa %s: |omega_0|/kappa^4 = %s, (that - limit)/kappa^2 = %s"
            % (k, mp.nstr(q, 14), mp.nstr((q - limit) / mp.mpf(k) ** 2, 8)),
            flush=True,
        )


if __name__ == "__main__":
    main()
