"""Closed forms of the locked motions with one impact on each wall per period (Theorems 6.1 and 7.1, Proposition 7.3).

Units F = omega = 1.  For the asymmetric pair the parameter is rho; A has rho < 0 and A' has rho > 0."""

import math

import mpmath as mp
import vio
from scipy.optimize import brentq

PI = math.pi


def C(b):
    return math.sqrt(max(0.0, 1 - (PI * b / 2) ** 2))


def kappa_pf(b):
    return 0.5 * (PI**2 - 4) * C(b)


def kappa_1(b):
    return PI * math.sqrt(1 - b * b) + PI * b * (math.asin(b) - math.asin(min(1.0, PI * b / 2))) - 2 * C(b)


BETA_S = 1 / math.sqrt(1 + PI**2 / 4)


def kappa_2(b):
    k = 2 * C(b)
    if b > BETA_S:
        k += PI * (math.sqrt(1 - b * b) - PI * b / 2 + b * (math.asin(min(1.0, PI * b / 2)) - math.acos(b)))
    return k


def beta_pf(kappa):
    """friction at the pitchfork for a given gap"""
    return 2 / PI * math.sqrt(1 - (2 * kappa / (PI**2 - 4)) ** 2)


def K(r):
    return PI**2 * math.sin(r) / (2 * r) - 2 * math.cos(r) - 2 * r * math.sin(r) if r else PI**2 / 2 - 2


def cos_psi(b, r):
    return math.sqrt(max(0.0, 1 - (PI * b / (2 * math.cos(r))) ** 2))


def kappa_A(b, r):
    return cos_psi(b, r) * K(r)


def rho_max(b):
    return math.acos(PI * b / 2)


def rho_of(b, kappa):
    """the parameter |rho| of the pair at a given point of the plane"""
    return brentq(lambda r: kappa_A(b, r) - kappa, 1e-9, rho_max(b), xtol=1e-15, rtol=1e-15)


def smallest_speed(b, r):
    """m(beta, rho): the smallest speed of the asymmetric motions, positive exactly when they are zero-free"""
    r = abs(r)
    psi = math.asin(PI * b / (2 * math.cos(r)))
    return math.cos(psi) * math.sin(r) * (PI / (2 * r) - 1) - math.sqrt(1 - b * b) + b * (psi - math.asin(b))


def motion(b, r):
    """phase of the right impact, duration of the flight to the left wall, speeds after the right and the left impact"""
    psi = math.asin(PI * b / (2 * math.cos(r)))
    Wm = PI * math.cos(psi) * math.sin(r) / (2 * r)
    return psi - r, PI + 2 * r, Wm + b * r, Wm - b * r


def trace(b, r):
    ph, de, W, WL = motion(b, r)
    aR, aL = 2 * math.cos(ph) / W, -2 * math.cos(ph + de) / WL
    return 2 - 2 * PI * (aL + aR) + aL * aR * de * (2 * PI - de)


def state(b, kappa, r):
    """state at the time 0 of the asymmetric motion with the parameter r"""
    ph, de, W, WL = motion(b, r)
    if (
        0 < ph
    ):  # the last impact before the time 0 is on the left wall, at the phase ph + de - 2 pi, if that is negative
        t = ph + de - 2 * PI
        if t <= 0:
            return (
                -kappa / 2 + vio.displacement(1.0, 1.0, b, 1, t, WL, 0.0),
                vio.velocity(1.0, 1.0, b, 1, t, WL, 0.0),
            )
        t, s, v, x = ph - 2 * PI, -1, -W, kappa / 2
    else:
        t, s, v, x = ph, -1, -W, kappa / 2
    return (x + vio.displacement(1.0, 1.0, b, s, t, v, 0.0), vio.velocity(1.0, 1.0, b, s, t, v, 0.0))


def state_S(b, kappa, j=1):
    """state at the time 0 of the symmetric motion S_j, computed with 40 digits and rounded to double precision

    The motion arrives at the right wall at the phase phi_j with the velocity W_j."""
    with mp.workdps(40):
        b, k = mp.mpf(float(b)), mp.mpf(float(kappa))
        ph = mp.asin(mp.pi * b / 2)
        ph = ph if j == 1 else mp.pi - ph
        W = (k + 2 * mp.cos(ph)) / mp.pi
        return float(k / 2 - W * ph - 1 + mp.cos(ph) + ph * mp.sin(ph) - b * ph**2 / 2), float(
            W - mp.sin(ph) + b * ph
        )


def trace_S(b, kappa, j=1):
    c = C(b) if j == 1 else -C(b)
    return (2 - 2 * PI**2 * c / (kappa + 2 * c)) ** 2 - 2


def rho_end(b):
    """|rho| at the end of the branch, where the smallest speed vanishes"""
    return brentq(lambda r: smallest_speed(b, r), 1e-9, rho_max(b) * (1 - 1e-12), xtol=1e-15)


def rho_pd(b):
    """|rho| at the period doubling, or None if the branch ends before"""
    e = rho_end(b)
    if trace(b, e) > -2:
        return None
    return brentq(lambda r: trace(b, r) + 2, 1e-6, e, xtol=1e-15)


def main():
    b, k = 0.4, 2.0
    r = rho_of(b, k)
    ph, de, W, WL = motion(b, -r)
    print("reference point: rho = %.10f, phi = %.12f, delta = %.12f, W = %.10f, W_L = %.10f" % (-r, ph, de, W, WL))
    print("A  = (%.10f, %.10f)" % state(b, k, -r))
    print("A' = (%.10f, %.10f)" % state(b, k, r))
    print(
        "trace %.12f, smallest speed %.6f, sum rule %.1e"
        % (trace(b, r), smallest_speed(b, r), math.sin(ph) - math.sin(ph + de) - PI * b)
    )
    p = vio.par(b, k)
    for name, q in (("A", -r), ("A'", r)):
        z = vio.newton(p, state(b, k, q))
        y, D, free = vio.dstrobe(p, z)
        print(
            "integrator, %-2s: (%.12f, %.12f), trace %.12f, zero-free %s, difference from the closed form %.1e"
            % (name, *z, D[0, 0] + D[1, 1], free, max(abs(z[i] - state(b, k, q)[i]) for i in (0, 1)))
        )
    bx = brentq(lambda q: kappa_pf(q) - kappa_1(q), 0.5, 0.63)
    print(
        "beta_x = %.7f, kappa there %.7f; beta_pf(2) = %.10f; beta_s = %.6f; kappa_1(2/pi) = %.6f"
        % (bx, kappa_pf(bx), beta_pf(2.0), BETA_S, kappa_1(2 / PI))
    )


if __name__ == "__main__":
    main()
