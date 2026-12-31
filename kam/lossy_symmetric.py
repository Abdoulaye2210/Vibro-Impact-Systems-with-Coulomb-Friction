#!/usr/bin/env python3
"""Closed form of the symmetric locked motions with restitution coefficient e = e_r < 1 (no viscous damping).
K = pi (1 + e)/(1 - e), K sin(phi) - 2 cos(phi) = kappa + pi beta K/2, W = e (2 sin(phi) - pi beta)/(1 - e) (departure speed),
half-period matrix M with det M = e^2 and
tr M = 1 + e - e (2 sin(phi) + pi cos(phi) + e pi (cos(phi) - beta))/W;  smallest speed m = W + sin(phi) - sin(a) - beta (pi - a - phi).
"""

from mpmath import mp, mpf, pi, sin, cos, asin, acos, sqrt, atan2, findroot

mp.dps = 30


def motion(b, k, e, sign=1):
    K = pi * (1 + e) / (1 - e)
    r = sqrt(K * K + 4)
    q = (k + pi * b * K / 2) / r
    d = atan2(2, K)
    ph = d + (asin(q) if sign > 0 else pi - asin(q))
    W = e * (2 * sin(ph) - pi * b) / (1 - e)
    tr = 1 + e - e * (2 * sin(ph) + pi * cos(ph) + e * pi * (cos(ph) - b)) / W
    a = acos(b)
    m = W + sin(ph) - sin(a) - b * (pi - a - ph)
    return ph, W, tr, m, q


if __name__ == "__main__":
    b, k = mpf(2) / 5, mpf(2)
    from cap_circle import f_flight
    import math

    for e in (0.99, 0.9, 0.7, 0.5, 0.3, 0.2, 0.15):
        ph, W, tr, m, q = motion(b, k, mpf(e))
        th, u = f_flight(float(ph), float(W), 0.4, 2.0, 1.0)
        l = [(tr + s * sqrt(tr * tr - 4 * mpf(e) ** 2 + 0j)) / 2 for s in (1, -1)]
        print(
            "e %.2f phi %.8f W %.8f  check: time - pi %.1e, e u - W %.1e; tr M %.8f; multipliers of Phi %s; smallest speed %.6f"
            % (e, ph, W, th - math.pi, e * u - float(W), tr, ", ".join(mp.nstr(z * z, 7) for z in l), m)
        )
    pf = findroot(lambda e: motion(b, k, e)[2] + 1 + e * e, 0.63)
    print("pitchfork e =", mp.nstr(pf, 15))
    print(
        "focus below e =",
        mp.nstr(findroot(lambda e: motion(b, k, e)[2] + 2 * e, 0.367), 12),
        " node again below",
        mp.nstr(findroot(lambda e: motion(b, k, e)[2] - 2 * e, 0.158), 12),
    )
    for name, b, k in (("reference", mpf(2) / 5, mpf(2)), ("display", mpf(3) / 10, mpf(10))):
        B = pi * b / 2
        K = (k * B + sqrt(k * k + 4 * B * B - 4)) / (1 - B * B)
        ef = (K - pi) / (K + pi)
        ph, W, tr, m, q = motion(b, k, ef + mpf(10) ** (-18))
        print(
            "%s point: fold of S1 and S2 at K = %s, e = %s; there phi %s, W %s, tr M %s, smallest speed inside the flight %s, phi < pi - a: %s"
            % (
                name,
                mp.nstr(K, 10),
                mp.nstr(ef, 12),
                mp.nstr(ph, 8),
                mp.nstr(W, 8),
                mp.nstr(tr, 8),
                mp.nstr(m, 8),
                ph < pi - acos(b),
            )
        )
        for e in (0.999, 0.99, 0.95, 0.9, 0.8, 0.75, 0.72, 0.7126):
            if e > ef:
                r1 = motion(b, k, mpf(e))
                r2 = motion(b, k, mpf(e), -1)
                print(
                    "   e %.4f  S1: W %.5f tr %.5f min speed %.5f   S2: phi %.5f W %.5f tr %.5f min speed %.5f   1+e^2 %.5f"
                    % (e, r1[1], r1[2], r1[3], r2[0], r2[1], r2[2], r2[3], 1 + e * e)
                )
