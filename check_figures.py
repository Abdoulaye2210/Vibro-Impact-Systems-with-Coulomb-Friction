"""The states, traces, determinants and event times that the captions of the figures quote, computed again with the integrator vio.py.

Every line shows the value of the caption and the new value; the program stops at the first disagreement.  Run:  python3 check_figures.py
"""

import math

import asym_closed as ac
import numpy as np
import vio

T = 2 * math.pi
REF, DISPLAY = vio.par(0.4, 2.0), vio.par(0.3, 10.0)
COUNT = [0]


def check(name, value, printed, digits):
    ok = abs(value - printed) <= 0.5000001 * 10.0**-digits
    print("%-74s %.*f   caption %.*f   %s" % (name, digits, value, digits, printed, "ok" if ok else "DIFFERENT"))
    COUNT[0] += 1
    assert ok, name


def hits(p, z, t1, kinds=(vio.RIGHT, vio.LEFT)):
    return [(t, k, v) for t, k, x, v in vio.events(p, 0.0, z, t1) if k in kinds]


def first_zero(p, z, periods):
    return vio.flow(p, 0.0, z, periods * T)[2][6] / T


def main():
    A = vio.newton(REF, ac.state(0.4, 2.0, -ac.rho_of(0.4, 2.0)))
    # the locked motion A
    h = hits(REF, A, T)
    check("orbit of A: impact on the right wall", h[0][0], 1.099, 3)
    check("orbit of A: impact on the left wall", h[1][0], 3.516, 3)
    check("orbit of A: x at t = 0", A[0], 0.100280, 6)
    check("orbit of A: velocity at t = 0", A[1], 0.541943, 6)
    q = vio.path(REF, 0.0, A, np.linspace(0, T, 200_001)[1:])
    check("orbit of A: smallest speed", abs(q[:, 1]).min(), 0.089, 3)
    # the four regimes
    for z, name, det, digits in (((0.3675, 0.1059), "(a)", 1.0, 2), ((-0.1559, 1.6164), "(b)", 0.43, 2)):
        _, D, n = vio.flow(REF, 0.0, z, T)
        check("four regimes %s: determinant" % name, np.linalg.det(D), det, digits)
        if name == "(a)":
            check("four regimes (a): number of impacts", n[0] + n[1], 3, 0)
    check(
        "four regimes (b): time of the reversal in periods",
        hits(REF, (-0.1559, 1.6164), T, (vio.REVERSAL,))[0][0] / T,
        0.481,
        3,
    )
    check(
        "four regimes (c): time of the release in periods",
        hits(REF, (0.7421, 0.8611), T, (vio.REST,))[0][2] / T,
        0.315,
        3,
    )
    check(
        "four regimes (d): time of the release from the wall in periods",
        hits(REF, (0.2502, -1.7308), T, (vio.WALL,))[0][2] / T,
        0.815,
        3,
    )
    # solutions
    p = vio.params(0.55, 1.0, 0.4, -1.0, 1.0)
    ev = vio.events(p, 0.0, (0.0, 1.5), 4 * T)
    check("two solutions (a): impacts", sum(k in (vio.RIGHT, vio.LEFT) for _, k, _, _ in ev), 2, 0)
    check("two solutions (a): reversals", sum(k == vio.REVERSAL for _, k, _, _ in ev), 1, 0)
    check("two solutions (a): begin of the first rest", next(t for t, k, _, _ in ev if k == vio.REST), 4.283, 3)
    p = vio.params(1.2, 1.0, 0.4, -1.0, 1.0)
    for v, t, w in ((0.95, 1.410, 1.570), (1.00, 1.367, 1.628)):
        e = hits(p, (-0.95, v), T)[0]
        check("two solutions (b): impact from (-0.95, %.2f), time" % v, e[0], t, 3)
        check("two solutions (b): impact from (-0.95, %.2f), speed" % v, abs(e[2]), w, 3)
    # accumulation of impacts
    ev = vio.events(REF, -1.1, (0.95, 0.30), 2.5)
    t = next(q[0] for q in ev if q[1] == vio.CHATTER)
    check("accumulation of impacts: time", t, 0.96164, 5)
    check("accumulation of impacts: force", math.cos(t), 0.572, 3)
    check("accumulation of impacts: release", next(q[3] for q in ev if q[1] == vio.WALL), 1.982313, 6)
    # phenomenon and display point
    check(
        "display point: first velocity zero from (0.239, 1.998), in periods",
        first_zero(DISPLAY, (0.239, 1.998), 10),
        4.42,
        2,
    )
    e = hits(DISPLAY, (0.239, 1.998), 10 * T)
    check("display point: impacts before this zero", sum(q[0] < 4.42 * T for q in e), 8, 0)
    check("display point: the last impact, in periods", e[-1][0] / T, 4.79, 2)
    for z in ((2.60, 3.10), (1.60, 3.40)):
        assert first_zero(DISPLAY, z, 5000) > 5000
        print("display point: no velocity zero from (%.2f, %.2f) in 5000 periods" % z)
    C = math.sqrt(1 - (math.pi * 0.15) ** 2)
    check(
        "display point: velocity of the sliding family at t = 0",
        0.3 * (math.pi / 2 - math.asin(0.15 * math.pi)),
        0.3240,
        4,
    )
    check("display point: swing of the sliding family", 2 * C, 1.764, 3)
    # threshold
    p = vio.params(0.62, 1.0, 0.4, -1.0, 1.0)
    b, k = 0.4 / 0.64, 2.0 / 0.64
    z = np.array(ac.state_S(b, k)) * 0.64
    check("below the threshold: first velocity zero, in periods", first_zero(p, z, 10), 1.88, 2)
    # islands and motions near A
    check(
        "just outside the island of A: first velocity zero, in periods",
        first_zero(REF, (0.165477, 0.570863), 60),
        21.67,
        2,
    )
    check(
        "motion near A, d = 0.019: first velocity zero, in periods", first_zero(REF, A + (0.0, 0.019), 200), 99.73, 2
    )
    for d in (0.0, 0.005, 0.012):
        assert first_zero(REF, A + (0.0, d), 800) > 800
    print("motions near A, d = 0, 0.005, 0.012: no velocity zero in 800 periods")
    # fates
    for z in ((0.50, 1.50), (-0.22, 1.86)):
        assert first_zero(REF, z, 60) < 60
    assert first_zero(REF, (0.06, 0.53), 5000) > 5000
    # larger forcing
    for F, z, w, det in (
        (3.0, (0.406442, -0.670759), (-0.4839, 0.5868), 0.578452),
        (3.0, (0.199179, -1.400233), (11.7181, 0.0473), 0.554845),
        (1.5, (0.627567, -0.118384), (-0.6621, 0.3741), 0.578301),
        (4.5, (0.215619, -0.829305), (-0.2602, 0.7013), 0.559479),
        (6.0, (0.026747, -0.481606), (-0.3327, 0.6539), 0.538276),
        (12.0, (0.474484, -0.910229), (-0.7543, 0.2362), 0.624716),
    ):
        p = vio.params(F, 1.0, 0.4, -1.0, 1.0)
        y = vio.newton(p, z)
        _, D, _ = vio.flow(p, 0.0, y, T)
        check("F = %.1f: x at t = 0" % F, y[0], z[0], 6)
        check("F = %.1f: velocity at t = 0" % F, y[1], z[1], 6)
        check("F = %.1f: determinant" % F, np.linalg.det(D), det, 6)
        m = sorted(np.linalg.eigvals(D), key=lambda q: -abs(q))
        if abs(m[0].imag) > 0:
            check("F = %.1f: multiplier, real part" % F, m[0].real, w[0], 4)
            check("F = %.1f: multiplier, imaginary part" % F, abs(m[0].imag), w[1], 4)
        else:
            check("F = %.1f: larger multiplier" % F, m[0].real, w[0], 4)
            check("F = %.1f: smaller multiplier" % F, m[1].real, w[1], 4)
    # residue of S2
    check("residue of S2 at the reference point", (2 - ac.trace_S(0.4, 2.0, 2)) / 4, -333.5, 1)
    print("%d numbers agree with the captions" % COUNT[0])


if __name__ == "__main__":
    main()
