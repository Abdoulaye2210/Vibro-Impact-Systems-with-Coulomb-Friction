"""The symmetric locked motion with three crossings of the gap per half period at (beta, kappa) = (0.005, 0.8) (Proposition 6.4).

Krawczyk test for the half-period map sigma(z) = -phi_{0 -> pi}(z) on a box of half-side 1e-10.  Run:  python3 cap_three_crossings.py
"""

import time

from fmtexact import interval
from vmap import System, approx_fixed, arb, krawczyk, trace


def main():
    t = time.time()
    S = System("0.005", "0.8", half=True)
    print("(beta, kappa) = (0.005, 0.8), F = omega = 1, l = -0.4, r = 0.4; half-period map; 200 bits")
    z = approx_fixed(S, (0.2569718048, 1.1761381843), sign=-1)
    J, fix, ev = krawczyk(S, z, "1e-10", sign=-1)
    q = ev[0]
    if q.walls != [1, -1, 1]:
        raise ArithmeticError("three impacts: right, left, right wall")
    print("fixed point z_3 of sigma in %s x %s" % (interval(fix[0], 12), interval(fix[1], 11)))
    for s, a, v in zip(q.walls, q.times, q.speeds):
        print(
            "   impact on the %s wall at a time in %s with a speed in %s"
            % ("right" if s > 0 else "left", interval(a.b, 7), interval(abs(v.b), 6))
        )
    tr, det = trace(J), J[0][0] * J[1][1] - J[0][1] * J[1][0]
    print("trace of D sigma in %s, determinant in %s" % (interval(tr, 9), interval(det, 9)))
    if not det.contains(1):
        raise ArithmeticError("determinant")
    T = tr * tr - 2
    print(
        "trace of D Phi in %s (with the determinant 1), in %s (with the enclosure of the determinant)"
        % (interval(T, 8), interval(tr * tr - 2 * det, 8))
    )
    if not abs(T) < 2:
        raise ArithmeticError("the motion is not elliptic")
    print("rotation number of D Phi in %s" % interval((T / 2).acos() / (2 * arb.pi()), 6))
    print("all tests passed; %.2f s" % (time.time() - t))


if __name__ == "__main__":
    main()
