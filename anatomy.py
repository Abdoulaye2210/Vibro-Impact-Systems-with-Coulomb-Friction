"""The four regimes of Theorem 4.5 in the state space at the reference point (Figure 39 and Section 4.4).

For the states of a grid the program finds what the motion does during the first period: (a) no velocity zero, (b) reversals only,
(c) a rest in the gap, (d) an accumulation of impacts that is completed.  It checks that the determinant of D Phi is 1 in (a), the
product over the reversals in (b) and 0 in (c) and (d).  Run:  python3 anatomy.py"""

import math
import sys

import numpy as np
import vio
from grid import centers
from numba import njit, prange


@njit(cache=True, parallel=True)
def regimes(p, xs, vs):
    T = 2 * math.pi / p[1]
    kind, det = np.empty((len(vs), len(xs)), np.int8), np.empty((len(vs), len(xs)))
    for i in prange(len(vs)):
        n, log = np.zeros(8), np.zeros((0, 4))
        for j in range(len(xs)):
            D = np.eye(2)
            n[:] = 0.0
            n[6] = n[7] = 1e300
            vio.core(p, 0.0, xs[j], vs[i], T, D, n, log)
            det[i, j] = D[0, 0] * D[1, 1] - D[0, 1] * D[1, 0]
            kind[i, j] = (
                3
                if n[vio.CHATTER] > 0
                else (2 if n[vio.REST] + n[vio.WALL] > 0 else (1 if n[vio.REVERSAL] > 0 else 0))
            )
    return kind, det


def main(nx=1400, nv=1540):
    p = vio.par(0.4, 2.0)
    xs, vs = centers(-1, 1, nx), centers(-2.2, 2.2, nv)
    kind, det = regimes(p, xs, vs)
    print("reference point, %d x %d states, |x| <= 1, |v| <= 2.2, first period:" % (nx, nv))
    for c, name in enumerate(
        ("(a) no velocity zero", "(b) reversals only", "(c) rest in the gap", "(d) completed accumulation of impacts")
    ):
        d = det[kind == c]
        print(
            "   %-40s %5.1f percent, det D Phi between %.6g and %.6g"
            % (name, 100 * (kind == c).mean(), d.min(), d.max())
        )
    print("bound for one reversal (F - f)/(F + f) = %.6f" % (0.6 / 1.4))
    m = vs < 0
    print("states with v < 0 whose velocity vanishes within one period: %.0f percent" % (100 * (kind[m] > 0).mean()))
    print(
        "edge of the times of the first zero: sin a + beta (pi - a) = %.4f"
        % (math.sin(math.acos(0.4)) + 0.4 * (math.pi - math.acos(0.4)))
    )


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
