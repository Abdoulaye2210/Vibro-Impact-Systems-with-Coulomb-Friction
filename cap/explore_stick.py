"""Where the stick map has an invariant interval with the events R, L, R, reversal, stick (floating point, no part of a proof).

For a grid of parameter points the program prints the interval [Gamma(c), Gamma^2(c)], whether the sequence of events is the same on
all of it, the smallest odd period found among 3, 5 and 7, and the mean of log|Gamma'| along 10^5 iterates.
Run:  python3 explore_stick.py"""

import numpy as np
from stick_float import critical, periodic_points
from stickmap import gamma, orbit
from vio import par


def look(beta, kappa, grid=4000):
    p = par(beta, kappa)
    c, m = critical(p, p[3])
    top = gamma(p, m)[0]
    if not (m < c < top and top > gamma(p, top)[0]):
        return None
    same = all(gamma(p, s)[2:] == (3, 3, 1) for s in np.linspace(m, top, 2001))
    odd = 0
    if same:
        for n in (3, 5, 7):
            if periodic_points(p, m, top, n, grid):
                odd = n
                break
    return c, m, top, same, odd, orbit(p, c, 100_000, 1000)[1]


def main():
    print(" beta  kappa   critical point     [Gamma(c), Gamma^2(c)]    one sequence  odd period  mean of log|Gamma'|")
    for kappa in (1.9, 2.0, 2.1, 2.2):
        for beta in np.arange(0.36, 0.445, 0.01):
            try:
                q = look(float(beta), kappa)
            except ValueError:
                q = None
            if q is None:
                print("%5.2f  %4.1f   no such interval" % (beta, kappa))
            else:
                print(
                    "%5.2f  %4.1f   %.8f   [%.6f, %.6f]    %-5s         %-4s        %+.3f"
                    % (beta, kappa, *q[:3], q[3], q[4] or "none", q[5])
                )


if __name__ == "__main__":
    main()
