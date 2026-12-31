"""Which parameter points are suited for the homoclinic proof (floating point, no part of a proof).

For a grid of parameter points the program prints whether the saddle S1 exists, its unstable multiplier, and the homoclinic orbits with the
shortest excursion.  The points of Table 24 were chosen from such a list.  Run:  python3 explore_params.py"""

import math

import numpy as np
from hom_float import search


def kappa1(b):
    return (
        math.pi * math.sqrt(1 - b * b)
        + math.pi * b * (math.asin(b) - math.asin(math.pi * b / 2))
        - 2 * math.sqrt(1 - (math.pi * b / 2) ** 2)
    )


def kappa_pf(b):
    return 0.5 * (math.pi**2 - 4) * math.sqrt(1 - (math.pi * b / 2) ** 2)


def main():
    print(" beta  kappa   lambda_u   homoclinic orbits (eps, s_*, j0, jr)")
    for b in np.arange(0.36, 0.445, 0.01):
        for k in (1.8, 1.9, 2.0, 2.1, 2.2):
            if not kappa1(b) < k < kappa_pf(b) - 0.03:
                print("%5.2f  %4.1f   S1 is not a saddle, or its multiplier is close to 1" % (b, k))
                continue
            try:
                lam, F = search(round(b, 2), k, grid=1200)
            except (np.linalg.LinAlgError, ValueError):
                print("%5.2f  %4.1f   no saddle found" % (b, k))
                continue
            F.sort(key=lambda f: f[3] - f[2])
            print(
                "%5.2f  %4.1f   %8.6f   %s"
                % (b, k, lam, "; ".join("%+d %.6e %d %d" % f[:4] for f in F[:3]) if F else "none found")
            )


if __name__ == "__main__":
    main()
