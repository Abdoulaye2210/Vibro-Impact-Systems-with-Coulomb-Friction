"""Table 4: rotation number and first Birkhoff coefficient of the asymmetric motion A along its branch at kappa = 2, from the jet
of the return map in 60-digit arithmetic, and the fits on orbits quoted in Section 8.5, Appendix S.1 (test 5) and
Appendix F.1.  Run:  python3 twist_A.py"""

import math

import mpmath as mp
import numpy as np
from twist_num import b1_jet, fit


def main():
    print("f/F        rotation number    b1")
    for b in ("0.37", "0.38", "0.39", "0.3998", "0.4000", "0.40003", "0.4002", "0.41", "0.42"):
        th, b1 = b1_jet(b, "2", "A")
        print("%-8s   %.5f            %s" % (b, float(th) / (2 * math.pi), mp.nstr(b1, 6)))
    c, I = fit(0.4, 2.0, "A", np.sqrt(2 * np.array([1.1e-6, 4e-6, 1e-5, 1.8e-5, 3e-5, 4.6e-5])), 3)
    print(
        "reference point, six orbits with actions from %.1e to %.1e: b1 = %.3f, b2 = %.3e"
        % (I.min(), I.max(), c[0], c[1])
    )
    for b, top in ((0.42, 6e-5), (0.44, 1.2e-4)):
        c, I = fit(b, 2.0, "A", np.sqrt(2 * np.linspace(0.05, 1, 8) * top), 5)
        print("beta = %.2f, eight orbits with actions up to %.1e: b1 = %.3f, b2 = %.0f" % (b, I.max(), c[0], c[1]))


if __name__ == "__main__":
    main()
