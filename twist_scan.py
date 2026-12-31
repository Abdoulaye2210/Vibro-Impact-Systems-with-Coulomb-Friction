"""The first Birkhoff coefficient of A along the whole branch at kappa = 2 (Figure 15(a), (b)): its pole, where the rotation number is
1/3, its zero and the resonance of order four.

The values are written to data/twist_branch.npz.  Run:  python3 twist_scan.py"""

import math
import os

import asym_closed as ac
import mpmath as mp
import numpy as np
from scipy.optimize import brentq
from twist_num import b1_jet

HERE = os.path.dirname(os.path.abspath(__file__))


def rotation(b):
    return math.acos(ac.trace(b, ac.rho_of(b, 2.0)) / 2) / (2 * math.pi)


def main():
    b = np.concatenate([np.linspace(0.348, 0.3785, 60), np.linspace(0.3798, 0.465, 150)])
    rows = [(x, *(float(v) for v in b1_jet("%.10f" % x, "2", "A"))) for x in b]
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    np.savez(
        os.path.join(HERE, "data", "twist_branch.npz"),
        beta=b,
        theta=np.array([r[1] for r in rows]),
        b1=np.array([r[2] for r in rows]),
    )
    print(
        "rotation number 1/3 (pole of b1) at beta = %.10f, 1/4 at beta = %.10f"
        % (
            brentq(lambda x: rotation(x) - 1 / 3, 0.36, 0.40, xtol=1e-14),
            brentq(lambda x: rotation(x) - 0.25, 0.40, 0.44, xtol=1e-14),
        )
    )
    f = lambda x: b1_jet(x, "2", "A")[1]
    z = mp.findroot(f, (mp.mpf("0.40002"), mp.mpf("0.40003")), solver="secant", tol=mp.mpf(10) ** -30)
    d = (f(z + mp.mpf("1e-8")) - f(z - mp.mpf("1e-8"))) / mp.mpf("2e-8")
    print("b1 vanishes at beta = %s with the slope %s" % (mp.nstr(z, 20), mp.nstr(d, 8)))
    neg = [r[0] for r in rows if r[2] < 0]
    pos = [r[0] for r in rows if r[2] > 0]
    print(
        "on the grid b1 is negative for beta <= %.4f, positive from %.4f to %.4f, negative from %.4f on"
        % (max(x for x in neg if x < 0.379179), min(pos), max(pos), min(x for x in neg if x > 0.39))
    )


if __name__ == "__main__":
    main()
