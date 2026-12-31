"""Table 3: the first Birkhoff coefficient of S1 from the jet (60 digits) and measured on orbits of the reduced map.

For the measurement the rotation angles and the actions of orbits close to S1 are computed, and the quotient (theta(I) - theta_N)/I is
extrapolated to I = 0 with two orbits.  Run:  python3 twist_sym.py"""

import mpmath as mp
from twist_num import b1_jet, measure, setup

POINTS = (
    ("0.50", "2", 0.0028),
    ("0.55", "2", 0.0028),
    ("0.60", "2", 0.008),
    ("0.45", "3.5", 0.015),
    ("0.20", "8", 0.06),
)


def main():
    print("(beta, kappa)    theta_N     b1 from the jet     b1 from two orbits   actions of the orbits")
    for b, k, d in POINTS:
        th, b1 = b1_jet(b, k, "S1")
        data = setup(b, k, "S1")
        q = [measure(float(b), float(k), "S1", x, data=data) for x in (d, d / 2)]
        s = [(p[0] - float(th)) / p[1] for p in q]
        i1, i2 = q[0][1], q[1][1]
        est = (s[1] * i1 - s[0] * i2) / (i1 - i2)
        print(
            "(%s, %s)   %s   %s      %.6f          %.2e, %.2e" % (b, k, mp.nstr(th, 7), mp.nstr(b1, 10), est, i1, i2)
        )


if __name__ == "__main__":
    main()
