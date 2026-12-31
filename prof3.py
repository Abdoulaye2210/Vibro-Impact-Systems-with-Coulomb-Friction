"""Rotation angle against the action across the island of A for five values of the friction at kappa = 2 (Figure 15(c)).

For each friction, orbits of the return map G are started at increasing distances from A; the program prints the change of the rotation
angle, where the largest angle is taken, and writes the profiles to data/twist_profiles.npz.  Orbits locked in an island chain, whose
rotation number is rational, are left out.  Run:  python3 prof3.py"""

import math
import os
from fractions import Fraction

import numpy as np
from twist_num import measure, setup

HERE = os.path.dirname(os.path.abspath(__file__))


def locked(th):
    x = th / (2 * math.pi)
    return abs(float(Fraction(x).limit_denominator(60)) - x) < 1e-9


def main():
    out = {}
    for b in (0.390, 0.395, 0.400, 0.405, 0.410):
        data = setup(b, 2.0, "A")
        rows = []
        for d in np.linspace(0.002, 0.06, 59):
            q = measure(b, 2.0, "A", d, n=20_000, data=data)
            if q is None:
                break
            if not locked(q[0]):
                rows.append((q[1], q[0] - data[4]))
        r = np.array(rows)
        out["beta_%.3f" % b] = r
        i = r[:, 1].argmax()
        print(
            "beta = %.3f: %d orbits up to the action %.2e; largest angle theta + %.3e at the action %.2e; at the edge theta %+.4f"
            % (b, len(r), r[-1, 0], r[i, 1], r[i, 0], r[-1, 1])
        )
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    np.savez(os.path.join(HERE, "data", "twist_profiles.npz"), **out)
    # the largest angle at the reference point, on a fine grid of actions
    data = setup(0.4, 2.0, "A")
    I0 = np.arange(4, 26) * 5e-8
    q = [measure(0.4, 2.0, "A", math.sqrt(2 * x), data=data) for x in I0]
    i = int(np.argmax([p[0] for p in q]))
    print(
        "reference point, spacing 5e-8 of the actions: the angle is largest at the action %.2e and exceeds theta by %.3e"
        % (q[i][1], q[i][0] - data[4])
    )


if __name__ == "__main__":
    main()
