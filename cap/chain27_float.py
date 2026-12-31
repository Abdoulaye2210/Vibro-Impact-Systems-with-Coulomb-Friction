"""Floating-point search for the orbits of period seven near A and A' at the reference point (no part of a proof).

Newton's method for Phi^7 is started on circles around A; the distinct orbits of minimal period seven are printed with their traces, and
the image under the half-period map gives those near A'.  Run:  python3 chain27_float.py"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import vio

A = (0.1002798898, 0.5419433068)


def search(p, center, radii=(0.018, 0.022, 0.026, 0.03, 0.034, 0.038), angles=40):
    found = []
    for r in radii:
        for k in range(angles):
            t = 2 * math.pi * k / angles
            z = np.array([center[0] + r * math.cos(t), center[1] + r * math.sin(t)])
            if not vio.dstrobe(p, z, 7)[2]:
                continue
            try:
                z = vio.newton(p, z, 7)
            except np.linalg.LinAlgError:
                continue
            if not np.isfinite(z).all() or np.hypot(*(z - center)) > 0.06:
                continue
            y, D, free = vio.dstrobe(p, z, 7)
            if not free or abs(y - z).max() > 1e-12 or abs(vio.strobe(p, z) - z).max() < 1e-6:
                continue
            orb = [z]
            for _ in range(6):
                orb.append(vio.strobe(p, orb[-1]))
            if all(min(np.hypot(*(z - q)) for q in o[1]) > 1e-7 for o in found):
                found.append((np.trace(D), orb))
    return found


def main():
    p = vio.par(0.4, 2.0)
    a = vio.newton(p, A)
    b = vio.half(p, a)[0]
    print("A = (%.10f, %.10f), A' = (%.10f, %.10f)" % (*a, *b))
    for tr, orb in search(p, a):
        kind = "elliptic" if abs(tr) < 2 else "hyperbolic"
        print("orbit of period 7 near A, %s, trace %.6f:" % (kind, tr))
        for z in orb:
            w = vio.half(p, z)[0]
            print(
                "   (%.15f, %.15f) at the distance %.3f from A;  image under sigma (%.15f, %.15f)"
                % (*z, np.hypot(*(z - a)), *w)
            )


if __name__ == "__main__":
    main()
