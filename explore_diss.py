"""The attractors with velocity zeros (exploration for Section 12).

1. The multipliers of the sliding family from the integrator and from the closed form.
2. The states of the stick attractor at the reference point: the three arcs on which they lie and the events per period.
Run:  python3 explore_diss.py"""

import math

import numpy as np
import vio


def main():
    print("sliding family at kappa = 10: multiplier of the integrator and ((C - beta)/(C + beta))^2")
    for b in (0.1, 0.2, 0.3, 0.4, 0.5):
        p = vio.par(b, 10.0)
        C = math.sqrt(1 - (math.pi * b / 2) ** 2)
        z = np.array([0.0, b * (math.pi / 2 - math.asin(math.pi * b / 2))])
        y, D, n = vio.flow(p, 0.0, z, 2 * math.pi)
        print(
            "   beta = %.1f: %.8f  %.8f, return error %.1e, %d reversals"
            % (b, np.linalg.det(D), ((C - b) / (C + b)) ** 2, abs(y - z).max(), n[vio.REVERSAL])
        )
    p = vio.par(0.4, 2.0)
    z = np.array([1.0, 0.0])
    pts, ev = [], np.zeros(6)
    for k in range(30_000):
        z, _, n = vio.flow(p, 0.0, z, 2 * math.pi)
        if k >= 1000:
            pts.append(z)
            ev += n[:6]
    pts = np.array(pts)
    print(
        "stick attractor, 29,000 periods: x from %.4f to %.4f, v from %.4f to %.4f"
        % (*np.array([pts.min(0), pts.max(0)]).T.ravel(),)
    )
    vrel = math.sqrt(1 - 0.16) - 0.4 * math.acos(0.4)
    print("   share of the states on the line v = %.6f: %.4f" % (vrel, (abs(pts[:, 1] - vrel) < 1e-9).mean()))
    print(
        "   events per period: %.3f impacts right, %.3f left, %.3f reversals, %.3f rests in the gap"
        % tuple(ev[:4] / 29_000)
    )


if __name__ == "__main__":
    main()
