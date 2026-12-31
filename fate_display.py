"""The fate of the initial states at the display point (beta, kappa) = (0.3, 10) (Section 12.4, Figure 26).

880 x 960 states of the box |x| <= 5, |v| <= 6.6 are followed for up to 600 periods.  Run:  python3 fate_display.py"""

import math
import sys
import time

import numpy as np
import vio
from grid import NAMES, centers, classify, shares


def main(nx=880, nv=960):
    t = time.time()
    b, k = 0.3, 10.0
    p = vio.par(b, k)
    kind, _ = classify(p, centers(-5, 5, nx), centers(-6.6, 6.6, nv), 600, 400)
    s = shares(kind)
    print("display point, %d x %d states of |x| <= 5, |v| <= 6.6, 600 periods:" % (nx, nv))
    for name, q in zip(NAMES, s):
        print("   %-34s %.3f percent" % (name, 100 * q))
    print("area of the states without velocity zero: %.2f (%.0f s)" % (s[0] * 132, time.time() - t))
    C = math.sqrt(1 - (math.pi * b / 2) ** 2)
    ph = math.asin(math.pi * b / 2)
    # state at the time 0 of the sliding motion about the center 0, from its closed form
    v = b * (math.pi / 2 - ph)
    y = np.array([0.0, v])
    for _ in range(60):
        y = vio.strobe(p, y)
    _, D, _ = vio.dstrobe(p, y)
    ev = sorted(np.linalg.eigvals(D).real)
    x = np.linspace(0, 2 * math.pi, 2001)[1:]
    q = vio.path(p, 0.0, y, x)[:, 0]
    mid = 0.5 * (q.max() + q.min())
    print(
        "sliding family: stroboscopic points (center %+.4f, %.4f), centers up to %.3f, swing %.3f, multiplier %.4f (closed form %.4f)"
        % (y[0] - mid, y[1], k / 2 - C, q.max() - q.min(), ev[0], ((C - b) / (C + b)) ** 2)
    )


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
