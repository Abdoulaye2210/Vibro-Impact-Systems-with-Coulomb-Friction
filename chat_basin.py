"""The completed accumulation of impacts of Figure 4 at the reference point.

The solution that starts at t = -1.1 from (0.95, 0.30): speeds of the impacts, their ratios against the limit sqrt((|c| - f)/(|c| + f)) at the
time of accumulation, and the time of the release; then the area of the states at t = -1.1 that come to rest on the right wall in the
same way.  Run:  python3 chat_basin.py"""

import math

import numpy as np
import vio
from grid import centers
from numba import njit, prange


@njit(cache=True, parallel=True)
def basin(p, t0, xs, vs, t1):
    """1 where the motion completes an accumulation on the right wall before t1 without a rest or a reversal in the gap before the last impacts"""
    out = np.zeros((len(vs), len(xs)), np.int8)
    for i in prange(len(vs)):
        for j in range(len(xs)):
            D, n, log = np.zeros((2, 2)), np.zeros(8), np.zeros((400, 4))
            n[6] = n[7] = 1e300
            x, v, m = vio.core(p, t0, xs[j], vs[i], t1, D, n, log)
            if n[vio.CHATTER] > 0 and x == p[4] and n[vio.LEFT] == 0:
                out[i, j] = 1
    return out


def end_time(t, w, f):
    """time of accumulation after an impact on the right wall at the time t with the small speed w: the excursions that follow last
    w/(c + f) + w'/(c - f), w' = q w, and form a geometric series with the ratio q (F = omega = 1)"""
    c = math.cos(t)
    q = math.sqrt((c - f) / (c + f))
    return t + w * (1 / (c + f) + q / (c - f)) / (1 - q)


def main():
    p = vio.par(0.4, 2.0)
    ev = vio.events(p, -1.1, (0.95, 0.30), 2.5)
    hits = [(t, abs(v)) for t, k, x, v in ev if k == vio.RIGHT]
    end = end_time(*hits[-1], 0.4)
    c = math.cos(end)
    lim = math.sqrt((c - 0.4) / (c + 0.4))
    print(
        "accumulation at t = %.5f with %d impacts resolved, force %.3f there, limit of the ratios %.6f"
        % (end, len(hits), c, lim)
    )
    r = [b[1] / a[1] for a, b in zip(hits, hits[1:])]
    print(
        "ratios of the speeds: first %.3f, then %s, last four %s"
        % (r[0], " ".join("%.4f" % q for q in r[1:5]), " ".join("%.6f" % q for q in r[-5:-1]))
    )
    go = [v for t, k, x, v in ev if k == vio.WALL][0]
    print("release from the wall at the phase %.6f (pi - arccos(f/F) = %.6f)" % (go, math.pi - math.acos(0.4)))
    m = 1200
    a, b, d, e = 0.2, 1.0, -1.2, 1.2
    k = basin(p, -1.1, centers(a, b, m), centers(d, e, m), 1.98)
    i, j = np.nonzero(k)
    print(
        "states at t = -1.1 brought to rest on the right wall in this way: area %.4f, x from %.3f, v between %.3f and %.3f"
        % (
            k.mean() * (b - a) * (e - d),
            centers(a, b, m)[j].min(),
            centers(d, e, m)[i].min(),
            centers(d, e, m)[i].max(),
        )
    )


if __name__ == "__main__":
    main()
