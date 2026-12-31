"""The smaller alignment index (SALI) around the island of A at the reference point (Figure 17, Appendix U.9).

Two tangent vectors are carried along each orbit for 1,000 periods; the index is the smaller one of the norms of the sum and of the
difference of the normalized vectors.  The map is written to data/sali.npz.  Run:  python3 sali_map.py"""

import math
import os

import numpy as np
import vio
from grid import centers
from numba import njit, prange

HERE = os.path.dirname(os.path.abspath(__file__))


@njit(cache=True, parallel=True)
def sali(p, xs, vs, n):
    """-1 where the velocity vanishes within n periods"""
    T = 2 * math.pi / p[1]
    out = np.empty((len(vs), len(xs)))
    for i in prange(len(vs)):
        D, c, log = np.eye(2), np.zeros(8), np.zeros((0, 4))
        for j in range(len(xs)):
            x, v = xs[j], vs[i]
            a, b, s, q = 1.0, 0.0, 0.0, 1.0
            c[:] = 0.0
            c[6] = c[7] = 1e300
            res = 0.0
            for _ in range(n):
                D[0, 0] = D[1, 1] = 1.0
                D[0, 1] = D[1, 0] = 0.0
                x, v, _ = vio.core(p, 0.0, x, v, T, D, c, log)
                if c[6] < 1e299:
                    res = -1.0
                    break
                a, b = D[0, 0] * a + D[0, 1] * b, D[1, 0] * a + D[1, 1] * b
                s, q = D[0, 0] * s + D[0, 1] * q, D[1, 0] * s + D[1, 1] * q
                r = math.hypot(a, b)
                a, b = a / r, b / r
                r = math.hypot(s, q)
                s, q = s / r, q / r
            if res == 0.0:
                res = min(math.hypot(a - s, b - q), math.hypot(a + s, b + q))
            out[i, j] = res
    return out


def main(nx=640, nv=420, n=1000):
    p = vio.par(0.4, 2.0)
    x, v = centers(0.005, 0.205, nx), centers(0.497, 0.607, nv)
    q = sali(p, x, v, n)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    np.savez_compressed(os.path.join(HERE, "data", "sali.npz"), x=x, v=v, sali=q.astype(np.float32))
    ok = q >= 0
    i, j = abs(v - 0.5419433068).argmin(), abs(x - 0.1002798898).argmin()
    print("%d x %d states, %d periods: the velocity vanishes for %.0f percent" % (nx, nv, n, 100 * (~ok).mean()))
    print(
        "index next to A: %.2f; quantiles of log10 of the index in the island (5, 50, 95 percent): %s"
        % (q[i, j], " ".join("%.2f" % s for s in np.quantile(np.log10(np.maximum(q[ok], 1e-16)), (0.05, 0.5, 0.95))))
    )


if __name__ == "__main__":
    main()
