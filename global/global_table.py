"""Measure of the conservative set at beta = 0.1 for several gaps (table of the section on all resonances).

The pairs (phase, energy) of the departures without velocity zero during 3,000 flights are counted on grids of cells, weighted with the
duration of the first flight divided by pi.  The speeds between kappa/(7.5 pi) and kappa/(0.3 pi) are divided into zones around the resonances
k = 1, 3, 5, from kappa/((k + 1) pi) to kappa/((k - 1) pi) or kappa/(0.62 pi), and into two zones with coarser grids above and below them.
Much faster motions need more than 3,000 flights to slow down; they are not counted.
Run: python3 global_table.py [cells per side]
"""

import sys, time
import numpy as np
import gtools as gt

B, N = 0.1, int(sys.argv[1]) if len(sys.argv) > 1 else 600
print("   kappa   computed  leading term  with correction  quotients")
for k in (20.0, 50.0, 100.0, 200.0, 500.0):
    t = time.time()
    W = lambda q: k / (q * np.pi)
    zones = [(W(2), W(0.62)), (W(4), W(2)), (W(6), W(4)), (W(7.5), W(6)), (W(0.62), W(0.3))]
    tot = 0.0
    parts = []
    for i, (w0, w1) in enumerate(zones):
        n = N if i < 3 else N // 2
        e0, e1 = w0 * w0 / 2, w1 * w1 / 2
        de, dp = (e1 - e0) / n, 2 * np.pi / n
        L, th = gt.grid(-np.pi, dp, n, e0, de, n, B, k, 3000)
        a = float((th * (L >= 3000)).sum() * de * dp / np.pi)
        parts.append(a)
        tot += a
    ks = [q for q in (1, 3, 5) if q * np.pi * B < 2]
    lead = sum(4 / np.pi**2 * k**1.5 * gt.I(q * np.pi * B / 2) / q for q in ks)
    cor = sum(4 / np.pi**2 * k**1.5 * gt.I(q * np.pi * B / 2) / q * (1 + gt.c(q, B) / k) for q in ks)
    print(
        "%8.0f %10.1f %13.1f %16.1f %10.4f %.4f    zones %s, %.0f s"
        % (k, tot, lead, cor, tot / lead, tot / cor, " ".join("%.2f" % q for q in parts), time.time() - t),
        flush=True,
    )
