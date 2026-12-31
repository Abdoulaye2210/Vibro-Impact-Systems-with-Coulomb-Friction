"""How long the velocity stays away from zero at the reference point (Section 12.3, Figure 24).

1. The share of the states of the box |x| <= 1, |v| <= 2.2 and of the window |x| <= 0.95, 0.25 <= v <= 1.4 whose velocity has not vanished
   after 1, 10, 100, ... periods.
2. The same count in the plane of the impact phase phi and E = W^2/2 with the reduced map: 2000 x 1400 points of 0 <= E <= 3.2.
Run:  python3 rest_grid.py"""

import math
import time

import numpy as np
import redmap
import vio
from grid import centers
from island_grids import life


def main():
    t = time.time()
    p = vio.par(0.4, 2.0)
    k = life(p, centers(-1, 1, 1000), centers(-2.2, 2.2, 1100), 400)
    print(
        "box, 1000 x 1100 states: share without velocity zero after n periods: "
        + ", ".join("%d: %.4f" % (n, (k >= n).mean()) for n in (1, 2, 5, 10, 20, 50, 100, 400))
    )
    k = life(p, centers(-0.95, 0.95, 1120), centers(0.25, 1.4, 840), 1200)
    print(
        "window, 1120 x 840 states:                                            "
        + ", ".join("%d: %.4f" % (n, (k >= n).mean()) for n in (1, 2, 5, 10, 20, 50, 100, 1000, 1200))
    )
    E = centers(0, 3.2, 1400)
    k = redmap.survive_grid(0.4, 2.0, centers(0, 2 * math.pi, 2000), np.sqrt(2 * E), 10_000)
    cell = 2 * math.pi * 3.2 / (2000 * 1400)
    a = lambda n: float((k >= n).sum()) * cell
    print(
        "impact plane, 2000 x 1400 points: area without velocity zero during n flights: "
        + ", ".join("%d: %.4f" % (n, a(n)) for n in (6, 20, 63, 1000, 10_000))
    )
    n = np.arange(20, 61, 2)
    s = np.polyfit(n, np.log([a(int(q)) - a(1000) for q in n]), 1)[0]
    print(
        "decay of the excess over the value for n = 1000 between n = 20 and 60: rate %.3f per flight, a factor e in %.1f periods; %.0f s"
        % (-s, -1 / s / 2, time.time() - t)
    )


if __name__ == "__main__":
    main()
