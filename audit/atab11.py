"""Last column of Table 26 and the mean in Section 12: mean of log|slope| of the stick map along long orbits of the critical value."""

import numpy as np, aud as A, time
from scipy.optimize import brentq

t0 = time.time()
N = globals().get("NPTS", 10**7)
for b, k, c, lam in (
    (0.40, 2.0, -0.6003845883, 0.345),
    (0.41, 2.0, -0.5388109248, 0.363),
    (0.39, 2.1, -0.5658810839, 0.314),
    (0.38, 2.0, -0.7189380485, 0.449),
    (0.39, 2.0, -0.6603127260, -0.869),
    (0.38, 2.1, -0.6256187335, -0.660),
):
    p = A.par(b, k)
    G = lambda s: A.gamma_orbit(p, s, 1)[0][0]
    d = lambda s, q=2e-5: (8 * (G(s + q) - G(s - q)) - (G(s + 2 * q) - G(s - 2 * q))) / (12 * q)
    cs = brentq(d, c - 0.01, c + 0.01, xtol=1e-13)
    s = G(cs)
    n = N
    m, e = A.gamma_mean(p, s, 1000, n // 1000)
    one = m[:1000].mean()
    q = m.reshape(-1, m.size // 10).mean(1)
    print(
        "(%.2f, %.1f): c* %.10f; mean over the first 10^6 points %.4f, over %.0e points %.5f, ten parts from %.4f to %.4f; table %.3f; stretches of 1,000 points among the first 200: %.3f to %.3f; %.0f s"
        % (b, k, cs, one, n, m.mean(), q.min(), q.max(), lam, m[:200].min(), m[:200].max(), time.time() - t0),
        flush=True,
    )
