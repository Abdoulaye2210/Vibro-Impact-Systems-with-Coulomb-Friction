"""Area of the island near the friction threshold beta = 2/pi, compared with the law of the theorem on the conservative set near the threshold,
   Leb(Omega) ~ 24 sqrt(2)/(5 pi^2) kappa^(3/2) (2 - pi beta)^(5/4).
The area is that inside the loop of the unstable manifold of S2 (gtools.py).  The parameter is C = sqrt(1 - pi^2 beta^2/4), which is of the order
of the square root of the distance to the threshold."""

import numpy as np, gtools as gt

for k in (1.0, 2.0, 5.0):
    for C in (0.05, 0.02, 0.01, 0.005, 0.0025):
        b = 2 / np.pi * np.sqrt(1 - C * C)
        e = 2 * C * C / (1 + np.sqrt(1 - C * C))
        a, close = gt.loop_area(b, k, N=600, d=1e-5 * C)  # e = 2 - pi beta
        law = 24 * np.sqrt(2) / (5 * np.pi**2) * k**1.5 * e**1.25
        full = 4 / np.pi**2 * k**1.5 * gt.I(np.pi * b / 2)
        print(
            "kappa %.0f  C = %.4f  beta = %.7f: area %.6e, quotient by the law %.6f, (quotient - 1)/C = %.4f; the loop closes within %.1e of S2, cos theta of S1 %.4f"
            % (k, C, b, a, a / law, (a / law - 1) / C, close, 1 - np.pi**2 * C / (k + 2 * C)),
            flush=True,
        )
