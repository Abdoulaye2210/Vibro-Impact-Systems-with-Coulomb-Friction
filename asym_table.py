"""Table 2: the asymmetric pair for fixed gaps, from the closed form, and a check with the integrator.

For each gap: the friction at the pitchfork, at the period doubling (trace -2) and at the end of the branch, where the smallest speed
vanishes, and |rho| there.  Run:  python3 asym_table.py"""

import math

import asym_closed as ac
import vio
from scipy.optimize import brentq


def ends(kappa):
    bp = ac.beta_pf(kappa)
    # along the branch at a fixed gap the friction decreases with |rho|
    end = brentq(lambda b: ac.smallest_speed(b, ac.rho_of(b, kappa)), 1e-6, bp - 1e-9, xtol=1e-14)
    r = ac.rho_of(end, kappa)
    pd = None
    if ac.trace(end, r) < -2:
        pd = brentq(lambda b: ac.trace(b, ac.rho_of(b, kappa)) + 2, end, bp - 1e-6, xtol=1e-14)
    return bp, pd, end, r


def main():
    print("kappa   beta_pf     beta_pd     beta_end    |rho| at the end")
    for k in (1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4):
        bp, pd, end, r = ends(k)
        print("%4.1f    %.6f    %s    %.6f    %.4f" % (k, bp, "%.6f" % pd if pd else "none    ", end, r))
        for b, want in ((end + 1e-5, True), (end - 1e-5, False)):
            q = ac.rho_of(b, k)
            _, _, free = vio.dstrobe(vio.par(b, k), ac.state(b, k, -q))
            assert free == want, (k, b, free)
        b = 0.5 * (end + bp)
        q = ac.rho_of(b, k)
        _, D, free = vio.dstrobe(vio.par(b, k), ac.state(b, k, -q))
        assert free and abs(D[0, 0] + D[1, 1] - ac.trace(b, q)) < 1e-9 * (1 + abs(ac.trace(b, q)))
    print(
        "integrator: the motion A is zero-free at beta_end + 1e-5 and not at beta_end - 1e-5, and its trace agrees in the middle of every branch"
    )
    print(
        "without friction the pair exists above kappa = 4 pi/3 - sqrt(3) = %.6f and below pi^2/2 - 2 = %.6f"
        % (4 * math.pi / 3 - math.sqrt(3), math.pi**2 / 2 - 2)
    )


if __name__ == "__main__":
    main()
