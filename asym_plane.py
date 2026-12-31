"""The curves of the parameter plane (Figure 12): kappa_1, kappa_2, the pitchfork, the period doubling and the end of the pair.

The curves are written to data/plane_curves.npz.  At random points of the plane the regions are compared with the integrator.
Run:  python3 asym_plane.py"""

import os

import asym_closed as ac
import numpy as np
import vio
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))


def locked(p, z):
    """whether the motion from z has no velocity zero during one period and comes back to z"""
    y, D, free = vio.dstrobe(p, z)
    return free and max(abs(y - z)) < 1e-10 + 1e-14 * abs(D).max()


def main():
    bx = brentq(lambda q: ac.kappa_pf(q) - ac.kappa_1(q), 0.5, 0.63)
    b = np.linspace(1e-4, 2 / np.pi - 1e-9, 1200)
    k1, k2, pf = (np.array([f(x) for x in b]) for f in (ac.kappa_1, ac.kappa_2, ac.kappa_pf))
    e = np.linspace(1e-4, bx - 1e-6, 800)
    end = np.array([ac.kappa_A(x, ac.rho_end(x)) for x in e])
    pd = np.array([ac.kappa_A(x, q) if (q := ac.rho_pd(x)) else np.nan for x in e])
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    np.savez(
        os.path.join(HERE, "data", "plane_curves.npz"),
        beta=b,
        kappa_1=k1,
        kappa_2=k2,
        kappa_pf=pf,
        beta_pair=e,
        kappa_end=end,
        kappa_pd=pd,
    )
    print(
        "beta_x = %.7f; the end curve runs from kappa = %.6f to %.6f and is decreasing: %s"
        % (bx, end[0], end[-1], bool((np.diff(end) < 0).all()))
    )
    f = lambda x: ac.trace(x, ac.rho_end(x)) + 2
    b1, b2 = brentq(f, 0.3, 0.45, xtol=1e-13), brentq(f, 0.5, 0.6, xtol=1e-13)
    print(
        "the period doubling meets the end curve at beta = %.12f (kappa = %.6f) and %.12f (kappa = %.6f)"
        % (b1, ac.kappa_A(b1, ac.rho_end(b1)), b2, ac.kappa_A(b2, ac.rho_end(b2)))
    )
    ok = np.isfinite(pd)
    gap = [x - brentq(lambda y: ac.kappa_A(y, ac.rho_end(y)) - k, 1e-4, bx - 1e-6) for x, k in zip(e[ok], pd[ok])]
    print("largest distance in beta of the period doubling from the end of the branch: %.4f" % max(gap))
    rng, n, bad = np.random.default_rng(2), [0, 0, 0], 0
    for _ in range(4000):
        x, k = rng.uniform(0.02, 0.63), rng.uniform(0.7, 3.0)
        p = vio.par(x, k)
        for j, exists in ((1, k > ac.kappa_1(x)), (2, k > ac.kappa_2(x))):
            free = (k + 2 * (3 - 2 * j) * ac.C(x)) > 0 and locked(p, ac.state_S(x, k, j))
            n[j - 1] += 1
            bad += free != exists
        if k < ac.kappa_pf(x):
            r = ac.rho_of(x, k)
            exists = x < bx and k > ac.kappa_A(x, ac.rho_end(x))
            n[2] += 1
            bad += locked(p, ac.state(x, k, -r)) != exists
    print(
        "random points: %d tests of S1, %d of S2, %d of the pair; disagreements of the closed form and the integrator: %d"
        % (*n, bad)
    )


if __name__ == "__main__":
    main()
