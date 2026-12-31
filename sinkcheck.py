"""The attracting foci that continue the elliptic periodic motions when the walls lose energy (Section 15.2, Appendix M.3).

The motions A, A' and the orbits of period 7 of Proposition O.4 are followed from e = 1 with Newton's method; the moduli of their
multipliers are compared with e^(2 p) for the period p.  The sinks of period 11, 44 and 55 are found from states of their basins.
Run:  python3 sinkcheck.py"""

import numpy as np
import vio
from restitution import follow, par

A, A1 = (0.1002798898, 0.5419433068), (0.5591632550, 1.0669700269)
ZE, ZE1 = (0.0825558591409, 0.5259233977580), (0.5552134658443, 1.0826121760813)


def cycle(p, z, n, period):
    """Newton's method for the periodic point that the orbit of z approaches after n periods; None if the velocity vanishes"""
    T = 2 * np.pi
    for _ in range(n):
        z, _, c = vio.flow(p, 0.0, z, T)
        if c[6] <= T:
            return None
    y = vio.newton(p, z, period)
    return y if np.hypot(*(y - z)) < 1e-2 else None


def main():
    print("loss 1 - e, motion, state, modulus of the multipliers, e^(2 p)")
    for eps in (5e-5, 2e-4, 1e-3):
        e = 1 - eps
        p = par(0.4, 2.0, e)
        for name, z, n in (("A", A, 1), ("A'", A1, 1), ("z_e, period 7", ZE, 7), ("z_e', period 7", ZE1, 7)):
            z = vio.newton(vio.par(0.4, 2.0), z, n)
            q = follow(0.4, 2.0, z, np.linspace(1, e, 41), n)
            if len(q) < 41:
                print("%.0e  %-16s ends near 1 - e = %.2e" % (eps, name, 1 - q[-1][0]))
                continue
            _, y, D = q[-1]
            m = abs(np.linalg.eigvals(D))
            print("%.0e  %-16s (%.9f, %.9f)   %.9f %.9f   %.9f" % (eps, name, *y, *m, e ** (2 * n)))
        # sinks of higher period from the states of a coarse grid of the former island
        seen = {}
        for x in np.linspace(0.02, 0.19, 24):
            for v in np.linspace(0.50, 0.60, 24):
                z = np.array([x, v])
                ok = True
                for _ in range(int(12 / eps) if eps > 1e-4 else 60_000):
                    z, _, c = vio.flow(p, 0.0, z, 2 * np.pi)
                    if c[6] < 1e299:
                        ok = False
                        break
                if not ok:
                    continue
                w, per = vio.strobe(p, z), 1
                while np.hypot(*(w - z)) > 1e-6 and per < 60:
                    w, per = vio.strobe(p, w), per + 1
                if per < 60 and per not in seen:
                    _, D, _ = vio.dstrobe(p, vio.newton(p, z, per), per)
                    seen[per] = (z, abs(np.linalg.eigvals(D)))
        for per, (z, m) in sorted(seen.items()):
            print("%.0e  sink of period %-3d (%.9f, %.9f)   %.6f %.6f   %.6f" % (eps, per, *z, *m, e ** (2 * per)))


if __name__ == "__main__":
    main()
