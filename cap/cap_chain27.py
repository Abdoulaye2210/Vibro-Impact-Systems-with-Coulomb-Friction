"""Three periodic points of minimal period seven at the reference point (Proposition O.4).

The Krawczyk test is applied to Phi^7(z) - z on boxes of half-side 1e-10 about three candidates from chain27_float.py.
Run:  python3 cap_chain27.py"""

import time

from fmtexact import interval
from vmap import System, approx_fixed, arb, krawczyk, trace

POINTS = (
    ("z_e", (0.0825558591405, 0.5259233977579)),
    ("z_h", (0.0669128335172, 0.5241424733440)),
    ("z_e'", (0.5552134658444, 1.0826121760817)),
)
# centers of the islands, from the closed form of Theorem 7.1
CENTERS = {
    "z_e": (0.1002798898, 0.5419433068),
    "z_h": (0.1002798898, 0.5419433068),
    "z_e'": (0.5591632550, 1.0669700269),
}


def need(cond, what):
    if not cond:
        raise ArithmeticError("not certified: " + what)


def main():
    t = time.time()
    S = System("0.4", "2")
    orbits = {}
    print("(beta, kappa) = (0.4, 2), F = omega = 1; Krawczyk test for Phi^7 on boxes of half-side 1e-10; 200 bits")
    for name, z0 in POINTS:
        z = approx_fixed(S, z0, 7, steps=8)
        z = [arb(float(q)) for q in z]
        J, fix, ev = krawczyk(S, z, "1e-10", 7)
        need(all(q.walls == [1, -1] for q in ev), "two impacts per period, right and left wall")
        tr = trace(J)
        need(abs(tr) < 2 if name != "z_h" else tr > 2, "type of " + name)
        # Phi(z) - z on the box
        d = [a - b for a, b in zip(image_box(ev[0]), [arb(q.mid(), arb("1e-10")) for q in z])]
        need(not (d[0].contains(0) and d[1].contains(0)), "minimal period seven")
        dist = ((fix[0] - arb(CENTERS[name][0])) ** 2 + (fix[1] - arb(CENTERS[name][1])) ** 2).sqrt()
        print(
            "%-4s in %s x %s, trace of D Phi^7 in %s, %s, distance %s from the center"
            % (
                name,
                interval(fix[0], 15),
                interval(fix[1], 15),
                interval(tr, 8),
                "elliptic" if name != "z_h" else "hyperbolic",
                dist.str(2, radius=False),
            )
        )
        pts = [[arb(q.mid(), arb("1e-10")) for q in z]]
        for q in ev[:-1]:
            pts.append(image_box(q))
        orbits[name] = pts
    for a in orbits["z_e"]:
        for b in orbits["z_e'"]:
            need(not (a[0].overlaps(b[0]) and a[1].overlaps(b[1])), "disjoint orbits")
    print("the 49 pairs of enclosures of the points of the orbits of z_e and z_e' are disjoint")
    print("all tests passed; %.1f s" % (time.time() - t))


def image_box(q):
    """enclosure of the image of the box of an evaluation"""
    return [q.phi[i] + q.D[i][0] * q.w[0] + q.D[i][1] * q.w[1] for i in (0, 1)]


if __name__ == "__main__":
    main()
