"""Transverse homoclinic orbit of S1 at a given parameter point (Theorem O.1).

Arguments: beta kappa s_* eps, where S1 + eps*s_**e_u is a point of the unstable eigenline whose orbit comes back to S1 (found with
hom_float.py).  The program chooses the box, the chain and the half-lengths in floating point (hom_orbit.build) and then checks the
hypotheses of Proposition L.4 in ball arithmetic with the functions of cap_homoclinic.py.

Run:  python3 cap_homoclinic_param.py 0.38 2.1 2.230795458e-8 1"""

import sys
import time

from cap_homoclinic import cone_box, fixed_point, need, prove_chain
from fmtexact import nearest, up
from hom_orbit import build, eigenvectors
from vmap import ZERO, System, arb, evaluate


def main(beta, kappa, sstar, eps):
    t = time.time()
    eps = int(eps)
    S = System(beta, kappa)
    print("(beta, kappa) = (%s, %s), F = omega = 1, l = -kappa/2, r = kappa/2; 200 bits" % (beta, kappa))
    c, lam = fixed_point(S, float(beta), float(kappa))
    z = [q.mid() for q in c]
    E, lu = eigenvectors(evaluate(S, z[0], z[1], ZERO, ZERO).Dc)
    print("e_u = (%r, %r), e_s = (%r, %r)" % (E[0][0], E[1][0], E[0][1], E[1][1]))
    P = [[arb(v) for v in row] for row in E]
    lam_star = arb(min("2.5", "%.2f" % (0.8 * lu), key=float))
    _, w0 = cone_box(S, c, P, lam_star)
    j0, jr, ab, chain = build(S, z, E, eps, sstar)
    print(
        "orbit of S1 %s s e_u, s = %s: zeta_%d has a = %.3e, zeta_%d has (a, b) = (%.3e, %.3e); n = %d"
        % ("+" if eps > 0 else "-", sstar, j0, ab[j0][0], jr, *ab[jr], len(chain))
    )
    b, bz, w1 = prove_chain(S, c, P, eps, chain)
    walls = w0 | w1
    print("impacts per period in all sets (1: right wall, -1: left wall): %s; no velocity zero" % sorted(walls))
    need(walls == {(1, -1)}, "one impact on the right wall followed by one on the left wall")
    print("all hypotheses hold: transverse homoclinic orbit of S1 without velocity zeros; %.1f s" % (time.time() - t))
    print(
        "ROW %s %s (%s, %s) %s %+d %d %d %s %s"
        % (
            beta,
            kappa,
            nearest(c[0], 8),
            nearest(c[1], 8),
            nearest(lam, 6),
            eps,
            j0,
            jr,
            lam_star.str(4, radius=False),
            up(b, 4),
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:5])
