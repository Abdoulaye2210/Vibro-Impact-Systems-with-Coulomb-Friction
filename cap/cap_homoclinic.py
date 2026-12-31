"""Transverse homoclinic orbit of the saddle S1 at the reference point (beta, kappa) = (0.4, 2): the inequalities behind
Theorem 14.1 and Propositions L.5 and L.6.

The exact data of the chain are read from hom_chain.npz (written by hom_orbit.py): the matrix P = (e_u e_s) and the centers and columns
of the parallelograms N_1, ..., N_12, all in double precision.  Everything below is checked in ball arithmetic with 200 bits, and every
printed bound is rounded outward.  Run:  python3 cap_homoclinic.py"""

import os
import time

import numpy as np
from fmtexact import common, down, interval, rounded, up
from vmap import ONE, ZERO, System, approx_fixed, arb, hull, image, inverse, krawczyk, matvec, symmetric_state, trace

HERE = os.path.dirname(os.path.abspath(__file__))
RHO, K = arb("0.001"), arb("0.02")
RATIO = arb("1.05")


class Region:
    """parallelogram c + A[-1, 1]^2"""

    def __init__(self, c, A):
        self.c, self.A = c, A


def need(cond, what):
    if not cond:
        raise ArithmeticError("not certified: " + what)


def fixed_point(S, beta, kappa, say=print):
    """S1 in the square of half-side 1e-50 by the Krawczyk test, and its multipliers"""
    z = approx_fixed(S, symmetric_state(beta, kappa))
    J, _, ev = krawczyk(S, z, "1e-50")
    c = [arb(q.mid(), arb("1e-50")) for q in z]
    t = trace(J)
    lam = (t + (t * t - 4).sqrt()) / 2
    say(
        "S1 = (%s..., %s...), Krawczyk test on the square of half-side 1e-50"
        % (common(c[0], 40)[:33], common(c[1], 40)[:33])
    )
    say(
        "multipliers %s... and %s..., impacts of S1 on the walls %s"
        % (common(lam, 30)[:14], common(1 / lam, 30)[:14], ev[0].walls)
    )
    return c, lam


def cone_box(S, c, P, lam_star, say=print, n=8, edge=16):
    """hypotheses (H1), (H2), (H3) of Lemma L.1 on B = {|a| <= rho, |b| <= rho}, k = 0.02"""
    A = [[P[i][j] * RHO for j in (0, 1)] for i in (0, 1)]
    M, bmax, walls = None, ZERO, set()
    g = [arb(2 * i) / n - 1 for i in range(n + 1)]
    for i in range(n):
        for j in range(n):
            z, L, q = image(S, A, c, (g[i], g[i + 1], g[j], g[j + 1]), A, c)
            M = hull(M, L)
            bmax = bmax.max(z[1].abs_upper())
            walls.add(tuple(q.walls))
    h = [arb(2 * i) / edge - 1 for i in range(edge + 1)]
    left = right = None
    for j in range(edge):
        a = image(S, A, c, (-ONE, -ONE, h[j], h[j + 1]), A, c)[0][0]
        b = image(S, A, c, (ONE, ONE, h[j], h[j + 1]), A, c)[0][0]
        left = a if left is None else left.union(a)
        right = b if right is None else right.union(b)
    say(
        "matrices P^{-1} D Phi P on B: %s %s / %s %s"
        % (interval(M[0][0], 5), interval(M[0][1], 8), interval(M[1][0], 8), interval(M[1][1], 5))
    )
    M = [
        [rounded(M[0][0], 5), rounded(M[0][1], 8)],
        [rounded(M[1][0], 8), rounded(M[1][1], 5)],
    ]  # the printed interval matrix
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    I = inverse(M)
    say(
        "their inverses:              %s %s / %s %s, determinant at least %s"
        % (interval(I[0][0], 6), interval(I[0][1], 8), interval(I[1][0], 8), interval(I[1][1], 5), down(det, 4))
    )
    # (H1): the cone |b| <= k|a| and the expansion on |b| <= |a|/k; (H2): the same for the inverses with a and b exchanged
    for m, name in ((M, "(H1)"), ([[I[1][1], I[1][0]], [I[0][1], I[0][0]]], "(H2)")):
        k, s = arb(0, K.abs_upper()), arb(0, (1 / K).abs_upper())
        need(
            (m[1][0] + m[1][1] * k).abs_upper() < K * (m[0][0] + m[0][1] * k).lower(),
            name + ", invariance of the cone",
        )
        need((m[0][0] + m[0][1] * s).lower() > lam_star, name + ", expansion")
        say(
            "%s holds with the expansion constant %s (lower bound %s), slope of the image of the cone at most %s"
            % (
                name,
                lam_star.str(4, radius=False),
                down((m[0][0] + m[0][1] * s).lower(), 4),
                up((m[1][0] + m[1][1] * k).abs_upper() / (m[0][0] + m[0][1] * k).lower(), 5),
            )
        )
    need(bmax < 1 and left < -1 and right > 1, "(H3)")
    say(
        "(H3): |b(Phi(z))| <= %s rho on B, a(Phi(z)) <= %s rho on the left edge, >= %s rho on the right edge"
        % (up(bmax, 6), up(left, 6), down(right, 6))
    )
    return M, walls


def cover(S, N, N2, pieces=24, edge=4, check=True):
    """covering N => N2 in the sense of Definition L.2 by the mean value form, and the matrix set for the cones"""
    L, smax, walls = None, ZERO, set()
    g = [arb(2 * i) / pieces - 1 for i in range(pieces + 1)]
    window = arb(0, 1)
    for i in range(pieces):
        z, l, q = image(S, N.A, N.c, (g[i], g[i + 1], -ONE, ONE), N2.A, N2.c)
        L = hull(L, l)
        walls.add(tuple(q.walls))
        if z[0].overlaps(window):
            smax = smax.max(z[1].abs_upper())
    h = [arb(2 * i) / edge - 1 for i in range(edge + 1)]
    ends = []
    for u in (-ONE, ONE):
        e = None
        for j in range(edge):
            z = image(S, N.A, N.c, (u, u, h[j], h[j + 1]), N2.A, N2.c)[0][0]
            e = z if e is None else e.union(z)
        ends.append(e)
    left, right = ends
    if check:
        need((left < -1 and right > 1) or (left > 1 and right < -1), "(C1)")
        need(smax < 1, "(C2)")
    return left, right, smax, L, walls


def slope(L, gamma):
    """bound for the slope of the image of the cone |ds| <= gamma |du|"""
    d = L[0][0].abs_lower() - gamma * L[0][1].abs_upper()
    need(d > 0, "the image of a cone contains the vertical direction")
    return ((L[1][0].abs_upper() + gamma * L[1][1].abs_upper()) / d).upper()


def start_region(c, P, eps):
    """N_0 = {0.2 rho <= eps a <= rho, |b| <= k rho}"""
    m = arb("0.6") * RHO * eps
    A = [[P[i][0] * arb("0.4") * RHO, P[i][1] * K * RHO] for i in (0, 1)]
    return Region([c[i] + P[i][0] * m for i in (0, 1)], A)


def prove_chain(S, c, P, eps, chain, say=print):
    """N_0 => N_1 => ... => N_n => B with the cones; returns the last slope and the bound for |b| of the homoclinic point"""
    B = Region(c, [[P[i][j] * RHO for j in (0, 1)] for i in (0, 1)])
    sets = [start_region(c, P, eps)] + chain + [B]
    n = len(chain)
    u = matvec(inverse(chain[0].A), [c[0] - chain[0].c[0], c[1] - chain[0].c[1]])
    need(u[0].abs_lower() > 1, "S1 outside N_1")
    say("coordinate u of S1 in the frame of N_1: %s" % u[0].str(5, radius=False))
    gamma, walls = arb("0.4"), set()
    for j in range(n + 1):
        left, right, smax, L, w = cover(S, sets[j], sets[j + 1])
        walls |= w
        b = slope(L, gamma)
        fl = (
            ("<= " + up(left, 3), ">= " + down(right, 3))
            if left < 0
            else (">= " + down(left, 3), "<= " + up(right, 3))
        )
        cc = [float(q.mid()) for q in sets[j].c]
        d = K * RHO if j == 0 else (sets[j].A[0][1] ** 2 + sets[j].A[1][1] ** 2).sqrt()
        ell = arb("0.4") * RHO if j == 0 else (sets[j].A[0][0] ** 2 + sets[j].A[1][0] ** 2).sqrt()
        say(
            "%3d  (%.7f, %.7f)  l = %.3e  d = %.2e   u' %-10s %-10s |s'| <= %s   slope <= %s"
            % (j, *cc, float(ell.mid()), float(d.mid()), *fl, up(smax, 3), up(b, 4))
        )
        gamma = b * RATIO if j < n else b
    need(gamma * K < 1, "transversality")
    return b, smax * RHO, walls


def read_chain(name="hom_chain.npz"):
    q = np.load(os.path.join(HERE, name))
    P = [[arb(float(q["P"][i, j])) for j in (0, 1)] for i in (0, 1)]
    chain = [
        Region([arb(float(v)) for v in c], [[arb(float(v)) for v in row] for row in A])
        for c, A in zip(q["centers"], q["columns"])
    ]
    return P, chain


def main():
    t = time.time()
    S = System("0.4", "2")
    print("(beta, kappa) = (0.4, 2), F = omega = 1, l = -1, r = 1; 200 bits")
    c, lam = fixed_point(S, 0.4, 2.0)
    P, chain = read_chain()
    print(
        "e_u = (%r, %r), e_s = (%r, %r)"
        % (float(P[0][0].mid()), float(P[1][0].mid()), float(P[0][1].mid()), float(P[1][1].mid()))
    )
    _, w0 = cone_box(S, c, P, arb("2.5"))
    print(
        "  j  center                    half-length    half-thickness, image of the left and the right edge, bounds"
    )
    b, bz, w1 = prove_chain(S, c, P, -1, chain)
    need(w0 | w1 == {(1, -1)}, "one impact on the right wall followed by one on the left wall")
    print(
        "every state of B and of the sets N_j: velocity never zero during the period, one impact on the right wall, then one on the left wall"
    )
    print("slope of W^u at the return: at most %s < 1/k = 50; |b(zeta)| <= %s" % (up(b, 4), up(bz, 6)))
    print(
        "all hypotheses of Proposition L.4 hold: S1 has a transverse homoclinic orbit without velocity zeros; %.1f s"
        % (time.time() - t)
    )


if __name__ == "__main__":
    main()
