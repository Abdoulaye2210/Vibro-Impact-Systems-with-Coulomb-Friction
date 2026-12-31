#!/usr/bin/env python3
"""Almost every orbit of the stick map Gamma converges to its attracting cycle of period three (Proposition O.3(c)).

Two facts are proved in ball arithmetic, for an open interval U0 around the critical point:
 1. Gamma^3 maps the closure D0 of U0 into U0, the images D1, D2, ... of D0 under Gamma^3 end in an interval K1, and
    Gamma^3 maps K1 into its interior with |(Gamma^3)'| < 1: every orbit that meets U0 converges to the cycle in K1;
 2. I minus U0 is covered by intervals J, and for each J there is j in {1, 2, 3} with |(Gamma^j)'| >= LAM at all points x of
    J whose iterates Gamma(x), ..., Gamma^{j-1}(x) lie outside U0.
The proof of the proposition derives from 1 and 2 that the set of the points whose orbit never meets U0 has measure zero.
The map and its derivatives are evaluated by the class Stick of cap_entropy.py.
usage: python3 cap_almost_all.py beta kappa left right u_left u_right k_left k_right"""

import sys, time
from flint import arb, arb_series, ctx
from cap_entropy import Stick, lo, hi

LAM = arb("1.05")


def main():
    beta, kappa, left, right, ul, ur, kl, kr = sys.argv[1:9]
    t0 = time.time()
    ctx.prec = 200
    ctx.cap = 3
    G = Stick(beta, kappa)
    L, R, UL, UR, KL, KR = [arb(v) for v in (left, right, ul, ur, kl, kr)]

    def enc(A, B):
        """enclosures of Gamma and of Gamma' on [A, B]"""
        s = A.union(B)
        m = arb(s.mid())
        g = G.gamma(arb_series([s, 1], 3), rad=arb(2) ** (-20))[0]
        gm = G.gamma(arb_series([m, 1], 3))[0]
        d = gm[1] + 2 * g[2] * (s - m)
        d = d.intersection(g[1]) if d.overlaps(g[1]) else d
        return gm[0] + d * (s - m), d

    def third(A, B):
        """enclosures of Gamma^3 and of its derivative on [A, B]"""
        s = A.union(B)
        m = arb(s.mid())
        d = arb(1)
        X = s
        y = m
        for _ in range(3):
            v, e = enc(lo(X), hi(X))
            d = d * e
            X = v
            y = enc(y, y)[0]
        w = y + d * (s - m)
        return (w.intersection(X) if w.overlaps(X) else w), d

    def image(A, B, n):
        """hull of the enclosures of Gamma^3 on pieces of [A, B], and the largest |derivative|; a piece on which the
        evaluation does not succeed is cut into two halves"""
        a = b = dm = None
        todo = [(lo(A + (B - A) * i / n), hi(A + (B - A) * (i + 1) / n)) for i in range(n)]
        while todo:
            P, Q = todo.pop()
            try:
                v, d = third(P, Q)
            except ValueError:
                if float((Q - P).mid()) < 1e-9:
                    raise
                m = arb(((P + Q) / 2).mid())
                todo += [(P, m), (m, Q)]
                continue
            u = hi(abs(d))
            a = lo(v) if a is None else a.min(lo(v))
            b = hi(v) if b is None else b.max(hi(v))
            dm = u if dm is None else dm.max(u)
        return a, b, dm

    print(
        "beta = %s, kappa = %s, I = [%s, %s], U0 = (%s, %s), K1 = [%s, %s]"
        % (beta, kappa, left, right, ul, ur, kl, kr)
    )
    # ---- 1: every orbit that meets U0 converges to the attracting cycle
    a, b, dm = image(KL, KR, 40)
    ok1 = bool(a > KL and b < KR and dm < 1)
    print(
        "  Gamma^3(K1) in [%s, %s], |(Gamma^3)'| <= %s on K1: %s"
        % (a.str(8, radius=False), b.str(8, radius=False), dm.str(5, radius=False), ok1)
    )
    A, B = UL, UR
    j = 0
    inside = False
    while j < 20:
        a, b, _ = image(A, B, 60)
        j += 1
        if j == 1:
            inside = bool(a > UL and b < UR)
        print("  D%d in [%s, %s]" % (j, a.str(8, radius=False), b.str(8, radius=False)))
        if a > KL and b < KR:
            break
        A, B = lo(a), hi(b)
    ok1 = ok1 and inside and bool(a > KL and b < KR)
    print("  Gamma^3 maps the closure of U0 into U0, and D%d lies in K1: %s" % (j, ok1))

    # ---- 2: expansion outside U0
    def outside(v):
        """the parts of the enclosure v that lie outside U0"""
        a, b = lo(v), hi(v)
        out = []
        if a <= UL:
            out.append((a, b.min(UL)))
        if b >= UR:
            out.append((a.max(UR), b))
        return out

    def level(A, B):
        v, d = enc(A, B)
        g = lo(abs(d))
        if not g > 0:
            return 0, g
        if g >= LAM:
            return 1, g
        worst = 2
        for P, Q in outside(v):
            v2, d2 = enc(P, Q)
            g2 = lo(abs(d2))
            if not g2 > 0:
                return 0, g
            if g * g2 >= LAM:
                continue
            worst = 3
            for P3, Q3 in outside(v2):
                if not g * g2 * lo(abs(enc(P3, Q3)[1])) >= LAM:
                    return 0, g
        return worst, g

    n = 200
    todo = [(L + (UL - L) * i / n, L + (UL - L) * (i + 1) / n) for i in range(n)] + [
        (UR + (R - UR) * i / n, UR + (R - UR) * (i + 1) / n) for i in range(n)
    ]
    cnt = {1: 0, 2: 0, 3: 0}
    gmin = None
    short = None
    ok2 = True
    while todo:
        A, B = todo.pop()
        A, B = lo(A), hi(B)
        try:
            k, g = level(A, B)
        except ValueError:
            k, g = 0, None
        if k:
            cnt[k] += 1
            gmin = g if gmin is None else gmin.min(g)
            w = hi(B - A)
            short = w if short is None else short.min(w)
        else:
            if float((B - A).mid()) < 1e-7:
                print("  FAILED near", A)
                ok2 = False
                break
            m = arb(((A + B) / 2).mid())
            todo += [(A, m), (m, B)]
    print(
        "  cover of I minus U0: %d intervals with j = 1, %d with j = 2, %d with j = 3; smallest length %s"
        % (cnt[1], cnt[2], cnt[3], short.str(3, radius=False))
    )
    print(
        "  |Gamma'| >= %s outside U0; |(Gamma^j)'| >= %s: %s"
        % (gmin.str(5, radius=False), LAM.str(4, radius=False), ok2)
    )
    print("  proved: %s  (%.0f s)" % (ok1 and ok2, time.time() - t0))


if __name__ == "__main__":
    main()
