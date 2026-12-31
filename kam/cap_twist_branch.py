"""Computer-assisted study of the twist of the asymmetric motion A along its whole branch at kappa = 2 (Theorem 8.8).

For every beta in [0.34783, 0.4655] the program encloses
    P(beta) = (1 + 2 cos(theta)) b1 = (1 + 2 cos(theta)) 2 Im(conj(lambda) q) - |g02|^2 cos(3 theta/2)/(2 sin(theta/2)),
q = g21/2 + g20 g11 (2 lambda + conj(lambda) - 3)/(2 (lambda^2 - lambda)(conj(lambda) - 1)) + |g11|^2/(1 - conj(lambda)),
an analytic function of beta that has no pole at the resonance lambda^3 = 1, where it equals |g02|^2/sqrt(3).
It proves P > 0 for beta <= 0.4000 and P < 0 for beta >= 0.40003, so that b1 vanishes only at the point beta_0 found by
cap_twist2.py, and |g02| > 0 at the resonance.  It also encloses the parameters beta_3 and beta_4 at which theta = 2 pi/3
and theta = pi/2, and the coefficient of conj(z)^3 of the normal form at beta_4, which decides the stability there.

Units F = omega = 1.  Ball arithmetic of python-flint; the parameter enters through dual numbers (mean value form).
Run:  python3 cap_twist_branch.py > ../logs/cap_twist_branch.log
"""

import sys, time, math
from flint import arb, acb, fmpq, ctx
import balljet
from balljet import *
from cap_twist2 import PI, kappaA_jet, solve_rho, approx_rho, motion_A, margins, return_map_jet

ctx.prec = 120


# ------------------------------------------------------------ mean value forms for every intermediate quantity
# The computation is run first at the center of a parameter interval, where all values are recorded, and then on the
# interval: each value v is replaced by its intersection with v_center + v'(interval) (rho - center).
class Tape:
    mode = 0
    vals = []
    pos = 0
    h = arb(0)


def meet(x, y):
    if isinstance(x, acb) or isinstance(y, acb):
        x = acb(x)
        y = acb(y)
        return acb(meet(x.real, y.real), meet(x.imag, y.imag))
    return x.intersection(y) if x.overlaps(y) else y


_init = Dual.__init__


def _taped(self, v, d=0):
    _init(self, v, d)
    if Tape.mode == 1:
        Tape.vals.append(self.v)
    elif Tape.mode == 2:
        c = Tape.vals[Tape.pos]
        Tape.pos += 1
        self.v = meet(self.v, c + self.d * Tape.h)


Dual.__init__ = _taped


def on_interval(rho, w, rad):
    """the normal form on the ball rho +- w with mean value forms of all intermediate quantities"""
    Tape.mode = 1
    Tape.vals = []
    try:
        Rm = branch(rho, 1e-7)
        Tape.mode = 2
        Tape.pos = 0
        Tape.h = arb(0, w)
        R = branch(rho + arb(0, w), rad)
        if Tape.pos != len(Tape.vals):
            raise ValueError("different sequences of operations")
    finally:
        Tape.mode = 0
    return R, Rm


def normal3(G):
    """cos(theta), sin(theta), P, |g02|^2 and the coefficients needed at lambda = i; entries dual numbers in beta"""
    G = [G[0].tail(), G[1].tail()]
    a, b, c, d = G[0][(1, 0)], G[0][(0, 1)], G[1][(1, 0)], G[1][(0, 1)]
    if c < 0:
        G = [
            Jet({(i, j): v * (-1) ** j for (i, j), v in G[0].c.items()}),
            Jet({(i, j): v * (-1) ** (j + 1) for (i, j), v in G[1].c.items()}),
        ]
        a, b, c, d = G[0][(1, 0)], G[0][(0, 1)], G[1][(1, 0)], G[1][(0, 1)]
    if not c > 0:
        raise ValueError("orientation")
    ct = (a + d) / 2
    if not (ct < 1 and ct > -1):
        raise ValueError("not elliptic")
    st = (1 - ct * ct).sqrt()
    s = (st / c).sqrt()
    P00, P01, P11 = s, (a - ct) * s / st, c * s / st
    dP = P00 * P11
    # substitution X1 = P00 Y1 + P01 Y2, X2 = P11 Y2 with Y1 = (z + zb)/2, Y2 = (z - zb)/(2i)
    half = arb(1) / 2
    X1 = {(1, 0): cplx(P00 * half, -(P01 * half)), (0, 1): cplx(P00 * half, P01 * half)}
    X2 = {(1, 0): cplx(num(0), -(P11 * half)), (0, 1): cplx(num(0), P11 * half)}
    q1 = [{(0, 0): acb(1)}]
    q2 = [{(0, 0): acb(1)}]
    for _ in range(3):
        q1.append(pmul(q1[-1], X1))
        q2.append(pmul(q2[-1], X2))
    F = {}
    for comp in (0, 1):
        for (i, j), v in G[comp].c.items():
            # Y1' + i Y2' = (P11 X1' - P01 X2')/dP + i P00 X2'/dP
            w = cplx(v * P11 / dP, num(0)) if comp == 0 else cplx(-(v * P01) / dP, v * P00 / dP)
            F = padd(F, pscale(pmul(q1[i], q2[j]), w))
    lam = cplx(ct, st)
    lb = lam.conjugate()
    g20, g11, g02, g21 = 2 * F[(2, 0)], F[(1, 1)], 2 * F[(0, 2)], 2 * F[(2, 1)]
    q = (
        g21 / 2
        + g20 * g11 * (2 * lam + lb - 3) / (2 * (lam * lam - lam) * (lb - 1))
        + g11 * g11.conjugate() / (1 - lb)
    )
    n02 = (g02 * g02.conjugate()).real
    # cos(3 theta/2)/sin(theta/2) = (4 x^3 - 3 x)/y with x = cos(theta/2), y = sin(theta/2)
    x = ((1 + ct) / 2).sqrt()
    y = ((1 - ct) / 2).sqrt()
    P = (1 + 2 * ct) * (2 * (lb * q).imag) - n02 * (4 * x * x * x - 3 * x) / (2 * y)
    return ct, st, P, n02, F, lam


def solve_beta(rho, rad):
    """beta with kappa_A(beta, rho) = 2 for a ball rho, by the interval Newton method (unique in its box)"""
    r = float(rho.mid())
    a, c = 0.2, 2 / math.pi * math.cos(r) - 1e-9

    def f(b):
        s_ = math.pi * b / 2 / math.cos(r)
        return (
            math.sqrt(1 - s_ * s_) * (math.pi**2 * math.sin(r) / (2 * r) - 2 * math.cos(r) - 2 * r * math.sin(r)) - 2
        )

    for _ in range(100):
        m = (a + c) / 2
        if f(m) > 0:
            a = m
        else:
            c = m
    X = arb((a + c) / 2) + arb(0, rad)
    proved = False
    for _ in range(12):
        m = arb(X.mid())
        d = kappaA_jet(Jet.var(0, X), Jet.const(rho))[(1, 0)]
        if d.contains(0):
            return X, False
        Y = m - (kappaA_jet(Jet.const(m), Jet.const(rho)).a0() - KAPPA) / d
        proved = proved or X.contains_interior(Y)
        if not X.overlaps(Y):
            return X, False
        Z = X.intersection(Y)
        if float(Z.rad()) > 0.99 * float(X.rad()):
            return Z, proved
        X = Z
    return X, proved


def branch(rho, rad):
    """the normal form of the return map at A as a function of the branch parameter rho < 0 (dual numbers in rho)"""
    beta, proved = solve_beta(rho, rad)
    k = kappaA_jet(Jet.var(0, beta), Jet.var(1, rho))
    db = -k[(0, 1)] / k[(1, 0)]
    m = margins(beta, motion_A(beta, rho))
    B = Dual(beta, db)
    o = motion_A(B, Dual(rho, 1))
    return normal3(return_map_jet(B, KAPPA, o)), m, proved, beta


KAPPA = arb(2)
if __name__ == "__main__":
    Jet.N = 3
    t0 = time.time()
    print("ball arithmetic with %d bits; kappa = 2; Taylor degree 3; parameter rho of Theorem 7.1" % ctx.prec)
    # end of the branch: the parameter at which the smallest speed vanishes (floating point), and the point just inside
    l, h = 0.40, 0.50
    for _ in range(40):
        c = (l + h) / 2
        R, m, pr, be = branch(arb(-c), 1e-7)
        if float(m[0].min(m[1])) > 0:
            l = c
        else:
            h = c
    q = lambda x, up: fmpq(int(math.floor(x * 10**9)) + (1 if up else 0), 10**9)
    rL = q(l - 2e-7, False)

    def rho_of(b):
        a, c = 0.05, 0.47
        for _ in range(60):
            m_ = (a + c) / 2
            if float(solve_beta(arb(-m_), 1e-7)[0]) > b:
                a = m_
            else:
                c = m_
        return (a + c) / 2

    r0, r1, rR = q(rho_of(0.40001), False), q(rho_of(0.4000295), True), fmpq(5, 100)
    bt = lambda r: solve_beta(arb(-r), 1e-7)[0]
    print(
        "  rho = -%s, -%s, -%s, -%s correspond to beta = %s, %s, %s, %s"
        % (
            tuple(arb(r).str(10, radius=False) for r in (rL, r0, r1, rR))
            + tuple(dec(bt(r), 9) for r in (rL, r0, r1, rR))
        )
    )
    if not (bt(r0) > arb(fmpq(4, 10)) and bt(r1) < arb(fmpq(40003, 100000))):
        print("  FAILED: the two ranges do not reach [0.4, 0.40003]")
        sys.exit(1)
    for name, a0, b0, sign in (("P > 0", -rL, -r0, 1), ("P < 0", -r1, -rR, -1)):
        todo = [(a0 + (b0 - a0) * i / 512, a0 + (b0 - a0) * (i + 1) / 512) for i in range(512)][::-1]
        n = 0
        best = None
        mm = None
        wmin = 1.0
        while todo:
            a, b = todo.pop()
            ok = False
            w = float((b - a).p) / float((b - a).q) / 2
            if w <= 2e-4:
                try:
                    (R, m, pr, be), (Rm, _, pm, _) = on_interval(arb((a + b) / 2), arb((b - a) / 2), 40 * w)
                    P = R[2].v
                    ok = bool(pr and pm and m[0] > 0 and m[1] > 0 and (P > 0 if sign > 0 else P < 0))
                except (ValueError, ZeroDivisionError):
                    ok = False
            if ok:
                n += 1
                v = lo(abs(P))
                best = v if best is None else best.min(v)
                e = m[0].min(m[1])
                mm = e if mm is None else mm.min(e)
                wmin = min(wmin, w)
            else:
                if w < 1e-10:
                    print("  FAILED near", (a + b) / 2)
                    sys.exit(1)
                c = (a + b) / 2
                todo += [(c, b), (a, c)]
        print(
            "  %s for every rho in [%s, %s]: %d subintervals (half width >= %.1e), |P| >= %s, speed along the motion >= %s  (%.0f s)"
            % (name, dec(arb(a0), 9), dec(arb(b0), 9), n, wmin, down(best, 5), down(mm, 9), time.time() - t0)
        )
        sys.stdout.flush()
    for name, target, l, h in (
        ("beta_3: theta = 2 pi/3", arb(-1) / 2, fmpq(-43, 100), fmpq(-40, 100)),
        ("beta_4: theta = pi/2", arb(0), fmpq(-34, 100), fmpq(-30, 100)),
    ):
        for _ in range(60):
            c = (l + h) / 2
            R, m, pr, be = branch(arb(c), 1e-9)
            v = R[0].v - target
            if v < 0:
                l = c
            elif v > 0:
                h = c
            else:
                break
        (R, m, pr, be), _ = on_interval(arb((l + h) / 2), arb((h - l) / 2), 1e-9)
        print(
            "  %s for beta in (%s, %s); there |g02|^2 in %s, P in %s"
            % (name, down(be, 14), up(be, 14), dec(R[3].v, 8), dec(R[2].v, 8))
        )
        if "beta_4" in name:
            F, lam = R[4], R[5]
            lb = lam.conjugate()
            hh = {}
            Q = {k: v for k, v in F.items()}
            Q[(1, 0)] = lam
            Q.pop((0, 1), None)
            for (j, k), v in Q.items():
                if j + k == 2:
                    hh[(j, k)] = v / (lam**j * lb**k - lam)
            Ph = padd({(1, 0): acb(1)}, hh)
            N3 = pcompose(pinverse(Ph), pcompose(Q, Ph))
            c21 = (lb * N3[(2, 1)]).imag
            c03 = lb * N3[(0, 3)]
            mod = (c03 * c03.conjugate()).real.sqrt()
            print(
                "     normal form z -> i (z + i (b1/2)|z|^2 z + d conj(z)^3): b1/2 in %s, |d| in %s"
                % (dec(val(c21), 8), dec(val(mod), 8))
            )
            print("     |b1/2| > |d|: %s" % bool(abs(val(c21)) > val(mod)))
    print("  total %.0f s" % (time.time() - t0))
