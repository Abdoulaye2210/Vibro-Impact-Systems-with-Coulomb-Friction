"""Computer-assisted computation of the first two Birkhoff coefficients of the asymmetric motion A near its twistless
point (Theorem 8.7): for kappa = 2 and every beta in [0.4, 0.40003] the motion A is admissible and elliptic, its
multiplier lambda satisfies lambda^m != 1 for m = 1, ..., 6, its second Birkhoff coefficient b2 is negative, and the
derivative of its first Birkhoff coefficient b1 with respect to beta is negative, so that b1 has exactly one zero
beta_0 in this interval and the zero is simple.

Units F = omega = 1 (f = beta, R = kappa).  Ball arithmetic of python-flint, 300 bits, module balljet.
The motion comes from the closed form of Theorem 7.1: the parameter rho is the root of kappa_A(beta, rho) = kappa,
enclosed by the interval Newton method, which also proves that it exists and is unique in the box used.

Run:  python3 cap_twist2.py [number of parameter subintervals]  > ../logs/cap_twist2.log
"""

import sys
from flint import arb, fmpq
from balljet import *

PI = arb.pi()


# ---------------------------------------------------------------- closed form of the asymmetric motion (Theorem 7.1)
def kappaA_jet(beta, r):
    """kappa_A = cos(psi) K(rho) as a jet in (beta, rho); beta, r jets"""
    s = beta * (PI / 2) / jcos(r)
    return jsqrt(1 - s * s) * (jsin(r) / r * (PI * PI / 2) - jcos(r) * 2 - r * jsin(r) * 2)


def solve_rho(beta, kappa, box, it=40):
    """interval Newton for kappa_A(beta, rho) = kappa on the box; beta a ball.  Returns (enclosure, proved)."""
    X = box
    proved = False
    for _ in range(it):
        m = arb(X.mid())
        fm = kappaA_jet(Jet.const(beta), Jet.const(m)).a0() - kappa
        d = kappaA_jet(Jet.const(beta), Jet.var(1, X))[(0, 1)]
        if d.contains(0):
            return X, proved
        Y = m - fm / d
        if X.contains_interior(Y):
            proved = True
        try:
            Z = X.intersection(Y)
        except ValueError:
            return X, False
        if float(Z.rad()) > 0.99 * float(X.rad()):
            return Z, proved
        X = Z
    return X, proved


def approx_rho(beta, kappa):
    """floating-point approximation of the positive root"""
    b = float(beta)
    k = float(kappa)
    import math

    def kA(r):
        s = math.pi * b / 2 / math.cos(r)
        return math.sqrt(1 - s * s) * (math.pi**2 * math.sin(r) / (2 * r) - 2 * math.cos(r) - 2 * r * math.sin(r)) - k

    a, c = 1e-12, math.acos(math.pi * b / 2) - 1e-12
    for _ in range(200):
        m = (a + c) / 2
        if kA(m) > 0:
            a = m
        else:
            c = m
    return (a + c) / 2


def motion_A(beta, rho):
    """phases and speeds of A (rho < 0) or A' (rho > 0) at the walls, as balls"""
    psi_s = PI * beta / (2 * rho.cos())
    cpsi = (1 - psi_s * psi_s).sqrt()
    What = PI * cpsi * rho.sin() / (2 * rho)
    phi = psi_s.asin() - rho
    return dict(phi=phi, delta=PI + 2 * rho, W=What + beta * rho, WL=What - beta * rho)


def margins(beta, o):
    """lower bounds of the speed on the two flights of the motion (positive: no velocity zero)"""
    out = []
    ph, dl, W, WL = o["phi"], o["delta"], o["W"], o["WL"]
    # flight to the left: speed W - [sin(ph + th) - sin(ph) + beta th], 0 <= th <= dl; critical points cos = -beta
    f1 = lambda th: (ph + th).sin() - ph.sin() + beta * th
    c1 = (-beta).acos()
    tL = ph + dl
    L2 = 2 * PI - dl
    f2 = lambda th: tL.sin() - (tL + th).sin() + beta * th
    c2 = beta.acos()
    for f, start, length, cc, speed in ((f1, ph, dl, c1, W), (f2, tL, L2, c2, WL)):
        m = None
        cand = [arb(0), length]
        for n in range(-2, 4):
            for u in (cc + 2 * n * PI, -cc + 2 * n * PI):
                th = u - start
                if not (th < 0 or th > length):  # possibly inside the flight: keep it
                    cand.append(th)
        for th in cand:
            v = lo(speed - f(th))
            m = v if m is None else m.min(v)
        out.append(m)
    return out


# ---------------------------------------------------------------- flights and maps in the coordinates (phase, W^2/2)
def flight_left(phi, W, beta, kappa, th0):
    F = lambda th: W * th + jcos(phi + th) - jcos(phi) + th * jsin(phi) - th * th * (beta / 2) - kappa
    dF = lambda th: W - jsin(phi + th) + jsin(phi) - th * beta
    th = implicit_time(F, dF, th0)
    return th, dF(th)


def flight_right(t1, WL, beta, kappa, th0):
    F = lambda th: WL * th - jcos(t1 + th) + jcos(t1) - th * jsin(t1) - th * th * (beta / 2) - kappa
    dF = lambda th: WL + jsin(t1 + th) - jsin(t1) - th * beta
    th = implicit_time(F, dF, th0)
    return th, dF(th)


def reduced_map_jet(beta, kappa, phis, Ws):
    phi = Jet.var(0, phis)
    W = jsqrt(Jet.var(1, Ws * Ws / 2) * 2)
    th, Wp = flight_left(phi, W, beta, kappa, PI)
    return [phi + th - PI - phis, Wp * Wp * arb("0.5") - Ws * Ws / 2]


def return_map_jet(beta, kappa, o):
    phi = Jet.var(0, o["phi"])
    W = jsqrt(Jet.var(1, o["W"] * o["W"] / 2) * 2)
    th1, WL = flight_left(phi, W, beta, kappa, o["delta"])
    t1 = phi + th1
    th2, W2 = flight_right(t1, WL, beta, kappa, 2 * PI - o["delta"])
    return [t1 + th2 - 2 * PI - o["phi"], W2 * W2 * arb("0.5") - o["W"] * o["W"] / 2]


def coefficients_A(beta, kappa, rad):
    """Birkhoff coefficients of A at the parameter ball beta (values, and derivatives with respect to beta)"""
    r0 = arb(approx_rho(beta, kappa))
    rho, proved = solve_rho(beta, kappa, -r0 + arb(0, rad))
    k = kappaA_jet(Jet.var(0, beta), Jet.var(1, rho))
    drho = -k[(1, 0)] / k[(0, 1)]  # derivative of the root rho(beta)
    m = margins(beta, motion_A(beta, rho))
    o = motion_A(Dual(beta, 1), Dual(rho, drho))
    G = return_map_jet(Dual(beta, 1), kappa, o)
    ok0 = G[0].a0().contains(0) and G[1].a0().contains(0)
    return birkhoff5(G), m, proved and ok0, rho


def values(r):
    """the results of birkhoff5 without the derivatives"""
    q = dict(r)
    for key in ("theta", "cos", "b1", "b2", "check1", "check2", "check3", "area", "det"):
        q[key] = val(r[key])
    return q


if __name__ == "__main__":
    nsub = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    print("ball arithmetic with %d bits; Taylor degree %d" % (ctx.prec, Jet.N))
    print()
    print("cross-check with Table 22: S1 at (0.5, 2), reduced map g")
    beta = arb("0.5")
    kappa = arb(2)
    phis = (PI * beta / 2).asin()
    Ws = (kappa + 2 * phis.cos()) / PI
    report("S1", birkhoff5(reduced_map_jet(beta, kappa, phis, Ws)))
    print()
    print("asymmetric motion A, return map G, kappa = 2, single parameter values")
    for bs in ("0.42", "0.4", "0.40003", "0.44"):
        r, m, proved, rho = coefficients_A(arb(bs), kappa, 1e-6)
        print(
            " beta = %s: rho in %s, unique in its box: %s; speed on the two flights >= %s, %s"
            % (bs, dec(rho, 14), proved, down(m[0], 6), down(m[1], 6))
        )
        report("A", values(r))
        print("     d b1/d beta in %s" % dec(r["b1"].d, 12))
    print()
    a = fmpq(4, 10)
    b = fmpq(40003, 100000)
    print("all beta in [0.4, 0.40003], kappa = 2, %d subintervals" % nsub)
    allok = True
    acc = {}

    def upd(key, x):
        acc[key] = x if key not in acc else acc[key].union(x)

    for k in range(nsub):
        l = a + (b - a) * k / nsub
        h = a + (b - a) * (k + 1) / nsub
        beta = ball(arb(l), arb(h))
        mid = arb((l + h) / 2)
        r, m, proved, rho = coefficients_A(beta, kappa, 1e-5)
        rm, mm, pm, _ = coefficients_A(mid, kappa, 1e-6)
        # mean value form: b2(beta) = b2(mid) + b2'(.)(beta - mid), with the derivative enclosed on the subinterval
        b2 = rm["b2"].v + r["b2"].d * (beta - mid)
        try:
            b2 = b2.intersection(r["b2"].v)
        except ValueError:
            allok = False
            print("  subinterval %d: inconsistent enclosures" % k)
        nr = min((v.lower() for v in r["nonres"].values()), key=float)
        ok = proved and pm and m[0] > 0 and m[1] > 0 and b2 < 0 and r["b1"].d < 0 and arb(nr) > 0
        allok = allok and ok
        upd("db1", r["b1"].d)
        upd("b2", b2)
        upd("cos", val(r["cos"]))
        upd("nr", arb(nr))
        upd("m", m[0].min(m[1]))
        if not ok:
            print("  subinterval %d: FAILED" % k)
        elif k % (nsub // 6) == 0:
            print("  subinterval %4d: b2 in %s, d b1/d beta in %s" % (k, dec(b2, 6), dec(r["b1"].d, 6)))
        sys.stdout.flush()
    print(" checks passed on all subintervals: %s" % allok)
    print(" for every beta in [0.4, 0.40003] (bounds rounded outward):")
    print("   %s <= b2 <= %s" % (down(acc["b2"], 1), up(acc["b2"], 1)))
    print("   %s <= d b1/d beta <= %s" % (down(acc["db1"], 1), up(acc["db1"], 1)))
    print("   %s <= cos(theta) <= %s" % (down(acc["cos"], 6), up(acc["cos"], 6)))
    print("   |lambda^m - 1| >= %s for m = 1, ..., 6" % down(acc["nr"], 5))
    print("   speed along the motion >= %s" % down(acc["m"], 5))
    print()
    print("the zero beta_0 of b1 in (0.4, 0.40003), by certified signs of b1")
    l = a
    h = b
    for it in range(60):
        c = (l + h) / 2
        r, m, proved, _ = coefficients_A(arb(c), kappa, 1e-6)
        if r["b1"].v > 0:
            l = c
        elif r["b1"].v < 0:
            h = c
        else:
            break
    print("   beta_0 in (%s, %s)" % (down(arb(l), 20), up(arb(h), 20)))
    r, m, proved, _ = coefficients_A(ball(arb(l), arb(h)), kappa, 1e-6)
    print(
        "   at beta_0: theta/(2 pi) in %s, d b1/d beta in %s, b2 in %s"
        % (dec(val(r["theta"]) / (2 * PI), 12), dec(r["b1"].d, 10), dec(r["b2"].v, 10))
    )
