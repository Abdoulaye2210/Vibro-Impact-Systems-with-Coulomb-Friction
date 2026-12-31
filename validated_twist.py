"""Rotation angle and first Birkhoff coefficient of the locked motions S1 and A in interval arithmetic
(Theorems 8.5(b) and 8.6(a), (b), (c), Table 21; Appendix S.3 describes the four steps).

Every number is an interval with end points of 45 decimal digits; the printed statements hold for the exact values.  Units F = omega = 1.
Run:  python3 validated_twist.py        (about a second; the output is stored in logs/validated_twist.log)
"""

import sys
import time

import mpmath as mp
from ivjet import DEG, IDX, POS, Cx, Jet, arccos, arcsin, both_ends, hi, hull, implicit, iv, lo, rad, root

TWO = iv.mpf(2)


def num(s):
    return iv.mpf(str(s))


# step 1: the periodic motions


def motion_S1(beta, kappa):
    s = iv.pi * beta / 2
    phi = arcsin(s)
    W = (kappa + 2 * iv.sqrt(1 - s * s)) / iv.pi
    return dict(phi=phi, delta=iv.mpf(iv.pi), W=W, WL=W)


def branch(beta, rho):
    """psi, kappa_A(beta, rho) and its derivative with respect to rho, from the closed form"""
    c, s = iv.cos(rho), iv.sin(rho)
    sp = iv.pi * beta / (2 * c)
    cp = iv.sqrt(1 - sp * sp)
    K = iv.pi**2 * s / (2 * rho) - 2 * c - 2 * rho * s
    dK = iv.pi**2 * (rho * c - s) / (2 * rho**2) - 2 * rho * c
    return sp, cp, cp * K, -(sp * sp / cp) * (s / c) * K + cp * dK


def rho_A(beta, kappa, U):
    """the unique root in U of kappa_A(beta, rho) = kappa, for every beta in the interval beta"""
    return root(lambda r: branch(beta, r)[2] - kappa, lambda r: branch(beta, r)[3], U)


def float_rho(beta, kappa):
    f = (
        lambda r: mp.sqrt(1 - (mp.pi * beta / (2 * mp.cos(r))) ** 2)
        * (mp.pi**2 * mp.sin(r) / (2 * r) - 2 * mp.cos(r) - 2 * r * mp.sin(r))
        - kappa
    )
    return -mp.findroot(
        f, (mp.mpf("0.01"), mp.acos(mp.pi * beta / 2) - mp.mpf("0.001")), solver="anderson", tol=mp.mpf(10) ** -40
    )


def motion_A(beta, rho):
    sp, cp = branch(beta, rho)[:2]
    psi = arcsin(sp)
    Wm = iv.pi * cp * iv.sin(rho) / (2 * rho)
    return dict(phi=psi - rho, delta=iv.pi + 2 * rho, W=Wm + beta * rho, WL=Wm - beta * rho)


# step 2: admissibility


def margin(speed, start, length, sign, beta):
    """lower bound of speed - max over the flight of sign*(sin(start + y) - sin(start)) + beta*y, 0 <= y <= length

    The maximum is attained at an end point or where sign*cos(start + y) = -beta."""
    f = lambda y: sign * (iv.sin(start + y) - iv.sin(start)) + beta * y
    values = [f(iv.mpf(0)), f(length)]
    a = arccos(-sign * beta)
    for n in range(-2, 3):
        for y in (a + 2 * n * iv.pi - start, -a + 2 * n * iv.pi - start):
            if hi(y) > 0 and lo(y) < hi(length):
                values.append(f(y))
    return min(lo(speed - v) for v in values)


def margins(m, beta):
    return margin(m["W"], m["phi"], m["delta"], 1, beta), margin(
        m["WL"], m["phi"] + m["delta"], 2 * iv.pi - m["delta"], -1, beta
    )


# step 3: jets in the canonical coordinates (phase, E = W^2/2)


def flight(sign, ph, W, tau, beta, kappa):
    """series of the duration and of the arrival speed of a flight between the walls; sign -1: right to left, 1: left to right"""
    s0, c0 = ph.sin(), ph.cos()
    value = lambda th: W * th + (((ph + th).cos() - c0) + th * s0) * (-sign) - th * th * (beta / 2) - kappa
    slope = lambda th: W + ((ph + th).sin() - s0) * sign - th * beta
    th = implicit(value, slope, tau)
    return th, slope(th), value(Jet.const(tau)).c[0]


def jet_map(m, beta, kappa, full):
    """jet of the reduced map g (full = False) or of the return map G at the motion m; offsets of the fixed point"""
    E0 = m["W"] ** 2 / 2
    ph, E = Jet.var(m["phi"], 1), Jet.var(E0, 2)
    W = (E * 2).sqrt()
    th, W1, r1 = flight(-1, ph, W, m["delta"], beta, kappa)
    ph1 = ph + th
    offs = [r1]
    if full:
        ta, W1, r2 = flight(1, ph1, W1, 2 * iv.pi - m["delta"], beta, kappa)
        ph1 = ph1 + ta - 2 * iv.pi
        offs.append(r2)
    else:
        ph1 = ph1 - iv.pi
    E1 = W1 * W1 * (iv.mpf(1) / 2)
    offs += [ph1.c[0] - m["phi"], E1.c[0] - E0]
    return ph1.with_const(0), E1.with_const(0), offs


# step 4: normal form


def birkhoff(X, Y):
    """theta, b1 and the test quantities of a jet (X, Y) with elliptic linear part (Appendix E)"""
    a, b = list(X.c), list(Y.c)
    if hi(b[POS[1, 0]]) < 0:  # clockwise rotation: conjugate with (X1, X2) -> (X1, -X2)
        a = [x * (-1) ** j for x, (i, j) in zip(a, IDX)]
        b = [x * (-1) ** (j + 1) for x, (i, j) in zip(b, IDX)]
    m11, m12, m21, m22 = a[POS[1, 0]], a[POS[0, 1]], b[POS[1, 0]], b[POS[0, 1]]
    assert lo(m21) > 0
    co = (m11 + m22) / 2
    si = iv.sqrt(1 - co * co)
    ga = iv.sqrt(si / m21)
    L = (ga, (m11 - co) * ga / si, iv.mpf(0), m21 * ga / si)
    # components of L^{-1} T(L Y) as polynomials in z and its conjugate
    z1, z2 = Cx(iv.mpf(1) / 2), Cx(0, -iv.mpf(1) / 2)  # Y1 = z1 (z + zb), Y2 = z2 (z - zb)
    x1 = {(1, 0): z1 * L[0] + z2 * L[1], (0, 1): z1 * L[0] - z2 * L[1]}
    x2 = {(1, 0): z2 * L[3], (0, 1): -(z2 * L[3])}

    def mul(p, q):
        r = {}
        for (i, j), u in p.items():
            for (k, n), v in q.items():
                if i + j + k + n <= DEG:
                    r[i + k, j + n] = r.get((i + k, j + n), Cx(0)) + u * v
        return r

    pw1, pw2 = [{(0, 0): Cx(1)}], [{(0, 0): Cx(1)}]
    for _ in range(DEG):
        pw1.append(mul(pw1[-1], x1))
        pw2.append(mul(pw2[-1], x2))
    T1, T2 = {}, {}
    for u, v, (i, j) in zip(a, b, IDX):
        if i + j:
            for key, w in mul(pw1[i], pw2[j]).items():
                T1[key] = T1.get(key, Cx(0)) + w * u
                T2[key] = T2.get(key, Cx(0)) + w * v
    # det L = 1, so that L^{-1} = ((L22, -L12), (0, L11))
    A = {k: T1[k] * L[3] - T2[k] * L[1] + Cx(0, 1) * (T2[k] * L[0]) for k in T1}
    lam = Cx(co, si)
    lb = lam.bar()
    g20, g11, g02, g21 = A[2, 0] * 2, A[1, 1], A[0, 2] * 2, A[2, 1] * 2
    c1 = g20 * g11 * (lb - 3 + lam * 2) / ((lam * lam - lam) * (lb - 1) * 2)
    c1 = c1 + Cx(g11.abs2()) / (1 - lb) + Cx(g02.abs2()) / ((lam * lam - lb) * 2) + g21 * (iv.mpf(1) / 2)
    t = lb * c1
    return dict(
        theta=arccos(co),
        b1=2 * t.im,
        real=t.re,
        det=m11 * m22 - m12 * m21 - 1,
        lin=(A[1, 0] - lam).abs2(),
        anti=A[0, 1].abs2(),
    )


def run(name, beta, kappa, full, digits):
    b, k = num(beta), num(kappa)
    if name == "S1":
        m, r = motion_S1(b, k), None
        w = 2 * iv.pi**2 * iv.cos(m["phi"]) / (k + 2 * iv.cos(m["phi"]))
        assert lo(2 - w) > -2 and hi(2 - w) < 2, "S1 is not elliptic"
    else:
        r0 = float_rho(mp.mpf(str(beta)), mp.mpf(str(kappa)))
        r = rho_A(b, k, iv.mpf([r0 - mp.mpf("1e-6"), r0 + mp.mpf("1e-6")]))
        m = motion_A(b, r)
    mg = margins(m, b)
    assert min(mg) > 0, "the motion is not zero-free"
    X, Y, offs = jet_map(m, b, k, full)
    q = birkhoff(X, Y)
    assert lo(q["real"]) <= 0 <= hi(q["real"]) and rad(q["real"]) < mp.mpf("1e-32")
    assert lo(q["det"]) <= 0 <= hi(q["det"]) and rad(q["det"]) < mp.mpf("1e-36")
    assert all(lo(o) <= 0 <= hi(o) and rad(o) < mp.mpf("1e-36") for o in offs)
    th, b1 = both_ends(q["theta"], 14), both_ends(q["b1"], digits)
    assert th is not None and b1 is not None
    print(
        "%-2s %s  beta = %-7s kappa = %-3s  theta = %s   b1 = %+.*f"
        % (name, "map G" if full else "map g", beta, kappa, th, digits, b1)
    )
    print(
        "     radii: theta %s, b1 %s; tests: Re(conj(lambda) c1) %s, det - 1 %s, fixed point %s"
        % tuple(
            mp.nstr(v, 2)
            for v in (rad(q["theta"]), rad(q["b1"]), rad(q["real"]), rad(q["det"]), max(rad(o) for o in offs))
        )
    )
    if r is not None:
        print("     rho = %s (radius %s)" % (both_ends(r, 18), mp.nstr(rad(r), 2)))
    print("     lower bounds of the two margins: %s, %s" % tuple(mp.nstr(mp.floor(v * 10000) / 10000, 6) for v in mg))
    return q


def segment(a, b, kappa, parts):
    """for every beta in [a, b]: one motion A with rho in [-0.3635, -0.3615]; bounds of cos(theta) and of the margins"""
    k = num(kappa)
    U = iv.mpf([mp.mpf("-0.3635"), mp.mpf("-0.3615")])
    A, B = mp.mpf(a), mp.mpf(b)
    lows, highs, mgs = [], [], []
    for n in range(parts):
        be = iv.mpf([A + (B - A) * n / parts, A + (B - A) * (n + 1) / parts])
        if n == 0:
            be = hull(lo(num(a)), hi(be))
        if n == parts - 1:
            be = hull(lo(be), hi(num(b)))
        # one application of the test on the whole of U proves that the root is unique there; the next ones make it narrow
        r = rho_A(be, k, U)
        m = motion_A(be, r)
        de, ph = m["delta"], m["phi"]
        aR, aL = 2 * iv.cos(ph) / m["W"], -2 * iv.cos(ph + de) / m["WL"]
        co = (2 - 2 * iv.pi * (aL + aR) + aL * aR * de * (2 * iv.pi - de)) / 2
        lows.append(lo(co))
        highs.append(hi(co))
        mgs.append(min(margins(m, be)))
    lo5, hi5 = mp.floor(min(lows) * 10**5) / 10**5, mp.ceil(max(highs) * 10**5) / 10**5
    print(
        "beta in [%s, %s], kappa = %s, %d parts: exactly one root rho in [-0.3635, -0.3615]," % (a, b, kappa, parts)
    )
    print(
        "     cos(theta) in [%s, %s], margins at least %s"
        % (mp.nstr(lo5, 6), mp.nstr(hi5, 6), mp.nstr(mp.floor(min(mgs) * 10**5) / 10**5, 6))
    )
    assert min(lows) >= mp.mpf("-0.23146") and max(highs) <= mp.mpf("-0.22598") and min(mgs) > mp.mpf("0.089")


def main():
    t = time.time()
    print(
        "Enclosures in interval arithmetic with 45 digits; both end points of every enclosure round to the printed number"
    )
    s1 = {}
    for be, ka, dg in (
        ("0.50", "2", 10),
        ("0.55", "2", 10),
        ("0.60", "2", 10),
        ("0.45", "3.5", 11),
        ("0.20", "8", 12),
    ):
        s1[be] = run("S1", be, ka, False, dg)
    r = {}
    for be, dg in (("0.42", 10), ("0.44", 9), ("0.3998", 11), ("0.40", 12), ("0.40003", 13), ("0.4002", 11)):
        r[be] = run("A", be, "2", True, dg)
    q = run("S1", "0.50", "2", True, 10)
    d1, d2 = q["theta"] - (2 * iv.pi - 2 * s1["0.50"]["theta"]), q["b1"] + 2 * s1["0.50"]["b1"]
    assert lo(d1) <= 0 <= hi(d1) and lo(d2) <= 0 <= hi(d2)
    print("     consistency: theta(G) = 2 pi - 2 theta(g) and b1(G) = -2 b1(g) hold within the enclosures")
    segment("0.4", "0.4002", "2", 40)
    assert lo(r["0.40"]["b1"]) > 0 > hi(r["0.40003"]["b1"]) and hi(r["0.4002"]["b1"]) < 0
    x = 1 + 2 * iv.cos(s1["0.55"]["theta"])
    print(
        "b1 changes its sign between beta = 0.4 and beta = 0.40003; at (0.55, 2): 1 + 2 cos(theta) = %s"
        % both_ends(x, 7)
    )
    print("all tests passed; %.1f s" % (time.time() - t))


if __name__ == "__main__":
    sys.exit(main())
