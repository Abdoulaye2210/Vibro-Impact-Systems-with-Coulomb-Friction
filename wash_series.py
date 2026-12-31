"""The expansions of Theorem 10.1 for wide gaps, in exact symbolic arithmetic.

The flight equation of the reduced map is solved in powers of h = kappa^(-1/2), with W = kappa/pi + (2/pi) cos(phi) - kappa^(1/2) P, and one
step of the map is compared with the formulas of the theorem up to the order h^2.  Run:  python3 wash_series.py"""

import sympy as sp

h, phi, P, b = sp.symbols("h phi P beta", real=True)
t1, t2, t3 = sp.symbols("t1 t2 t3", real=True)
pi = sp.pi


def order(expr, n):
    """coefficients of h^0, ..., h^n"""
    e = sp.series(expr, h, 0, n + 1).removeO()
    return [sp.simplify(sp.expand(e).coeff(h, k)) for k in range(n + 1)]


def zero(name, expr):
    e = sp.simplify(sp.expand(sp.simplify(expr)))
    assert e == 0, (name, e)
    print("exact: " + name)


def main():
    dV = 2 * sp.sin(phi) - pi * b
    W = 1 / (pi * h**2) + 2 * sp.cos(phi) / pi - P / h
    Th = t1 * h + t2 * h**2 + t3 * h**3
    th = pi + Th
    # h^2 times the flight equation; sines and cosines of phi + pi + Theta
    eq = sp.expand(h**2 * (W * th - 1 / h**2 - sp.cos(phi + Th) - sp.cos(phi) + th * sp.sin(phi) - b * th**2 / 2))
    c = order(eq, 3)
    zero("the terms of order zero cancel", c[0])
    s1 = sp.solve(c[1], t1)[0]
    s2 = sp.simplify(sp.solve(c[2].subs(t1, s1), t2)[0])
    s3 = sp.simplify(sp.solve(c[3].subs({t1: s1, t2: s2}), t3)[0])
    T = s1 * h + s2 * h**2 + s3 * h**3
    step = (1 + pi * h * P) * (h * pi**2 * P - h**2 * pi**2 * dV / 2)
    d = order(T - step, 2)
    for k in (0, 1, 2):
        zero("phi' - phi agrees with the formula at the order h^%d" % k, d[k])
    # P' from the arrival speed, with sin(phi + T) and cos(phi + T) expanded to the order h^3
    sT = sp.sin(phi) * (1 - T**2 / 2) + sp.cos(phi) * (T - T**3 / 6)
    cT = sp.cos(phi) * (1 - T**2 / 2) - sp.sin(phi) * (T - T**3 / 6)
    W1 = W + sT + sp.sin(phi) - b * (pi + T)
    P1 = sp.expand(h * (1 / (pi * h**2) + 2 * cT / pi - W1))
    dV1 = 2 * sT - pi * b
    target = sp.expand(P - h * (1 + pi * h * P) * (dV + dV1) / 2)
    for k in (0, 1, 2):
        zero("P' agrees with the formula at the order h^%d" % k, P1.coeff(h, k) - target.coeff(h, k))
    # energy: with d = phi' - phi and e = P' - P, cos(phi + d) = cos(phi) - d sin(phi) - d^2 cos(phi)/2 + O(h^3)
    d = sum(sp.expand(T).coeff(h, k) * h**k for k in (1, 2))
    e = sum(P1.coeff(h, k) * h**k for k in (1, 2))
    H = sp.expand(pi**2 * (P * e + e**2 / 2) + 2 * d * sp.sin(phi) + d**2 * sp.cos(phi) - pi * b * d)
    for k in (0, 1, 2):
        zero("the energy of the pendulum changes by O(h^3): order h^%d" % k, H.coeff(h, k))
    C, k = sp.symbols("C kappa", positive=True)
    # rotation angle of S1: cos(theta) = 1 - pi^2 C / (kappa + 2 C)
    x = sp.series(sp.acos(1 - pi**2 * C * h**2 / (1 + 2 * C * h**2)), h, 0, 3).removeO()
    zero(
        "rotation angle of S1 = pi h sqrt(2 C) (1 + O(h^2))",
        sp.simplify(x.subs(h, sp.Symbol("q", positive=True)) - pi * sp.Symbol("q", positive=True) * sp.sqrt(2 * C)),
    )


if __name__ == "__main__":
    main()
