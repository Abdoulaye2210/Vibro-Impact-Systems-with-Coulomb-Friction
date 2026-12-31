"""The expansions of Theorem 7.1(e) at the pitchfork, in exact symbolic arithmetic.

With s = pi*beta/2 and C = sqrt(1 - s^2) the closed form is expanded in powers of rho.  Every printed identity is the simplification to
zero of the difference of the two sides.  Run:  python3 asym_series.py"""

import math

import sympy as sp

s, r = sp.symbols("s rho", positive=True)
pi = sp.pi
C = sp.sqrt(1 - s**2)
beta = 2 * s / pi


def coefficients(expr, n):
    e = sp.series(expr, r, 0, n + 1).removeO()
    return [sp.simplify(e.coeff(r, k)) for k in range(n + 1)]


def zero(name, expr):
    e = sp.simplify(sp.expand(sp.simplify(expr)))
    assert e == 0, (name, e)
    print("exact: " + name)


def main():
    sinpsi = s / sp.cos(r)
    cospsi = sp.sqrt(1 - sinpsi**2)
    K = pi**2 * sp.sin(r) / (2 * r) - 2 * sp.cos(r) - 2 * r * sp.sin(r)
    kap = coefficients(cospsi * K, 2)
    kpf = (pi**2 - 4) / 2 * C
    zero("kappa_A(beta, 0) = kappa_pf(beta)", kap[0] - kpf)
    zero("the coefficient of rho in kappa_A is zero", kap[1])
    zero(
        "rho^2 = 2 C (kappa_pf - kappa) / (2 + pi^2/6 - pi^2 beta^2 (1 - pi^2/12)) to first order",
        -kap[2] - (2 + pi**2 / 6 - pi**2 * beta**2 * (1 - pi**2 / 12)) / (2 * C),
    )
    # the trace, from the product of the four matrices
    Wm = pi * cospsi * sp.sin(r) / (2 * r)
    W, WL = Wm + beta * r, Wm - beta * r
    cosphi = cospsi * sp.cos(r) + sinpsi * sp.sin(r)  # phi = psi - rho
    cosleft = -(cospsi * sp.cos(r) - sinpsi * sp.sin(r))  # phi + delta = psi + rho + pi
    aR, aL = 2 * cosphi / W, -2 * cosleft / WL
    tr = coefficients(2 - 2 * pi * (aL + aR) + aL * aR * (pi**2 - 4 * r**2), 2)
    zero("trace of A equals 2 at rho = 0", tr[0] - 2)
    zero("the coefficient of rho in the trace is zero", tr[1])
    zero(
        "the coefficient of rho^2 is -8 (2 pi^2 + 24 - pi^2 beta^2 (12 - pi^2)) / (3 pi^2 C^2)",
        tr[2] + 8 * (2 * pi**2 + 24 - pi**2 * beta**2 * (12 - pi**2)) / (3 * pi**2 * C**2),
    )
    zero("trace of A = 2 - 64 (kappa_pf - kappa) / (pi^2 C) to first order", tr[2] / (-kap[2]) + 64 / (pi**2 * C))
    # the symmetric motion
    k = sp.symbols("kappa", positive=True)
    ts = (2 - 2 * pi**2 * C / (k + 2 * C)) ** 2 - 2
    zero("trace of S1 equals 2 at kappa_pf", ts.subs(k, kpf) - 2)
    zero(
        "trace of S1 = 2 + 32 (kappa_pf - kappa) / (pi^2 C) to first order",
        sp.diff(ts, k).subs(k, kpf) + 32 / (pi**2 * C),
    )
    # numerical confirmation at small rho
    import asym_closed as ac

    for b in (0.2, 0.4, 0.55):
        c = ac.C(b)
        for q in (0.02, 0.01):
            d = ac.kappa_pf(b) - ac.kappa_A(b, q)
            print(
                "beta = %.2f, rho = %.2f: quotients of the closed form and the expansions: rho^2 %.6f, trace of A %.6f"
                % (
                    b,
                    q,
                    q * q / (2 * c * d / (2 + math.pi**2 / 6 - (math.pi * b) ** 2 * (1 - math.pi**2 / 12))),
                    (2 - ac.trace(b, q)) / (64 * d / (math.pi**2 * c)),
                )
            )


if __name__ == "__main__":
    main()
