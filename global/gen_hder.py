"""Writes hder.inc: the partial derivatives of order 2, 3 and 4 of the generating function h of the reduced map g, as C++ code.
h(phi, phi') with crossing time tau = pi + phi' - phi in the variables (x, tau); d1 = d/dx - d/dtau, d2 = d/dtau.   Run: python3 gen_hder.py
"""

import sympy as sp

x, k, b, tau = sp.symbols("x kappa beta tau")
J1 = tau / 2 - (sp.sin(2 * x + 2 * tau) - sp.sin(2 * x)) / 4
J2 = 2 * b * (-tau * sp.cos(x + tau) + sp.sin(x + tau) - sp.sin(x))
J3 = b**2 * tau**3 / 3
M = sp.cos(x) - sp.cos(x + tau) + b * tau**2 / 2
h = (
    -(k**2) / (2 * tau)
    - k / tau * (sp.cos(x) - sp.cos(x + tau))
    - k * b * (2 * x + tau) / 2
    + (J1 + J2 + J3 - M**2 / tau) / 2
)
d1 = lambda f: sp.diff(f, x) - sp.diff(f, tau)
d2 = lambda f: sp.diff(f, tau)
S0, C0, S1, C1, q = sp.symbols("S0 C0 S1 C1 q")  # sin x, cos x, sin(x + tau), cos(x + tau), 1/tau


def reduce(e):
    e = sp.expand(
        sp.expand_trig(
            e.subs(
                {
                    sp.sin(2 * x + 2 * tau): 2 * S1 * C1,
                    sp.cos(2 * x + 2 * tau): 1 - 2 * S1**2,
                    sp.sin(2 * x): 2 * S0 * C0,
                    sp.cos(2 * x): 1 - 2 * S0**2,
                    sp.sin(x + tau): S1,
                    sp.cos(x + tau): C1,
                    sp.sin(x): S0,
                    sp.cos(x): C0,
                }
            )
        )
    )
    return sp.expand(e)


out = []
names = []
for n in (2, 3, 4):
    for j in range(n + 1):
        f = h
        for _ in range(n - j):
            f = d1(f)
        for _ in range(j):
            f = d2(f)
        e = reduce(f)
        out.append(sp.horner(sp.expand(e.subs(tau, 1 / q)), q) if False else e)
        names.append("h[%d]" % len(names))
rep, red = sp.cse(out, symbols=sp.numbered_symbols("t"), optimizations="basic")


def cpp(e):
    if e.is_Symbol:
        return {"x": "x", "kappa": "k", "beta": "b", "tau": "u"}.get(e.name, e.name)
    if e.is_Rational:
        return ("T(%s.0)" % e.p) if e.q == 1 else "T(I(%s) / I(%s))" % (e.p, e.q)
    if e.is_Add:
        return "(" + " + ".join(cpp(a) for a in e.args) + ")"
    if e.is_Mul:
        return "(" + " * ".join(cpp(a) for a in e.args) + ")"
    if e.is_Pow:
        p, n = e.args
        assert n.is_Integer
        return "pw(%s, %d)" % (cpp(p), int(n))
    raise ValueError(e)


with open("hder.inc", "w") as f:
    f.write("// written by gen_hder.py: h[0..2] = h20, h11, h02; h[3..6] = h30, ..., h03; h[7..11] = h40, ..., h04\n")
    f.write(
        "template <class T> static T pw(const T& x, int n) { T r(1.0); for (int i = 0; i < (n < 0 ? -n : n); i++) r = r * x; return n < 0 ? T(1.0) / r : r; }\n"
    )
    f.write(
        "template <class T> static void hder(const T& x, const T& u, const T& k, const T& b, T* h) {\n    T S0, C0, S1, C1; sc(x, S0, C0); sc(x + u, S1, C1);\n"
    )
    for s, e in rep:
        f.write("    T %s = %s;\n" % (s.name, cpp(e)))
    for n, e in zip(names, red):
        f.write("    %s = %s;\n" % (n, cpp(e)))
    f.write("}\n")
print(len(rep), "common subexpressions")
