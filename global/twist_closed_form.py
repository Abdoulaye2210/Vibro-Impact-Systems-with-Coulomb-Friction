"""Closed form of the first Birkhoff coefficient b1 of the symmetric motion S1 (exact computation).

The averaged action of the invariant curves near a fixed point of a map with the generating function h(x, x') gives
   b1 = (8/(B^2 sin^2 th)) [ K4 - G0^2/(4 B (1-cos th)) - |G2|^2/(2 B (cos 2th - cos th)) ],   B = h_12,  h_11+h_22 = -2 B cos th,
   G0 = (h111+h112+h122+h222 + 2 (h112+h122) cos th)/4,
   |G2|^2 = [(h111+h222+(h112+h122)(2 cos th+cos 2th))/8]^2 + [(h112-h122) sin th (1-cos th)/4]^2,
   K4 = (h1111+h2222+4 (h1112+h1222) cos th+(4+2 cos 2th) h1122)/64.
The program computes the derivatives of the generating function of the reduced map at S1 exactly, inserts them and compares the result
with the closed form of the paper.  All steps are identities between rational functions of C = cos phi_1, S = sin phi_1, W and pi with S^2 = 1-C^2.
"""

import sympy as sp

x, y, k, b = sp.symbols("x y kappa beta")
C, S, W, p = sp.symbols("C S W p")  # p stands for pi
s = sp.symbols("s")
tau = sp.symbols("tau")
# N = int_0^tau (sin(x+s)+b s)^2 ds - (int_0^tau (sin(x+s)+b s) ds)^2/tau
v = sp.sin(x + s) + b * s
J1 = sp.integrate(sp.expand((sp.sin(x + s)) ** 2), (s, 0, tau))
J2 = 2 * b * sp.integrate(s * sp.sin(x + s), (s, 0, tau))
J3 = b**2 * tau**3 / 3
M = sp.cos(x) - sp.cos(x + tau) + b * tau**2 / 2
N = J1 + J2 + J3 - M**2 / tau
h = -(k**2) / (2 * tau) - k / tau * (sp.cos(x) - sp.cos(x + tau)) - k * b * (2 * x + tau) / 2 + N / 2
# h as a function of (phi, phi') with tau = phi'-phi+pi:  d/dphi' = d/dtau,  d/dphi = d/dx - d/dtau
d1 = lambda f: sp.diff(f, x) - sp.diff(f, tau)
d2 = lambda f: sp.diff(f, tau)


def at(f):
    # values at S1: tau = pi, x = phi_1; beta = 2 S/pi, kappa = pi W - 2 C
    f = f.subs({sp.cos(x + tau): -sp.cos(x), sp.sin(x + tau): -sp.sin(x)})
    f = sp.expand_trig(f.subs(tau, sp.pi))
    f = f.subs({sp.sin(x): S, sp.cos(x): C}).subs({b: 2 * S / sp.pi, k: sp.pi * W - 2 * C}).subs(sp.pi, p)
    n, d = sp.fraction(sp.together(sp.expand(f)))
    n = sp.rem(sp.Poly(sp.expand(n), S), sp.Poly(S**2 - 1 + C**2, S)).as_expr()
    return sp.together(n / d)


def red(f):
    n, d = sp.fraction(sp.together(f))
    P = sp.Poly(S**2 - 1 + C**2, S)
    n = sp.rem(sp.Poly(sp.expand(n), S), P).as_expr()
    d = sp.rem(sp.Poly(sp.expand(d), S), P).as_expr()
    return sp.cancel(n / d)


der = {}


def D(i, j):
    f = h
    for _ in range(i):
        f = d1(f)
    for _ in range(j):
        f = d2(f)
    return at(f)


E = red(-D(1, 0))
Ep = red(D(0, 1))
print("E - W^2/2:", sp.simplify(E - W**2 / 2), "  E' - W^2/2:", sp.simplify(Ep - W**2 / 2))
B = red(D(1, 1))
cth = red(-(D(2, 0) + D(0, 2)) / (2 * B))
print("B =", sp.factor(B), "  1-cos th =", sp.factor(1 - cth))
c2 = 2 * cth**2 - 1
s2 = red(1 - cth**2)
h30, h21, h12, h03 = [red(D(3 - j, j)) for j in range(4)]
h40, h31, h22, h13, h04 = [red(D(4 - j, j)) for j in range(5)]
G0 = red((h30 + h21 + h12 + h03 + 2 * (h21 + h12) * cth) / 4)
G2r = red((h30 + h03 + (h21 + h12) * (2 * cth + c2)) / 8)
G2sq = red(G2r**2 + (h21 - h12) ** 2 * s2 * (1 - cth) ** 2 / 16)
K4 = red((h40 + h04 + 4 * (h31 + h13) * cth + (4 + 2 * c2) * h22) / 64)
b1 = red(8 / (B**2 * s2) * (K4 - G0**2 / (4 * B * (1 - cth)) - G2sq / (2 * B * (c2 - cth))))
P = (
    2 * p * (4 + p**2) * C**5
    - 16 * C**4 * W
    - (2 * p**3 - 4 * p) * C**3 * W**2
    - 8 * p * C**3
    + 2 * p**2 * C**2 * W**3
    - (4 * p**2 - 16) * C**2 * W
    + (2 * p + 4 * p**3) * C * W**2
    - 5 * p**2 * W**3
)
closed = P / (4 * p * C**2 * W**3 * (p * C - 2 * W) * (2 * p * C - 3 * W))
print("b1 =", sp.factor(b1))
print("difference to the closed form:", sp.simplify(red(b1 - closed)))
import math

for be, ka in [(0.50, 2), (0.55, 2), (0.60, 2), (0.45, 3.5), (0.20, 8), (0.3, 10)]:
    c = math.sqrt(1 - math.pi**2 * be**2 / 4)
    print(be, ka, float(closed.subs({C: c, W: (ka + 2 * c) / math.pi, p: math.pi})))
