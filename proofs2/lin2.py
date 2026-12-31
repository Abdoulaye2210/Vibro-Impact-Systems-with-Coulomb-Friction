"""Second proof of Proposition U.1: the fixed point A of the stroboscopic map at (0.4, 2) and D Phi(A).
The fixed point is found from the flights between the walls (Krawczyk operator, bk2.fixed_point), the derivative by following the state
(x, v) at t = 0 with truncated power series of degree one; no closed form of Theorem 7.1 and no product formula is used.
"""

import math
from flint import arb, acb, ctx
import bk2, stick2
from bk2 import *

ctx.prec = 256
setup(0, 0)
PIb = arb.pi()
be = TM(arb("0.4"))
P = stick2.params("0.4", "2")
ph, E, g = bk2.guess_A(0.4)
ph, E, g = fixed_point(acb(ph), acb(E), be, 2, (-1, 1), g, 2 * PIb)
p, e, ths, vs = compose_flights(R1, ph, E, be, 2, (-1, 1), g)
t1, W = ph, (E * 2).sqrt()
t2, WL = t1 + ths[0], vs[0]  # impacts on the right and on the left wall, speeds after them
print("impacts at t1 = %s, t2 = %s" % (t1.c0().real.str(22), t2.c0().real.str(22)))
T2 = TM(2 * PIb)
x0 = stick2.pos(T2, t2, TM(arb(-1)), WL, 1, P)
v0 = stick2.vel(T2, t2, WL, 1, P)
print("A = (%s, %s)" % (x0.c0().real.str(25), v0.c0().real.str(25)))
one = lambda c: R1.const(c)
half = arb(1) / 2


def V(t, t0, v, sg):
    a, b = psincos(R1, t)[0], psincos(R1, t0)[0]
    return sub(add(v, sub(a, b)), scal(P.b * sg, sub(t, t0)))


def X(t, t0, x, v, sg):
    d = sub(t, t0)
    (s0, c0), (s1, c1) = psincos(R1, t0), psincos(R1, t)
    return sub(sub(add(add(x, R1.mul(v, d)), sub(c0, c1)), R1.mul(d, s0)), scal(P.b * sg * half, R1.mul(d, d)))


def hit(t0, x, v, sg, wall, tc):
    """time of the impact as a series: value tc, linear terms by one Newton step"""
    t = one(tc)
    D = X(t, t0, x, v, sg)
    D[0] = ZERO
    vv = V(t, t0, v, sg)
    t = sub(t, scal(1 / vv[0].c0(), D))
    w = V(t, t0, v, sg)
    return t, w


x, v = R1.var(0, x0), R1.var(1, v0)
t0 = one(TM(arb(0)))
ta, w = hit(t0, x, v, 1, 1, t1)
tb, w2 = hit(ta, one(TM(arb(1))), scal(-1, w), -1, -1, t2)
te = one(T2)
xe = X(te, tb, one(TM(arb(-1))), scal(-1, w2), 1)
ve = V(te, tb, scal(-1, w2), 1)
D = [[xe[1], xe[2]], [ve[1], ve[2]]]
D = [[d.c0().real for d in r] for r in D]
print("return: ", (xe[0] - x0).c0().real.str(3), (ve[0] - v0).c0().real.str(3))
print("D Phi(A) = [[%s, %s], [%s, %s]]" % tuple(d.str(20) for r in D for d in r))
tr = D[0][0] + D[1][1]
th = (tr / 2).acos()
print(
    "trace %s, det - 1 = %s, theta = %s, rotation number %s"
    % (tr.str(20), (D[0][0] * D[1][1] - D[0][1] * D[1][0] - 1).str(3), th.str(20), (th / (2 * PIb)).str(20))
)
print("min |lambda^m - 1|, m = 1..6: %s" % min(float((2 - 2 * (m * th).cos()).sqrt().lower()) for m in range(1, 7)))
want = (
    "0.10027988984419672",
    "0.54194330676645946",
    "1.12010469563888",
    "-3.28773204260825",
    "0.84258812398276",
    "-1.58039153021281",
    "-0.46028683457392888",
    "1.80302138035850055",
    "0.28695976518442772",
)
have = [x0.c0().real, v0.c0().real, D[0][0], D[0][1], D[1][0], D[1][1], tr, th, th / (2 * PIb)]


def digits(h, w):  # the printed decimal is the number cut off after its last digit
    u = arb(10) ** (-len(w.split(".")[1]))
    a = arb(w)
    d = (h - a) * (1 if not w.startswith("-") else -1)
    return bool(d >= -arb("1e-30") and d < u)


print("all printed digits correct:", all(digits(h, w) for h, w in zip(have, want)))
