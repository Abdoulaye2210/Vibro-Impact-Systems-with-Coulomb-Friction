"""Enclosure of the fixed point A and of the matrix D Phi(A) at the reference point (beta, kappa) = (2/5, 2), F = omega = 1, in ball
arithmetic (python-flint).  The parameter rho of the closed form of the asymmetric motions is enclosed by the interval Newton test; the
state at t = 0 and the product of the flight matrices and of the saltation matrices are then evaluated on the enclosure.
"""

from flint import arb, arb_series, ctx
import flint

ctx.prec = 256
ctx.cap = 2
b, k, pi = arb(2) / 5, arb(2), arb.pi()


def kA(r):
    s = pi * b / 2 / r.cos()
    return (1 - s * s).sqrt() * (pi * pi / 2 * r.sin() / r - 2 * r.cos() - 2 * r * r.sin())


m = arb("0.36233756144745432")
for _ in range(8):  # floating point improvement of the midpoint
    d = kA(arb_series([m, 1])).coeffs()[1]
    m = (m - (kA(m) - k) / d).mid()
U = m + arb(0, "1e-60")
d = kA(arb_series([U, 1])).coeffs()[1]
N = m - (kA(m) - k) / d
assert d < 0 or d > 0
assert U.contains_interior(N), "interval Newton test"
r = N
print("rho =", r.str(45))
psi = (pi * b / 2 / r.cos()).asin()
ph = psi + r
dl = pi - 2 * r
Wh = pi * psi.cos() * r.sin() / (2 * r)
W, V = Wh - b * r, Wh + b * r  # speeds after the right and after the left impact
pl = ph + dl
u = 2 * pi - pl
x = -1 + (V - pl.sin()) * u - 1 + pl.cos() - b * u * u / 2
v = V - pl.sin() - b * u
# margins: the smallest speed on the two flights
ys = pi / 2 + b.asin()
g1 = W + ph.sin() + b * ph - (ys.sin() + b * ys)
pm = pl - pi
g2 = V + pm.sin() + b * pm - (ys.sin() + b * ys)
print("smallest speeds on the two flights:", g1.str(15), g2.str(15))
assert g1 > 0 and g2 > 0


def mul(A, B):
    return [
        [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
        [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]],
    ]


F = lambda t: [[arb(1), t], [arb(0), arb(1)]]
S = lambda c, w: [[arb(-1), arb(0)], [2 * c / w, arb(-1)]]
M = mul(F(u), mul(S(pl.cos(), -V), mul(F(dl), mul(S(ph.cos(), W), F(ph)))))
tr, dt = M[0][0] + M[1][1], M[0][0] * M[1][1] - M[0][1] * M[1][0]
th = (tr / 2).acos()
print("impacts at t =", ph.str(30), "and", pl.str(30))
print("A = (", x.str(35), ",", v.str(35), ")")
for i in range(2):
    for j in range(2):
        print("D Phi(A)[%d][%d] =" % (i + 1, j + 1), M[i][j].str(35))
print("trace =", tr.str(35))
print("determinant =", dt.str(20))
assert dt.contains(1)
print("theta =", th.str(30), " rotation number =", (th / (2 * pi)).str(30))
for q in range(1, 7):
    z = 2 - 2 * (q * th).cos()
    print("|lambda^%d - 1| = %s" % (q, z.sqrt().str(12)))
print("python-flint", flint.__version__)
