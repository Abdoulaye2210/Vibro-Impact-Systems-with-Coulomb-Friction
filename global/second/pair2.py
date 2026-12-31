"""Second proof of the instability of the pair (A, A') for friction proportional to the masses (beta = 0.4, kappa = 2).

The program shares no code with cap_pair.py and uses another description.  It follows the two world lines a and b and not the two particles.
For equal masses each world line is the motion of a single particle.  For the masses 1 + eps (left) and 1 - eps (right) both world lines
receive, at each of their meetings, the same change eps w of the velocity, w = relative speed.  The motion A is taken from its closed form
(one equation for r, solved by the interval Newton method).  The derivatives are computed with numbers c0 + c1 s + c2 eps + c3 s eps,
s^2 = eps^2 = 0, with complex ball coefficients.  So one run gives the derivative of D Phi_eps(Z(eps)) r with respect to eps for a vector r.

Result: the numbers nu^2 for the multipliers lambda (1 +- eps nu + O(eps^2)).       Run: python3 pair2.py > ../../logs/pair2.log
"""

from flint import arb, acb, arb_mat, acb_mat, ctx

ctx.prec = 200
PI, ONE = arb.pi(), arb(1)
BE = arb(2) / 5


class H:
    """c0 + c1 s + c2 eps + c3 s eps"""

    __slots__ = ("c",)

    def __init__(self, c0, c1=0, c2=0, c3=0):
        self.c = tuple(acb(q) for q in (c0, c1, c2, c3))

    @staticmethod
    def of(x):
        return x if isinstance(x, H) else H(x)

    def __add__(self, o):
        o = H.of(o)
        return H(*(p + q for p, q in zip(self.c, o.c)))

    __radd__ = __add__

    def __neg__(self):
        return H(*(-p for p in self.c))

    def __sub__(self, o):
        return self + (-H.of(o))

    def __rsub__(self, o):
        return H.of(o) - self

    def __mul__(self, o):
        a, b = self.c, H.of(o).c
        return H(
            a[0] * b[0],
            a[0] * b[1] + a[1] * b[0],
            a[0] * b[2] + a[2] * b[0],
            a[0] * b[3] + a[3] * b[0] + a[1] * b[2] + a[2] * b[1],
        )

    __rmul__ = __mul__

    def fun(self, f, f1, f2):
        a = self.c
        return H(f, f1 * a[1], f1 * a[2], f1 * a[3] + f2 * a[1] * a[2])

    def inv(self):
        q = 1 / self.c[0]
        return self.fun(q, -q * q, 2 * q * q * q)

    def nil(self):
        return H(0, *self.c[1:])  # without the constant term


def sn(x):
    q = x.c[0]
    return x.fun(q.sin(), q.cos(), -q.sin())


def cs(x):
    q = x.c[0]
    return x.fun(q.cos(), -q.sin(), -q.cos())


def flight(x, v, t0, t, s):
    """position and velocity at the time t of a free flight with the sign s of the velocity"""
    d = t - t0
    return x + d * (v - sn(t0)) + cs(t0) - cs(t) - d * d * (s * BE / 2), v + sn(t) - sn(t0) - d * (s * BE)


def root(f, df, t):
    """the zero of f near the number t: interval Newton method; both functions act on balls"""
    for r in (1e-12, 1e-20, 1e-35, 1e-50):
        X = arb(t, r) if isinstance(t, float) else arb(t.mid(), r)
        N = X.mid() - f(arb(X.mid())) / df(X)
        assert X.contains_interior(N), "Newton"
        t = N
    return t


# ---- the motion A from its closed form
def kap(r):
    sp = PI * BE / 2 / r.cos()
    return (1 - sp * sp).sqrt() * (PI * PI * r.sin() / (2 * r) - 2 * r.cos() - 2 * r * r.sin())


def dkap(X):
    sp, c, s = PI * BE / 2 / X.cos(), X.cos(), X.sin()
    C = (1 - sp * sp).sqrt()
    K = PI * PI * s / (2 * X) - 2 * c - 2 * X * s
    return -sp * sp * (s / c) / C * K + C * (PI * PI * (X * c - s) / (2 * X * X) - 2 * X * c)


q = arb(0.36)
for _ in range(8):
    q = arb((q - (kap(q) - 2) / dkap(q)).mid())
r = root(lambda x: kap(x) - 2, dkap, float(q))
psi = (PI * BE / 2 / r.cos()).asin()
ph = psi + r
W = PI * (2 + 2 * psi.cos() * r.cos()) / (PI * PI - 4 * r * r) - BE * r
va = W - ph.sin() + BE * ph
xa = 1 - (va * ph + 1 - ph.cos() - BE * ph * ph / 2)
de = PI - ph
dist = W * de - 1 - ph.cos() + de * ph.sin() - BE * de * de / 2
xb, vb = dist - 1, W + ph.sin() - BE * de
print("A  = (%s, %s)\nA' = (%s, %s)" % (xa.str(18), va.str(18), xb.str(18), vb.str(18)))
Z0 = [xa, va, xb, vb]
EVENTS = [("b", "R"), None, ("a", "R"), None, ("a", "L"), None, ("b", "L"), None]  # None: a meeting


def guess(which, st, t0):
    """floating point value of the next event of the given kind"""
    import math

    X = [(float(p.c[0].real), float(q.c[0].real), s) for p, q, s in st]
    x = (
        lambda i, t: X[i][0]
        + (X[i][1] - math.sin(t0)) * (t - t0)
        + math.cos(t0)
        - math.cos(t)
        - X[i][2] * 0.2 * (t - t0) ** 2
    )
    f = (
        (lambda t: x(0, t) - x(1, t))
        if which is None
        else (lambda t: x("ab".index(which[0]), t) - (1 if which[1] == "R" else -1))
    )
    t = t0 + 1e-3
    h = 1e-3
    g = f(t)
    while f(t + h) * g > 0:
        t += h
    a, b = t, t + h
    for _ in range(60):
        m = (a + b) / 2
        a, b = (m, b) if f(m) * g > 0 else (a, m)
    return (a + b) / 2


def period(z, eps, check=False):
    """state after one period; z = (x_a, v_a, x_b, v_b), eps: numbers H"""
    st = [[z[0], z[1], 1], [z[2], z[3], 1]]
    t = H(0)
    times = []
    low = None
    for e in EVENTS + ["end"]:
        t0 = float(t.c[0].real)
        x0 = [tuple(q) for q in st]
        if e == "end":
            tn = H(2 * PI)
        else:
            if e is None:
                F = lambda T: flight(*x0[0][:2], t, T, x0[0][2])[0] - flight(*x0[1][:2], t, T, x0[1][2])[0]
                DF = lambda T: flight(*x0[0][:2], t, T, x0[0][2])[1] - flight(*x0[1][:2], t, T, x0[1][2])[1]
            else:
                i = "ab".index(e[0])
                wall = 1 if e[1] == "R" else -1
                F = lambda T: flight(*x0[i][:2], t, T, x0[i][2])[0] - wall
                DF = lambda T: flight(*x0[i][:2], t, T, x0[i][2])[1]
            ts = root(lambda q: F(H(q)).c[0].real, lambda q: DF(H(q)).c[0].real, guess(e, st, t0))
            d = H(0)
            for _ in range(3):
                T_ = H(ts) + d
                d = d - F(T_).nil() * DF(T_).inv()
            tn = H(ts) + d.nil()
        if check:  # smallest speed on the flights, and all events in the open gap in the given order
            n = 400
            A, B = t.c[0].real, tn.c[0].real
            for k in range(n):
                q = A + (B - A) * arb((2 * k + 1) / (2 * n), 0.5000001 / n)
                for i in (0, 1):
                    u = abs(flight(*x0[i][:2], t, H(q), x0[i][2])[1].c[0].real)
                    low = u.lower() if low is None else min(low, u.lower(), key=float)
        st = [[*flight(p, v, t, tn, s), s] for p, v, s in x0]
        t = tn
        times.append(tn.c[0].real)
        if e == "end":
            break
        if e is None:
            w = st[0][1] - st[1][1]
            w = w if w.c[0].real > 0 else -w
            assert w.c[0].real > 0
            for q in st:
                q[1] = q[1] + eps * w
        else:
            i = "ab".index(e[0])
            assert (st[i][1].c[0].real > 0) == (e[1] == "R")
            st[i][1] = -st[i][1]
            st[i][2] = -st[i][2]
        for q in st:
            assert q[1].c[0].real * q[2] > 0
    if check:
        print("times of the events:", ", ".join(q.str(10) for q in times[:-1]))
        print(
            "smallest distance between events: %s;  smallest speed at least %.5f"
            % (min((q - p for p, q in zip(times, times[1:])), key=float).str(6), float(low))
        )
    return [q for p in st for q in p[:2]]


Z = [H(q) for q in Z0]
out = period(Z, H(0), check=True)
for p, q in zip(out, Z0):
    assert abs(p.c[0].real - q) < 1e-40
print("the state returns after one period: True")
M = acb_mat(4, 4)
for j in range(4):
    o = period([H(q, 1 if i == j else 0) for i, q in enumerate(Z0)], H(0))
    for i in range(4):
        M[i, j] = o[i].c[1]
tr = [(M[2 * i, 2 * i] + M[2 * i + 1, 2 * i + 1]).real for i in (0, 1)]
print("traces of the two blocks:", tr[0].str(15), tr[1].str(15))
lam = [acb(q / 2, (1 - q * q / 4).sqrt()) for q in tr]
R, Lf = [], []
for i in (0, 1):
    m = [[M[2 * i + p, 2 * i + q] for q in (0, 1)] for p in (0, 1)]
    rv = [m[0][1], lam[i] - m[0][0]]
    lv = [m[1][0], lam[i] - m[0][0]]
    n = rv[0] * lv[0] + rv[1] * lv[1]
    R.append([0] * 2 * i + rv + [0] * 2 * (1 - i))
    Lf.append([0] * 2 * i + [q / n for q in lv] + [0] * 2 * (1 - i))
o = period(Z, H(0, 0, 1))
Psi = acb_mat([[q.c[2]] for q in o])
Id = acb_mat(4, 4)
for i in range(4):
    Id[i, i] = 1
Z1 = (Id - M).solve(Psi)
print("derivative of the fixed point:", ", ".join(Z1[i, 0].real.str(10) for i in range(4)))
N = [[None] * 2 for _ in range(2)]
for k in (0, 1):
    o = period([H(q, R[k][i], Z1[i, 0]) for i, q in enumerate(Z0)], H(0, 0, 1))
    for j in (0, 1):
        N[j][k] = sum(Lf[j][i] * o[i].c[3] for i in range(4))
t = N[0][0] + N[1][1]
det = N[0][0] * N[1][1] - N[0][1] * N[1][0]
nu2 = -det / (lam[0] * lam[0])
print("trace of the matrix (nu_jk), zero by the symmetry:", t.str(5))
nu = nu2.sqrt()
print("nu^2 =", nu2.str(18))
print("nu = +-(", nu.str(15), ")")
print("real part of nu different from zero:", not nu.real.contains(0))
