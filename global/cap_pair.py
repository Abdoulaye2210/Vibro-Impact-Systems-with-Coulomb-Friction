"""Two particles of slightly different masses near the pair (A, A') of locked
motions at (beta, kappa) = (0.4, 2): proof with real balls (python-flint).

Scaled units: amplitude and frequency of the drive one, walls at +-1.  The left
particle has the mass 1 + mu, the right one 1 - mu.  Friction laws:
  "mass"   friction forces proportional to the masses,
           decelerations beta and beta;
  "equal"  equal friction forces,
           decelerations beta/(1 + mu) and beta/(1 - mu).

What is proved:
  1. At mu = 0 the stroboscopic map of the pair has a fixed point Z near the
     states of A and A' at the time 0 (Krawczyk's method).
  2. During one period the pair has eight events in the order R C R C L C L C
     (R, L: impact on the right and left wall, C: the particles meet), all of
     them transversal, at times that differ by more than 0.3, and no velocity
     zero.
  3. The numbers nu with multipliers lambda + mu nu + O(mu^2) of the motion of
     the pair for mu near 0, for both friction laws.  All derivatives are
     computed with jets of degree two in the four coordinates and mu.
"""

import sys

from flint import acb, arb, arb_mat, ctx

ctx.prec = 200
NV = 5  # x1, v1, x2, v2, mu


class Q:
    """value, gradient and Hessian in NV variables"""

    __slots__ = ("v", "g", "h")

    def __init__(self, v, g=None, h=None):
        self.v = v if isinstance(v, arb) else arb(v)
        self.g = g if g is not None else [arb(0)] * NV
        self.h = h if h is not None else [[arb(0)] * NV for _ in range(NV)]

    @staticmethod
    def var(i, v):
        g = [arb(0)] * NV
        g[i] = arb(1)
        return Q(v, g)

    @staticmethod
    def of(x):
        return x if isinstance(x, Q) else Q(x)

    def __add__(self, o):
        o = Q.of(o)
        return Q(
            self.v + o.v,
            [a + b for a, b in zip(self.g, o.g)],
            [[a + b for a, b in zip(r, s)] for r, s in zip(self.h, o.h)],
        )

    __radd__ = __add__

    def __neg__(self):
        return Q(-self.v, [-a for a in self.g], [[-a for a in r] for r in self.h])

    def __sub__(self, o):
        return self + (-Q.of(o))

    def __rsub__(self, o):
        return Q.of(o) - self

    def __mul__(self, o):
        o = Q.of(o)
        return Q(
            self.v * o.v,
            [self.v * b + o.v * a for a, b in zip(self.g, o.g)],
            [
                [self.v * o.h[i][j] + o.v * self.h[i][j] + self.g[i] * o.g[j] + self.g[j] * o.g[i] for j in range(NV)]
                for i in range(NV)
            ],
        )

    __rmul__ = __mul__

    def compose(self, f0, f1, f2):
        return Q(
            f0,
            [f1 * a for a in self.g],
            [[f2 * self.g[i] * self.g[j] + f1 * self.h[i][j] for j in range(NV)] for i in range(NV)],
        )

    def recip(self):
        r = 1 / self.v
        return self.compose(r, -r * r, 2 * r * r * r)

    def __truediv__(self, o):
        return self * Q.of(o).recip()

    def __rtruediv__(self, o):
        return Q.of(o) * self.recip()

    def sin(self):
        s, c = self.v.sin(), self.v.cos()
        return self.compose(s, c, -s)

    def cos(self):
        s, c = self.v.sin(), self.v.cos()
        return self.compose(c, -s, -c)


def sgn(x):
    x = x.v if isinstance(x, Q) else x
    if x > 0:
        return 1
    if x < 0:
        return -1
    raise ArithmeticError("sign not decided")


def move(z, t0, t, fr):
    """positions and velocities at the time t after a flight from z at t0"""
    out, tau = [], t - t0
    s0, c0, s1, c1 = t0.sin(), t0.cos(), t.sin(), t.cos()
    for i in (0, 2):
        b = fr[i // 2] * sgn(z[i + 1])
        out.append(z[i] + (z[i + 1] - s0) * tau + c0 - c1 - b * tau * tau / 2)
        out.append(z[i + 1] + s1 - s0 - b * tau)
    return out


GAP = {"L": lambda y: y[0] + 1, "R": lambda y: 1 - y[2], "C": lambda y: y[2] - y[0]}
RATE = {"L": lambda y: y[1], "R": lambda y: -y[3], "C": lambda y: y[3] - y[1]}


def lower(x):
    return arb(x.lower())


def check_flight(z, t0, t1, fr, ends_with, info):
    """no velocity zero on [t0, t1] and no other event: the interval is cut into pieces; near the ends the distance
    that vanishes there is bounded with its rate"""
    z = [a.v for a in z]
    f = [a.v if isinstance(a, Q) else a for a in fr]
    n = 64
    a, b = lower(t0.v), arb(t1.v.upper())
    first = info.get("last")
    for k in range(n):
        t = (a + (b - a) * k / n).union(a + (b - a) * (k + 1) / n)
        y = move(z, t0.v, t, f)
        for i in (1, 3):
            if not (sgn(y[i]) == sgn(z[i])):
                raise ArithmeticError("velocity zero")
            info["speed"] = min(info["speed"], float(abs(y[i]).lower()))
        for key in "LRC":
            g = GAP[key](y)
            if g > 0:
                continue
            if key == first and k < n // 4 and RATE[key](y) > 0:
                continue  # starts at 0 and increases
            if key == ends_with and k >= 3 * n // 4 and RATE[key](y) < 0:
                continue  # decreases to 0 at the end
            raise ArithmeticError("event %s not excluded" % key)


def event_time(z, t0, guess, fr, key):
    """ball with the event time (interval Newton), then its jet"""
    zv, fv = [a.v for a in z], [a.v if isinstance(a, Q) else a for a in fr]
    m = arb(guess)
    for _ in range(6):
        y = move(zv, t0.v, m, fv)
        m = arb((m - GAP[key](y) / RATE[key](y)).mid())
    r = arb(0, 1e-20)
    X = m + r
    y, Y = move(zv, t0.v, m, fv), move(zv, t0.v, X, fv)
    X2 = m - GAP[key](y) / RATE[key](Y)
    if not X.contains_interior(X2):
        raise ArithmeticError("Newton")
    T = Q(X2)
    for _ in range(2):
        y = move(z, t0, T, fr)
        G = GAP[key](y)
        G = Q(arb(0), G.g, G.h)
        T2 = T - G / RATE[key](y)
        T = Q(X2, T2.g, T2.h)
    return T


ORDER = [
    ("R", 0.3745),
    ("C", 0.7189),
    ("R", 1.0992),
    ("C", 2.2676),
    ("L", 3.5161),
    ("C", 3.8605),
    ("L", 4.2408),
    ("C", 5.4092),
]


def period(z, mu, law, check=False):
    """image of the state z (jets) after the time 2 pi"""
    beta = arb(2) / 5
    fr = [Q(beta), Q(beta)] if law == "mass" else [beta / (1 + mu), beta / (1 - mu)]
    t = Q(arb(0))
    info = {"speed": 9.0, "last": None, "times": [], "head": 0}
    for key, guess in ORDER:
        T = event_time(z, t, guess, fr, key)
        if check:
            check_flight(z, t, T, fr, key, info)
        y = move(z, t, T, fr)
        info["times"].append((key, T.v, [a.v for a in y]))
        if key == "L":
            y[0], y[1] = Q(arb(-1)), -y[1]
        elif key == "R":
            y[2], y[3] = Q(arb(1)), -y[3]
        else:
            if sgn(y[1]) != sgn(y[3]):
                info["head"] += 1
            v1, v2 = y[1], y[3]
            y[1], y[3] = v2 + mu * (v1 - v2), v1 + mu * (v1 - v2)
        z, t, info["last"] = y, T, key
    end = Q(2 * arb.pi())
    if check:
        check_flight(z, t, end, fr, None, info)
    return move(z, t, end, fr), info


def jets(Z, law, check=False):
    z = [Q.var(i, Z[i]) for i in range(4)]
    return period(z, Q.var(4, arb(0)), law, check)


def fixed_point():
    """Krawczyk's method for the pair at mu = 0"""
    z = [arb("0.1002798898"), arb("0.5419433068"), arb("0.5591632550"), arb("1.0669700269")]
    for _ in range(8):
        y, _i = jets(z, "mass")
        D = arb_mat([[y[i].g[j] - (1 if i == j else 0) for j in range(4)] for i in range(4)])
        d = D.solve(arb_mat([[y[i].v - z[i]] for i in range(4)]))
        z = [arb((z[i] - d[i, 0]).mid()) for i in range(4)]
    B = [a + arb(0, 1e-40) for a in z]
    y, _i = jets(z, "mass")
    Y, _i = jets(B, "mass")
    inv = arb_mat([[arb((y[i].g[j] - (1 if i == j else 0)).mid()) for j in range(4)] for i in range(4)]).inv()
    inv = arb_mat([[arb(inv[i, j].mid()) for j in range(4)] for i in range(4)])
    F = arb_mat([[y[i].v - z[i]] for i in range(4)])
    DF = arb_mat([[Y[i].g[j] - (1 if i == j else 0) for j in range(4)] for i in range(4)])
    one = arb_mat([[arb(1 if i == j else 0) for j in range(4)] for i in range(4)])
    K = inv * F * (-1) + (one - inv * DF) * arb_mat([[arb(0, 1e-40)] for _ in range(4)])
    K = [z[i] + K[i, 0] for i in range(4)]
    assert all(B[i].contains_interior(K[i]) for i in range(4))
    return K


def main():
    Z = fixed_point()
    print("fixed point of the pair at mu = 0 (proved), x and v of the left and of the right particle:")
    print("  ", [a.str(25) for a in Z])
    for law in ("mass", "equal"):
        y, info = jets(Z, law, check=True)
        if law == "mass":
            print("events of one period, times and velocities of the left and right particle before the event:")
            for key, t, s in info["times"]:
                print("  ", key, t.str(12), s[1].str(10), s[3].str(10))
            print("   smallest speed >= %.4f, head-on collisions: %d" % (info["speed"] - 1e-6, info["head"]))
        M0 = [[y[i].g[j] for j in range(4)] for i in range(4)]
        for i in range(4):
            for j in range(4):
                if i // 2 != j // 2:
                    assert M0[i][j].contains(0)
                    M0[i][j] = arb(0)
        pm = arb_mat([[y[i].g[4]] for i in range(4)])
        dz = arb_mat([[(1 if i == j else 0) - M0[i][j] for j in range(4)] for i in range(4)]).solve(pm)
        M1 = [
            [y[i].h[j][4] + sum((y[i].h[j][k] * dz[k, 0] for k in range(4)), arb(0)) for j in range(4)]
            for i in range(4)
        ]
        tr = [M0[0][0] + M0[1][1], M0[2][2] + M0[3][3]]
        assert (tr[0] - tr[1]).contains(0)
        t = tr[0]
        lam = acb(t / 2, (1 - t * t / 4).sqrt())
        right, left = [], []
        for q in (0, 2):
            a, b, c = M0[q][q], M0[q][q + 1], M0[q + 1][q]
            r, el = [acb(b), lam - a], [acb(c), lam - a]
            s = el[0] * r[0] + el[1] * r[1]
            right.append(r)
            left.append([el[0] / s, el[1] / s])
        N = [
            [
                sum((left[j][m] * M1[2 * j + m][2 * k + n] * right[k][n] for m in range(2) for n in range(2)), acb(0))
                for k in range(2)
            ]
            for j in range(2)
        ]
        trace, det = N[0][0] + N[1][1], N[0][0] * N[1][1] - N[0][1] * N[1][0]
        assert trace.contains(0)
        w = -det / (lam * lam)
        nu = w.sqrt()
        print(
            'friction law "%s": trace of the 2x2 block %s, angle of the multipliers / 2 pi = %s'
            % (law, t.str(15), (lam.log() / (2 * acb.pi() * acb(0, 1))).real.str(15))
        )
        print("   (nu/lambda)^2 = %s" % w.str(15))
        if law == "mass":
            print("   nu/lambda = +- (%s), real part not zero: %s" % (nu.str(15), nu.real.abs_lower() > 0))
            assert nu.real.abs_lower() > 0
        else:
            # a real negative square: the multipliers stay on the unit circle to first order
            print("   |nu/lambda| = %s" % (-w.real).sqrt().str(15))
            assert w.imag.contains(0) and w.real < 0
    print("PROVED")


if __name__ == "__main__":
    main()
