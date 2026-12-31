#!/usr/bin/env python3
"""Topological entropy of the stick map Gamma on its invariant interval, from the kneading sequence.

Gamma(s): the particle is released from rest at s at the time -a, a = arccos(beta), and moves to the right; it hits the
right, the left and the right wall, reverses, and sticks at a position p in the gap; Gamma(s) = -p (F = omega = 1,
walls at -kappa/2 and kappa/2).  Steps of the proof, all in ball arithmetic:
 1. an interval I with Gamma(I) in I, the event sequence on I, Gamma' < 0 to the left and Gamma' > 0 to the right of a
    small interval J around the critical point, and Gamma'' > 0 on J: Gamma is unimodal on I with a minimum at c in J;
 2. an enclosure of c of radius 10^-60 and of the orbit c_n = Gamma^n(c), n <= N, with c_n != c;
 3. the kneading determinant D(t) = 1 + sum_{n>=1} e_1 ... e_n t^n, e_n = sign of Gamma' at c_n; its smallest zero t* in
    (0, 1) gives the entropy, h = -log t* (Milnor and Thurston 1988).  D > 0 on [0, t1] and D(t2) < 0 are proved with the
    bound t^(N+1)/(1 - t) of the tail.
usage: python3 cap_entropy.py beta kappa left right [N]"""

import sys, time
from flint import arb, arb_series, ctx

ctx.prec = 500


def lo(x):
    return arb(x.lower())


def hi(x):
    return arb(x.upper())


class Stick:
    def __init__(self, beta, kappa):
        self.b = arb(beta)
        self.k = arb(kappa)
        self.r = self.k / 2
        self.a = self.b.acos()
        self.pi = arb.pi()
        self.guess = None
        self.log = None

    @staticmethod
    def const(s):
        return s[0] if isinstance(s, arb_series) else s

    # velocity and position on a flight with direction e = +1 or -1 that starts at (t0, x0, v0): x'' = cos t - e beta
    def v(self, t, t0, v0, e):
        return v0 + t.sin() - t0.sin() - (t - t0) * self.b * e

    def x(self, t, t0, x0, v0, e):
        d = t - t0
        return x0 + d * v0 - t.cos() + t0.cos() - d * t0.sin() - d * d * self.b * e / 2

    def root(self, f, df, guess, rad):
        """t with f(t) = 0; f is a function of a series or a ball; df its derivative; returns a series of the same order"""
        m = arb(guess.mid())
        for _ in range(12):
            m = arb((m - self.const(f(m, True)) / self.const(df(m, True))).mid())
        R = rad
        for _ in range(60):
            T = m + arb(0, 1) * R
            d = self.const(df(T, False))
            if d.contains(0):
                raise ValueError("derivative vanishes")
            Y = m - self.const(f(m, False)) / d
            if T.contains_interior(Y):
                break
            R = R * 2
        else:
            raise ValueError("interval Newton")
        # series t = t_0 + t_1 e + t_2 e^2: f(t) = 0 is solved coefficient by coefficient
        n = ctx.cap
        c = [Y]
        d0 = self.const(df(Y, False))
        for i in range(1, n):
            t = arb_series(c + [arb(0)], n)
            c.append(-f(t, False)[i] / d0)
        return arb_series(c, n)

    def gamma(self, s, rad=None, guesses=None):
        """series of Gamma at the series s (order ctx.cap); certifies the event sequence"""
        n = ctx.cap
        b, r, a, pi = self.b, self.r, self.a, self.pi
        # on an interval the values and first derivatives are intersected with their mean value forms around the center
        wide = isinstance(s, arb_series) and rad is not None and n >= 3
        if wide:
            c0 = arb(s[0].mid())
            self.log = []
            self.gamma(arb_series([c0, 1], n))
            ref = self.log
            self.log = None
            h = s[0] - c0
        else:
            ref = None
        cnt = [0]

        def keep(q):
            if self.log is not None and not wide:
                self.log.append(q)
            if ref is None:
                return q
            m = ref[cnt[0]]
            cnt[0] += 1
            new = [q[i] for i in range(n)]
            for i in range(n - 2, -1, -1):  # the i-th coefficient has derivative (i + 1) q_{i+1}
                w = m[i] + (i + 1) * new[i + 1] * h
                new[i] = w.intersection(new[i]) if w.overlaps(new[i]) else w
            return arb_series(new, n)

        S = s if isinstance(s, arb_series) else arb_series([s, 1], n)
        mids = arb_series([arb(S[0].mid())], n)
        rad = arb(2) ** (-(7 * ctx.prec) // 10) if rad is None else rad
        g = guesses if guesses is not None else self.floats(float(S[0].mid()))
        t0 = arb_series([-a], n)
        x0 = S
        v0 = arb_series([arb(0)], n)
        tm, xm, vm = -arb(a.mid()), arb(S[0].mid()), arb(0)
        ev = []
        for i, e in enumerate((1, -1, 1)):
            wall = r * e
            f = lambda t, fl: (self.x(t, tm, xm, vm, e) if fl else self.x(self.ser(t), t0, x0, v0, e)) - wall
            df = lambda t, fl: self.v(t, tm, vm, e) if fl else self.v(self.ser(t), t0, v0, e)
            t1 = keep(self.root(f, df, arb(g[i]), rad))
            v1 = keep(self.v(t1, t0, v0, e))
            if not (v1[0] * e > 0):
                raise ValueError("impact speed")
            self.positive(t0[0], v0[0], t1[0], e, i == 0)
            t0, x0, v0 = t1, arb_series([wall], n), -v1
            tm, xm, vm = arb(t1[0].mid()), arb(wall.mid()), arb((-v1[0]).mid())
            ev.append(t1[0])
        # now moving to the left, e = -1: reversal, where cos t > beta
        f = lambda t, fl: self.v(t, tm, vm, -1) if fl else self.v(self.ser(t), t0, v0, -1)
        df = lambda t, fl: t.cos() + b if fl else self.ser(t).cos() + b
        t1 = keep(self.root(f, df, arb(g[3]), rad))
        ev.append(t1[0])
        if not (t1[0].cos() > b):
            raise ValueError("reversal")
        self.positive(t0[0], v0[0], t1[0], -1, False, True)
        x1 = keep(self.x(t1, t0, x0, v0, -1))
        if not (abs(x1[0]) < r):
            raise ValueError("position of the reversal")
        t0, x0, v0 = t1, x1, arb_series([arb(0)], n)
        tm, xm, vm = arb(t1[0].mid()), arb(x1[0].mid()), arb(0)
        # moving to the right; stick where |cos t| < beta; the root t0 of the velocity is divided out
        f = lambda t, fl: self.v(t, tm, vm, 1) if fl else self.v(self.ser(t), t0, v0, 1)
        df = lambda t, fl: t.cos() - b if fl else self.ser(t).cos() - b
        t1 = keep(self.root(f, df, arb(g[4]), rad))
        ev.append(t1[0])
        if not (abs(t1[0].cos()) < b and t1[0].sin() > 0):
            raise ValueError("stick")
        self.positive(t0[0], v0[0], t1[0], 1, True, True)
        p = keep(self.x(t1, t0, x0, v0, 1))
        if not (abs(p[0]) < r):
            raise ValueError("position of the stick")
        if not (ev[-1] > 2 * pi + a and ev[-1] < 3 * pi - a):
            raise ValueError("time of the stick")
        return -p, ev

    @staticmethod
    def ser(t):
        return t if isinstance(t, arb_series) else arb_series([t], ctx.cap)

    def positive(self, t0, v0, t1, e, zero_start, zero_end=False):
        """speed e v > 0 between the events: e v has its minima at the ends or at the interior critical points with
        e cos t = beta, sin(e t) > 0 excluded (maximum): at a minimum e v' = 0 and -e sin t > 0"""
        b = self.b
        cc = b.acos()
        # critical points of e v: e cos t = beta; minimum if -e sin t >= 0
        for m in range(-2, 5):
            for t in ((-cc if e > 0 else self.pi - cc) + 2 * m * self.pi,):
                if t < t0 or t > t1:
                    continue
                if zero_start and abs(t - t0).contains(0):
                    continue
                w = (v0 + t.sin() - t0.sin() - (t - t0) * b * e) * e
                if not w > 0:
                    raise ValueError("speed not positive")
        if not zero_start and not v0 * e > 0:
            raise ValueError("speed at the start")

    def floats(self, s):
        import math

        b = float(self.b)
        r = float(self.r)
        a = math.acos(b)
        t0, x0, v0 = -a, s, 0.0
        out = []
        V = lambda t, e: v0 + math.sin(t) - math.sin(t0) - (t - t0) * b * e
        X = (
            lambda t, e: x0
            + (t - t0) * v0
            - math.cos(t)
            + math.cos(t0)
            - (t - t0) * math.sin(t0)
            - (t - t0) ** 2 * b * e / 2
        )

        def first(f, start, h=1e-3):
            u = start + h
            fu = f(u)
            while True:
                w = u + h
                fw = f(w)
                if fu * fw <= 0:
                    lo_, hi_ = u, w
                    for _ in range(60):
                        m = (lo_ + hi_) / 2
                        if (f(m) > 0) == (fu > 0):
                            lo_ = m
                        else:
                            hi_ = m
                    return (lo_ + hi_) / 2
                u, fu = w, fw

        for e in (1, -1, 1):
            t = first(lambda q: X(q, e) - r * e, t0)
            v = V(t, e)
            out.append(t)
            t0, x0, v0 = t, r * e, -v
        t = first(lambda q: V(q, -1), t0)
        out.append(t)
        x0 = X(t, -1)
        t0 = t
        v0 = 0.0
        t = first(lambda q: V(q, 1), t0)
        out.append(t)
        return out


def main():
    beta, kappa, left, right = sys.argv[1:5]
    N = int(sys.argv[5]) if len(sys.argv) > 5 else 80
    t00 = time.time()
    G = Stick(beta, kappa)
    L, R = arb(left), arb(right)
    # ---- critical point: Newton's method on Gamma' from a scan
    ctx.cap = 3
    best = None
    for i in range(41):
        s = L + (R - L) * i / 40
        try:
            v = float(G.gamma(arb_series([s, 1], 3))[0][0])
        except ValueError:
            continue
        if best is None or v < best[0]:
            best = (v, s)
    c = arb(best[1].mid())
    for _ in range(60):
        g, _ = G.gamma(arb_series([c, 1], 3))
        d = g[1] / (2 * g[2])
        c = arb((c - d).mid())
        if abs(d) < arb(10) ** (-100):
            break
    print("beta = %s, kappa = %s, I = [%s, %s]" % (beta, kappa, left, right))
    # ---- step 1: cover of I
    ctx.prec = 200
    todo = [(L, R)]
    cnt = 0
    gmin = None
    gmax = None
    J = [None, None]
    while todo:
        A, B = todo.pop()
        s = A.union(B)
        ok = False
        try:
            m = arb(s.mid())
            ctx.cap = 3
            g, _ = G.gamma(arb_series([s, 1], 3), rad=arb(2) ** (-20))
            gm, _ = G.gamma(arb_series([m, 1], 3))
            d1 = gm[1] + 2 * g[2] * (s - m)
            d1 = d1.intersection(g[1]) if d1.overlaps(g[1]) else d1
            val = gm[0] + d1 * (s - m)
            side = B < c or A > c
            if B < c:
                ok = d1 < 0
            elif A > c:
                ok = d1 > 0
            if not ok and (g[2] > 0):
                ok = True
                if ok:
                    J[0] = A if J[0] is None else min(J[0], A, key=float)
                    J[1] = B if J[1] is None else max(J[1], B, key=float)
            ok = ok and float((B - A).mid()) < 0.02 and val > L and val < R
        except ValueError:
            ok = False
        if ok:
            cnt += 1
            gmin = lo(val) if gmin is None else gmin.min(lo(val))
            gmax = hi(val) if gmax is None else gmax.max(hi(val))
        else:
            if float((B - A).mid()) < 1e-7:
                print("  FAILED near", s)
                return
            m = arb(((A + B) / 2).mid())
            todo += [(A, m), (m, B)]
    print(
        "  %d intervals: Gamma(I) in [%s, %s], inside I: %s"
        % (cnt, gmin.str(9), gmax.str(9), bool(gmin > L and gmax < R))
    )
    print("  Gamma' has the sign of s - c outside [%s, %s], and Gamma'' > 0 there" % (J[0].str(8), J[1].str(8)))
    good = bool(gmin > L and gmax < R)
    # ---- step 2: the critical point and its orbit
    ctx.prec = 500
    del_ = arb(10) ** (-100)
    gl, _ = G.gamma(arb_series([c - del_, 1], 3))
    gr, _ = G.gamma(arb_series([c + del_, 1], 3))
    good = good and bool(gl[1] < 0) and bool(gr[1] > 0)
    C = c + arb(0, 1) * del_
    print("  critical point c = %s" % c.str(20, radius=False))
    global G_CRIT
    G_CRIT = c
    ev = lambda y: G.gamma(arb_series([y, 1], 3), rad=arb(y.rad()) * 4 + arb(2) ** (-340))[0][0]
    x = ev(C)
    signs = []
    orbit = []
    dmin = None
    for n in range(1, N + 1):
        orbit.append(x)
        if x < C:
            signs.append(-1)
        elif x > C:
            signs.append(1)
        else:
            print("  orbit meets the critical point at step", n, x)
            break
        q = lo(abs(x - C))
        dmin = q if dmin is None else dmin.min(q)
        x = ev(x)
    N = len(signs)
    print("  Gamma(c) = %s, Gamma^2(c) = %s" % (orbit[0].str(15), orbit[1].str(15)))
    print("  kneading sequence (L: left of c, R: right of c): %s" % "".join("L" if e < 0 else "R" for e in signs))
    print(
        "  %d symbols; smallest distance of the orbit from c: %s; radius of the last point %s"
        % (N, dmin.str(4), orbit[-1].rad().str(2))
    )
    # ---- step 3: smallest zero of the kneading determinant
    th = []
    p = 1
    for e in signs:
        p *= e
        th.append(p)

    def D(t):
        s_ = arb(0)
        q = arb(1)
        for v in reversed(th):
            s_ = (s_ + v) * t
        tail = t ** (N + 1) / (1 - t)
        return 1 + s_ + arb(0, 1) * hi(tail)

    # float search of the first sign change
    def Df(t):
        s_ = 0.0
        for v in reversed(th):
            s_ = (s_ + v) * t
        return 1 + s_

    t = 0.5
    while Df(t) > 0:
        t += 1e-4
    a_, b_ = t - 1e-4, t
    for _ in range(60):
        m = (a_ + b_) / 2
        if Df(m) > 0:
            a_ = m
        else:
            b_ = m
    w = 1e-13
    while True:
        t1, t2 = arb(a_) - w, arb(b_) + w
        if D(t1) > 0 and D(t2) < 0:
            break
        w *= 2
        if w > 1e-3:
            print("  FAILED: zero of the determinant")
            return
    # D > 0 on [0, t1]: subdivision with the mean value form
    todo = [(arb(0), t1)]
    m_ = 0
    pos = True

    def Dp(t):
        s_ = arb(0)
        for k in range(N, 0, -1):
            s_ = s_ * t + k * th[k - 1]
        tail = (N + 1) * t**N / (1 - t) + t ** (N + 1) / (1 - t) ** 2
        return s_ + arb(0, 1) * hi(tail)

    while todo:
        A, B = todo.pop()
        s = A.union(B)
        mm = arb(s.mid())
        v = D(mm) + Dp(s) * (s - mm)
        if v > 0:
            m_ += 1
            continue
        if float((B - A).mid()) < 1e-16:
            pos = False
            break
        # near t1 the derivative is negative: then D > 0 on [A, B] follows from D(B) > 0
        if Dp(s) < 0 and D(arb(B)) > 0:
            m_ += 1
            continue
        mid_ = arb(((A + B) / 2).mid())
        todo += [(A, mid_), (mid_, B)]
    h1, h2 = -(t2.log()), -(t1.log())
    print(
        "  D > 0 on [0, t1] (%d intervals): %s; D(t2) < 0; t* in [%s, %s]" % (m_, pos, lo(t1).str(15), hi(t2).str(15))
    )
    print(
        "  topological entropy in [%s, %s]; growth number in [%s, %s]"
        % (lo(h1).str(14), hi(h2).str(14), lo(1 / t2).str(14), hi(1 / t1).str(14))
    )
    # ---- if the critical orbit approaches a periodic orbit: an attracting cycle and an exact kneading determinant
    for p in range(1, 13):
        if N > 80 and signs[40:] == (signs[40 : 40 + p] * N)[: N - 40]:
            y = arb(orbit[-1].mid())
            w = arb(10) ** (-5)
            K = y + arb(0, 1) * w
            z = arb_series([K, 1], 3)
            d = arb(1)
            x_ = K
            far = True
            for _ in range(p):
                g, _ = G.gamma(arb_series([x_, 1], 3), rad=arb(x_.rad()) * 4 + arb(2) ** (-340))
                d = d * g[1]
                x_ = g[0]
                far = far and not x_.overlaps(C)
            my = y
            for _ in range(p):
                my = ev(my)
            im = my + d * (K - y)
            j0 = next(j for j in range(N) if K.contains(orbit[j]))
            att = K.contains_interior(im) and abs(d) < 1 and far
            print(
                "  attracting cycle of period %d through %s: multiplier %s, Gamma^%d(K) in K for K of radius 1e-5: %s"
                % (p, y.str(12, radius=False), d.str(6), p, bool(att))
            )
            print(
                "  the critical orbit enters K at step %d, so the kneading sequence is periodic from there on: %s, %s"
                % (
                    j0 + 1,
                    "".join("L" if e < 0 else "R" for e in signs[:j0]),
                    "".join("L" if e < 0 else "R" for e in signs[j0 : j0 + p]),
                )
            )
            break
    print("  proved: %s  (%.0f s)" % (good and pos, time.time() - t00))


def schwarzian(beta, kappa, left, right):
    """2 G' G3 - 3 (G2)^2 < 0 on I, where G2 and G3 are the second and third derivatives of Gamma: the Schwarzian
    derivative of Gamma is negative away from the critical point"""
    t0 = time.time()
    ctx.cap = 4
    ctx.prec = 200
    G = Stick(beta, kappa)
    todo = [(arb(left), arb(right))]
    n = 0
    mx = None
    while todo:
        A, B = todo.pop()
        s = A.union(B)
        ok = False
        try:
            g = G.gamma(arb_series([s, 1], 4), rad=arb(2) ** (-20))[0]
            q = 12 * g[1] * g[3] - 12 * g[2] * g[2]
            ok = bool(q < 0)
        except ValueError:
            pass
        if ok:
            n += 1
            mx = hi(q) if mx is None else mx.max(hi(q))
        else:
            if float((B - A).mid()) < 1e-9:
                print("  Schwarzian derivative: FAILED near", s)
                return
            m = arb(((A + B) / 2).mid())
            todo += [(A, m), (m, B)]
    print(
        "  negative Schwarzian derivative on I: 2 G' G3 - 3 (G2)^2 <= %s on %d intervals  (%.0f s)"
        % (mx.str(5), n, time.time() - t0)
    )
    # no fixed point to the right of the critical point: Gamma(s) < s there
    ctx.cap = 3
    c = arb(G_CRIT)
    todo = [(c - arb(10) ** (-12), arb(right))]
    n = 0
    while todo:
        A, B = todo.pop()
        s = A.union(B)
        m = arb(s.mid())
        try:
            g = G.gamma(arb_series([s, 1], 3), rad=arb(2) ** (-20))[0]
            ok = bool(G.gamma(arb_series([m, 1], 3))[0][0] + g[1] * (s - m) < s)
        except ValueError:
            ok = False
        if ok:
            n += 1
        else:
            r = arb(((A + B) / 2).mid())
            todo += [(A, r), (r, B)]
    print("  Gamma(s) < s for all s in I to the right of the critical point: True (%d intervals)" % n)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 6:
        schwarzian(*sys.argv[1:5])
