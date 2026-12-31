"""Validated evaluation of the stick map Gamma (Appendix N.3).

A release state is a particle at rest at the position x0 at the time -a, a = arccos(beta), where the force increases through the
friction threshold.  For all release positions x0 in a ball the function stick_map certifies the same sequence of events up to the next
rest in the gap: impacts with nonzero speed (R, L), reversals with |c| > f (V) and at the end a stick with |c| < f (S).  It returns
enclosures of Gamma and of its derivative, both at the center and on the ball, the time at which the stick begins and the events.

Quantities are triples in the single variable x0: value at the center, values on the ball, derivative on the ball."""

import math

from vmap import ONE, ZERO, Failure, arb, cut, improve, newton, positive

EPS1, EPS = arb("0.05"), arb("0.1")
WIDE = arb("0.001")


class Out:
    pass


def guess_event(S, s, t0, x0, v0, rest):
    """floating-point time and kind (0: wall, 1: velocity zero) of the next event"""
    f, xw = S.ff, s * S.fr
    X = (
        lambda t: x0
        + v0 * (t - t0)
        - (math.cos(t) - math.cos(t0))
        - math.sin(t0) * (t - t0)
        - 0.5 * s * f * (t - t0) ** 2
    )
    V = lambda t: v0 + math.sin(t) - math.sin(t0) - s * f * (t - t0)
    h = 0.01
    t = t0 + (0.05 if rest else 0.0)
    while t < t0 + 40:
        q = t + h
        wall, zero = s * (X(q) - xw) >= 0, s * V(q) <= 0
        if wall or zero:
            best = None
            for kind, bad in ((1, lambda m: s * V(m) <= 0), (0, lambda m: s * (X(m) - xw) >= 0)):
                if not bad(q):
                    continue
                a, b = t, q
                for _ in range(60):
                    m = 0.5 * (a + b)
                    if bad(m):
                        b = m
                    else:
                        a = m
                if best is None or a < best[0]:
                    best = (0.5 * (a + b), kind)
            return best
        t = q
    raise Failure("no event found")


def start_from_rest(S, s, t0, release):
    """Lemma N.6: the velocity has the sign s on (t0, t0 + eps]; returns eps"""
    al = lambda t: S.acc(s, t) * s
    if release:  # s alpha' = -s sin t > 0 first, then s alpha > 0
        positive(lambda q: -q.sin() * s, t0, t0 + EPS1, 4)
        positive(al, t0 + EPS1, t0 + EPS, 4)
        return EPS
    # a reversal: eps is at most half of the time that is left until the force falls below the friction threshold
    a, c = math.acos(S.ff), 0.0 if s > 0 else math.pi
    left = a - (float(t0.mid()) - c + math.pi) % (2 * math.pi) + math.pi
    if not left > 0:
        raise Failure("a reversal outside the windows")
    eps = arb(min(0.1, 0.5 * left))
    positive(al, t0, t0 + eps, 4)
    return eps


def stick_map(S, xc, rad, maxev=12):
    """Gamma on the ball |x - xc| <= rad (xc a point, rad a ball or a number)"""
    w = arb(0, rad) if not isinstance(rad, arb) else arb(0, rad.abs_upper())
    a = S.f.acos()
    t = [-a, -a, ZERO]
    x = [xc, xc + w, ONE]
    v = [ZERO, ZERO, ZERO]
    if not (x[1] >= S.l and x[1] < S.r):
        raise Failure("the release position lies outside the gap")
    s, rest, release, seq = 1, True, True, ""
    for _ in range(maxev):
        g, kind = guess_event(S, s, float(t[0].mid()), float(x[0].mid()), float(v[0].mid()), rest)
        xw = S.wall(s)
        if kind == 0:
            lc, dc = lambda q: S.x(s, t[0], x[0], v[0], q) - xw, lambda q: S.v(s, t[0], v[0], q)
            lb, db = lambda q: S.x(s, t[1], x[1], v[1], q) - xw, lambda q: S.v(s, t[1], v[1], q)
        else:
            lc, dc = lambda q: S.v(s, t[0], v[0], q), lambda q: S.acc(s, q)
            lb, db = lambda q: S.v(s, t[1], v[1], q), lambda q: S.acc(s, q)
        tc = newton(lc, dc, improve(lc, dc, arb(g)))
        tb = newton(lb, db, tc.mid())
        # the sign of the velocity from the start of the flight to the event
        begin = t[1]
        if rest:
            begin = t[1] + start_from_rest(S, s, t[1], release)
        if kind == 0:
            if not tb > begin:
                raise Failure("an impact too close to the start")
            positive(lambda q: S.v(s, t[1], v[1], q) * s, begin, tb)
        else:
            wide = tb + arb(0, WIDE)
            if not S.acc(s, wide) * s < 0:
                raise Failure("the velocity is not monotone near its zero")
            if not wide > begin:
                raise Failure("a velocity zero too close to the start")
            positive(lambda q: S.v(s, t[1], v[1], q) * s, begin, wide.lower())
        # time of the event as a triple, four rounds with the mean value form
        a0 = S.acc(s, t[1])
        for _ in range(4):
            tau = tb - t[1]
            if kind == 0:
                v1 = S.v(s, t[1], v[1], tb)
                dt = -(x[2] + tau * v[2] - (v[1] + a0 * tau) * t[2]) / v1
            else:
                dt = -(v[2] - a0 * t[2]) / S.acc(s, tb)
            tb = cut(tb, tc + dt * w)
        if kind == 0:
            v1c, v1b = S.v(s, t[0], v[0], tc), S.v(s, t[1], v[1], tb)
            g1 = v[2] - a0 * t[2] + S.acc(s, tb) * dt
            v1b = cut(v1b, v1c + g1 * w)
            if not v1b * s > 0:
                raise Failure("an impact with speed zero")
            seq += "R" if s > 0 else "L"
            t, x, v = [tc, tb, dt], [xw, xw, ZERO], [-v1c, -v1b, -g1]
            s, rest, release = -s, False, False
            continue
        # a velocity zero in the gap
        tau = tb - t[1]
        xc1, xb1 = S.x(s, t[0], x[0], v[0], tc), S.x(s, t[1], x[1], v[1], tb)
        gx = x[2] + tau * v[2] - (v[1] + a0 * tau) * t[2]  # the term with the velocity at the zero vanishes
        xb1 = cut(xb1, xc1 + gx * w)
        if not (xw - xb1) * s > 0:
            raise Failure("the wall is reached before the velocity zero")
        c = tb.cos()
        if c.abs_lower() > S.f:
            if not (c > 0 or c < 0):
                raise Failure("sign of the force")
            n = 1 if c > 0 else -1
            if n == s:
                raise Failure("a reversal in the wrong direction")
            seq += "V"
            t, x, v = [tc, tb, dt], [xc1, xb1, gx], [ZERO, ZERO, ZERO]
            s, rest, release = n, True, False
            continue
        if not c.abs_upper() < S.f:
            raise Failure("the force passes the threshold at the velocity zero")
        si = tb.sin()
        o = Out()
        o.seq, o.time = seq + "S", tb
        if si > 0:  # the next release is to the left: normalization by the symmetry
            o.left = True
            o.c, o.b, o.d = S.l + S.r - xc1, S.l + S.r - xb1, -gx
        elif si < 0:
            o.left = False
            o.c, o.b, o.d = xc1, xb1, gx
        else:
            raise Failure("the side of the release is not decided")
        return o
    raise Failure("too many events")


def iterate(S, xc, rad, n, seqs=None):
    """enclosures of Gamma^n on a ball: value at the center, derivative on the ball, mean value form"""
    pc, pb, d = xc, (xc, rad), ONE
    w = arb(0, rad) if not isinstance(rad, arb) else arb(0, rad.abs_upper())
    for _ in range(n):
        q = stick_map(S, pb[0], pb[1])
        # image of the center: a ball of radius zero, or the small ball of the previous step
        r = stick_map(S, pc.mid(), pc.rad())
        pc = r.b
        d = d * q.d
        if seqs is not None:
            seqs.add((q.seq, q.left))
        pb = (q.b.mid(), q.b.rad())
    return pc, d, pc + d * w
