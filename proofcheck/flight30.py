"""Second implementation of the motion between the walls, in 30-digit arithmetic (mpmath).

The flights of Lemma 3.2 are coded here a second time, without any code of the integrator vio.py or of the interval programs.
follow(...) returns the events of a motion.  Each event time is found by stepping along the flight with short steps, which end at the
minima of the speed, and by bisection and Newton's method on the bracket.  Units F = omega = 1, friction b, walls at -R/2 and R/2.
"""

import mpmath as mp

mp.mp.dps = 30
STEP = mp.mpf(1) / 64
EPS = mp.mpf(10) ** -27


def speed(b, s, t0, v0, t):
    return v0 + mp.sin(t) - mp.sin(t0) - s * b * (t - t0)


def place(b, s, t0, x0, v0, t):
    d = t - t0
    return x0 + v0 * d - mp.cos(t) + mp.cos(t0) - d * mp.sin(t0) - s * b * d * d / 2


def zero(f, df, lo, hi):
    """zero of f in [lo, hi], where f changes its sign"""
    flo = f(lo)
    for _ in range(12):
        m = (lo + hi) / 2
        fm = f(m)
        if (fm > 0) == (flo > 0):
            lo, flo = m, fm
        else:
            hi = m
    t = (lo + hi) / 2
    for _ in range(12):
        d = f(t) / df(t)
        t -= d
        if abs(d) < EPS:
            break
    return t


def next_window(b, t):
    """start of the next interval of time on which |cos t| > b, or t itself inside such an interval"""
    a = mp.acos(b)
    if abs(mp.cos(t)) > b:
        return t
    n = mp.ceil((t + a) / mp.pi)
    return n * mp.pi - a


def next_minimum(b, s, t):
    """first time after t at which the speed of a flight with the sign s has a local minimum: cos t = s b, the force increasing"""
    c = (0 if s > 0 else mp.pi) - mp.acos(b)
    q = c + 2 * mp.pi * mp.ceil((t - c) / (2 * mp.pi))
    return q if q > t + EPS else q + 2 * mp.pi


def follow(b, R, t, x, v, end, until_rest=False):
    """events (kind, time, position, speed) up to the time end, and the state there; kinds: right, left, turn, rest"""
    b, R, t, x, v, end = (mp.mpf(q) for q in (b, R, t, x, v, end))
    out = []
    s = 0
    if v == 0:
        t = next_window(b, t)
        s = 1 if mp.cos(t + mp.mpf(10) ** -12) > 0 else -1
    while t < end:
        if v != 0:
            s = 1 if v > 0 else -1
        wall = s * R / 2
        V = lambda q, t=t, v=v, s=s: s * speed(b, s, t, v, q)
        X = lambda q, t=t, x=x, v=v, s=s, wall=wall: s * (place(b, s, t, x, v, q) - wall)
        A = lambda q, s=s: s * mp.cos(q) - b
        p = t if v != 0 else t + STEP / 16
        found = None
        while found is None:
            # a step never passes over a minimum of the speed, so that no pair of close velocity zeros is missed
            q = min(p + STEP, end, next_minimum(b, s, p))
            at_wall, stopped = X(q) >= 0, V(q) <= 0
            if at_wall or stopped:
                tz = zero(V, A, p, q) if stopped else None
                if at_wall or X(tz) >= 0:
                    found = ("right" if s > 0 else "left", zero(X, V, p, q if at_wall else tz))
                else:
                    found = ("stop", tz)
            elif q == end:
                return out, (place(b, s, t, x, v, end), speed(b, s, t, v, end))
            p = q
        kind, te = found
        if kind != "stop":
            ve = speed(b, s, t, v, te)
            out.append((kind, te, wall, abs(ve)))
            t, x, v = te, wall, -ve
            continue
        x = place(b, s, t, x, v, te)
        v = mp.mpf(0)
        if abs(mp.cos(te)) > b:
            out.append(("turn", te, x, mp.mpf(0)))
            t, s = te, 1 if mp.cos(te) > 0 else -1
        else:
            out.append(("rest", te, x, mp.mpf(0)))
            if until_rest:
                return out, (x, v)
            t = next_window(b, te)
            s = 1 if mp.cos(t + mp.mpf(10) ** -12) > 0 else -1
    return out, (x, v)


def strobe(b, R, z, n=1):
    for _ in range(n):
        z = follow(b, R, 0, z[0], z[1], 2 * mp.pi)[1]
    return z


def jacobian(f, z, h=mp.mpf(10) ** -9):
    """central differences with one extrapolation"""
    M = mp.matrix(2, 2)
    for j in (0, 1):
        col = []
        for k in (h, 2 * h):
            e = [mp.mpf(0), mp.mpf(0)]
            e[j] = k
            a, c = f((z[0] + e[0], z[1] + e[1])), f((z[0] - e[0], z[1] - e[1]))
            col.append([(a[i] - c[i]) / (2 * k) for i in (0, 1)])
        for i in (0, 1):
            M[i, j] = (4 * col[0][i] - col[1][i]) / 3
    return M


def fixed(f, z, steps=9):
    """fixed point of f near z by Newton's method"""
    z = (mp.mpf(z[0]), mp.mpf(z[1]))
    for _ in range(steps):
        y = f(z)
        J = jacobian(f, z)
        d = mp.lu_solve(J - mp.eye(2), mp.matrix([z[0] - y[0], z[1] - y[1]]))
        z = (z[0] + d[0], z[1] + d[1])
        if abs(d[0]) + abs(d[1]) < mp.mpf(10) ** -24:
            break
    return z, jacobian(f, z)


COUNT = [0]


def agree(name, value, printed, digits):
    """the value rounds to the printed decimal number (within one unit of its last digit)"""
    ok = abs(mp.mpf(value) - mp.mpf(printed)) <= mp.mpf(10) ** -digits
    print(
        "   %-62s %s   printed %s   %s"
        % (name, mp.nstr(mp.mpf(value), digits + 3, strip_zeros=False), printed, "ok" if ok else "DIFFERENT")
    )
    COUNT[0] += 1
    assert ok, name


def done():
    print("   %d numbers agree" % COUNT[0])
