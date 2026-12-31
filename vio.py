"""Event-driven integrator of the forced oscillator with dry friction between two elastic walls,

    x'' in F cos(omega t) - f Sgn(x'),   l < x < r,        x' -> -x' at x = l and x = r.

Every flight is explicit (Lemma 3.2).  Its velocity is the sum of a sinusoid and of a linear function; its critical points are
known, so that the first velocity zero is bracketed between two of them and refined by a safeguarded Newton iteration.  Up to that
zero the position is monotone, and the first crossing of a wall is found in the same way.  At every event the motion continues as
Lemmas 3.3 and 3.4 say.  The derivative of the flow is carried along with the matrices of Lemma 4.4.

    p = par(beta, kappa)               parameters F = omega = 1, f = beta, walls at -kappa/2 and kappa/2
    p = par(beta, kappa, e)            the same with the restitution coefficient e at the walls (restitution.py)
    z1, D, n = flow(p, t0, z, t1)      state at the time t1, derivative, numbers of the events, first velocity zero
    strobe(p, z, n)                    n-th iterate of the stroboscopic map
    events(p, t0, z, t1)               list of the events with their times and states
    newton(p, z, n)                    periodic point of the period n T near z
"""

import math

import numpy as np
from numba import njit

# kinds of events
RIGHT, LEFT, REVERSAL, REST, WALL, CHATTER = 0, 1, 2, 3, 4, 5
NAMES = ("right wall", "left wall", "reversal", "rest in the gap", "rest on a wall", "end of an accumulation")
SLOW = 1e-7  # an impact slower than SLOW*F/omega ends an accumulation of impacts
NEVER = 1e300  # time of an event that does not happen


def par(beta, kappa, e=1.0):
    """parameters of the scaled system"""
    return np.array([1.0, 1.0, float(beta), -0.5 * float(kappa), 0.5 * float(kappa), float(e)])


def params(F, omega, f, l, r, e=1.0):
    return np.array([F, omega, f, l, r, e], float)


@njit(cache=True)
def velocity(F, w, f, s, t0, v0, t):
    """velocity at the time t of the flight with the sign s that has the velocity v0 at the time t0"""
    d = t - t0
    return v0 + 2 * F / w * math.cos(w * (t0 + 0.5 * d)) * math.sin(0.5 * w * d) - s * f * d


@njit(cache=True)
def displacement(F, w, f, s, t0, v0, t):
    """distance x(t) - x(t0) of the same flight; written so that it is accurate for short flights"""
    d = t - t0
    a = 0.5 * w * d
    q = 2 * F / w**2 * math.sin(w * t0 + a) * math.sin(a) - F / w * math.sin(w * t0) * d
    if abs(a) < 0.05:  # series of the difference, to avoid cancellation
        S, C, b = math.sin(w * t0), math.cos(w * t0), w * d
        c2 = b * b * (0.5 - b * b * (1 / 24 - b * b * (1 / 720 - b * b * (1 / 40320 - b * b / 3628800))))
        s3 = b * b * b * (1 / 6 - b * b * (1 / 120 - b * b * (1 / 5040 - b * b * (1 / 362880 - b * b / 39916800))))
        q = F / w**2 * (C * c2 - S * s3)
    return v0 * d + q - 0.5 * s * f * d * d


@njit(cache=True)
def next_critical(w, a, s, t):
    """first critical point of the speed after t: the phases -a and a for s = 1, pi - a and pi + a for s = -1"""
    c = 0.0 if s > 0 else math.pi
    y = w * t - c + a
    k = math.floor(y / (2 * math.pi))
    y -= 2 * math.pi * k
    tol = 1e-13 + 1e-15 * abs(w * t)  # rounding of the phase at large times
    if y < 2 * a - tol:
        return (c + a + 2 * math.pi * k) / w, True  # the speed increases until then
    if y < 2 * math.pi - tol:
        return (c - a + 2 * math.pi * (k + 1)) / w, False
    return (c + a + 2 * math.pi * (k + 1)) / w, True


@njit(cache=True)
def zero_speed(F, w, f, a, s, t0, v0, t1):
    """first zero in (t0, t1] of the speed s v of a flight, or NEVER"""
    p = t0
    while p < t1:
        q, up = next_critical(w, a, s, p)
        if q > t1:
            q = t1
        hq = s * velocity(F, w, f, s, t0, v0, q)
        if not up and hq <= 0:
            lo, hi = p, q
            t = lo + (hi - lo) * 0.5
            for _ in range(200):
                h = s * velocity(F, w, f, s, t0, v0, t)
                if h > 0:
                    lo = t
                else:
                    hi = t
                g = s * F * math.cos(w * t) - f
                n = t - h / g if g != 0 else lo
                if not lo < n < hi:
                    n = 0.5 * (lo + hi)
                if abs(n - t) <= 1e-16 * max(1.0, abs(t)) or hi - lo <= 2e-16 * max(1.0, abs(t)):
                    t = n
                    break
                t = n
            return t
        p = q
    return NEVER


@njit(cache=True)
def wall_time(F, w, f, s, t0, v0, dist, t1):
    """time in (t0, t1] at which the flight has covered the distance dist > 0; the distance grows on (t0, t1)"""
    lo, hi = t0, t1
    t = 0.5 * (lo + hi)
    for _ in range(200):
        g = s * displacement(F, w, f, s, t0, v0, t) - dist
        if g < 0:
            lo = t
        else:
            hi = t
        h = s * velocity(F, w, f, s, t0, v0, t)
        n = t - g / h if h > 0 else lo
        if not lo < n < hi:
            n = 0.5 * (lo + hi)
        if abs(n - t) <= 1e-16 * max(1.0, abs(t)) or hi - lo <= 2e-16 * max(1.0, abs(t)):
            t = n
            break
        t = n
    return t


@njit(cache=True)
def leg(F, w, f, a, s, t0, v0, dist, t1):
    """how the flight with the sign s from (t0, v0) ends: (0, t1, distance) no event before t1, (1, time, dist) impact after the distance
    dist, (2, time, distance) velocity zero.  The search advances by one period at a time."""
    h = t0
    while True:
        h = min(h + 2 * math.pi / w, t1)
        tz = zero_speed(F, w, f, a, s, t0, v0, h)
        te = min(tz, h)
        cov = s * displacement(F, w, f, s, t0, v0, te)
        if cov >= dist:
            return 1, wall_time(F, w, f, s, t0, v0, dist, te), dist
        if tz < NEVER:
            return 2, tz, cov
        if h >= t1:
            return 0, t1, cov


@njit(cache=True)
def next_window(w, a, t):
    """first time t' >= t at which |c| exceeds f just after t'"""
    y = (w * t + a) / math.pi
    k = math.floor(y)
    if (y - k) * math.pi < 2 * a:
        return t
    return max(t, (math.pi * (k + 1) - a) / w)


@njit(cache=True)
def pull_time(w, a, side, t):
    """first time t' >= t at which the force pulls the particle off the wall (side = 1: right, -1: left) with more than f"""
    c = math.pi if side > 0 else 0.0
    y = w * t - c + a
    k = math.floor(y / (2 * math.pi))
    if y - 2 * math.pi * k < 2 * a:
        return t
    return max(t, (c - a + 2 * math.pi * (k + 1)) / w)


@njit(cache=True)
def core(p, t0, x, v, t1, D, n, log):
    """advances the state (x, v) from t0 to t1; D is multiplied by the derivative of the flow

    n[0:6] counts the events by kind, n[6] receives the time of the first velocity zero (in the gap or on a wall, NEVER if there is
    none), n[7] the smallest speed at an impact; the events go to the rows of log as (time, kind, position, velocity before).
    """
    F, w, f, l, r, e = p[0], p[1], p[2], p[3], p[4], p[5]
    a = math.acos(f / F)
    t, rows = t0, 0
    while t < t1:
        if v == 0.0:
            wall = 1 if x >= r else (-1 if x <= l else 0)
            if n[6] > t:
                n[6] = t
            if wall != 0:
                go = pull_time(w, a, wall, t)
                D[:, :] = 0.0
                if go > t:
                    n[WALL] += 1
                    if rows < log.shape[0]:
                        log[rows, 0], log[rows, 1], log[rows, 2], log[rows, 3] = t, WALL, x, go
                        rows += 1
                s = -wall
            else:
                go = next_window(w, a, t)
                if go > t:
                    n[REST] += 1
                    D[1, 0] = D[1, 1] = 0.0
                    if rows < log.shape[0]:
                        log[rows, 0], log[rows, 1], log[rows, 2], log[rows, 3] = t, REST, x, go
                        rows += 1
                s = 1 if math.cos(w * go) > 0 else -1
            if go >= t1:
                break
            t = go
        else:
            s = 1 if v > 0 else -1
        xw = r if s > 0 else l
        end, te, cov = leg(F, w, f, a, s, t, v, s * (xw - x), t1)
        d = te - t
        for j in range(2):
            D[0, j] += d * D[1, j]
        if end == 0:  # no event before t1
            v = velocity(F, w, f, s, t, v, t1)
            x += s * cov
            break
        c = F * math.cos(w * te)
        if end == 1:  # impact on the wall xw
            vm = velocity(F, w, f, s, t, v, te)
            sp = abs(vm)
            n[RIGHT if s > 0 else LEFT] += 1
            n[7] = min(n[7], sp)
            if rows < log.shape[0]:
                log[rows, 0], log[rows, 1], log[rows, 2], log[rows, 3] = te, (RIGHT if s > 0 else LEFT), xw, vm
                rows += 1
            x, t = xw, te
            if sp <= SLOW * F / w and s * c >= -f:  # the accumulation of impacts is completed
                n[CHATTER] += 1
                if rows < log.shape[0]:
                    log[rows, 0], log[rows, 1], log[rows, 2], log[rows, 3] = te, CHATTER, xw, vm
                    rows += 1
                D[:, :] = 0.0
                v = 0.0
                continue
            m = ((1 + e) * c + (1 - e) * f * s) / vm if vm != 0 else 0.0
            for j in range(2):
                D[1, j] = m * D[0, j] - e * D[1, j]
                D[0, j] = -e * D[0, j]
            v = -e * vm
            continue
        # a velocity zero in the gap
        x, v, t = x + s * cov, 0.0, te
        n[6] = min(n[6], te)
        if abs(c) > f:
            n[REVERSAL] += 1
            q = (abs(c) - f) / (abs(c) + f)
            D[1, 0] *= q
            D[1, 1] *= q
            if rows < log.shape[0]:
                log[rows, 0], log[rows, 1], log[rows, 2], log[rows, 3] = te, REVERSAL, x, 0.0
                rows += 1
    return x, v, rows


EMPTY = np.zeros((0, 4))


def fresh():
    n = np.zeros(8)
    n[6] = n[7] = NEVER
    return n


def flow(p, t0, z, t1):
    """state at t1, derivative of the flow, counters (see core)"""
    D, n = np.eye(2), fresh()
    x, v, _ = core(p, float(t0), float(z[0]), float(z[1]), float(t1), D, n, EMPTY)
    return np.array([x, v]), D, n


def period(p):
    return 2 * math.pi / p[1]


def strobe(p, z, n=1):
    T = period(p)
    for _ in range(n):
        z = flow(p, 0.0, z, T)[0]
    return z


def dstrobe(p, z, n=1):
    """Phi^n(z), its derivative, and whether the velocity never vanishes during these n periods"""
    T, D, free = period(p), np.eye(2), True
    for _ in range(n):
        z, M, c = flow(p, 0.0, z, T)
        D, free = M @ D, free and c[6] > T
    return z, D, free


def events(p, t0, z, t1, nmax=100000):
    """list of (time, kind, position, velocity before the event, or time of the release for a rest)"""
    D, n, log = np.eye(2), fresh(), np.zeros((nmax, 4))
    _, _, m = core(p, float(t0), float(z[0]), float(z[1]), float(t1), D, n, log)
    return [(q[0], int(q[1]), q[2], q[3]) for q in log[:m]]


def mirror(p, z):
    return np.array([p[3] + p[4] - z[0], -z[1]])


def half(p, z):
    """the half-period map sigma and its derivative"""
    y, D, _ = flow(p, 0.0, z, 0.5 * period(p))
    return mirror(p, y), -D


def newton(p, z, n=1, tol=1e-14, steps=40):
    """fixed point of Phi^n near z by Newton's method with the derivative of the integrator"""
    z = np.array(z, float)
    for _ in range(steps):
        y, D, _ = dstrobe(p, z, n)
        d = np.linalg.solve(D - np.eye(2), z - y)
        z = z + d
        if abs(d).max() < tol:
            break
    return z


def path(p, t0, z, times):
    """states at an increasing list of times"""
    out, t = [], t0
    for q in times:
        z = flow(p, t, z, q)[0]
        t = q
        out.append(z)
    return np.array(out)


if __name__ == "__main__":
    p = par(0.4, 2.0)
    print("reference point: motion from (0.3435, 0.7753) during one period")
    for t, k, x, v in events(p, 0.0, (0.3435, 0.7753), 2 * math.pi):
        print("  t = %.12f  %-22s x = %+.12f  velocity before %+.12f" % (t, NAMES[k], x, v))
    print("  state after the period (%.12f, %.12f)" % tuple(strobe(p, (0.3435, 0.7753))))
