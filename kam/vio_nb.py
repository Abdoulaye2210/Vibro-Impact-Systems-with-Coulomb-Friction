"""Independent event-driven integrator for the scaled model (F = omega = 1, walls at -h and h, h = kappa/2):

    x'' in cos t - beta Sgn(x'),  elastic reflection at the walls,

with the event rules of Section 3 (reversal if |cos t| > beta at a velocity zero, stick otherwise, release at
the next window edge in the direction of the force; rest on a wall after an accumulation of impacts, released
when the force pulls away with |cos t| > beta).  Written from the model equations only, independently of the certified programs.

Event detection is conservative: between two evaluations the step is the largest h for which the second-order
Taylor bound of the speed u = s v (|u''| <= 1) and of the distance d to the wall ahead (|d''| <= 1 + beta)
stays positive, so no event can be skipped; near an event the steps converge quadratically.

Codes: mode 0 flight, 1 rest in the gap, 2 rest on the right wall, 3 rest on the left wall.
Event codes: 0 none (end time reached), 1 impact, 2 reversal, 3 stick, 4 release, 5 rest on a wall (chatter),
-1 failure (too many steps)."""

import math
import numpy as np
from numba import njit

TWO_PI = 2 * math.pi
W_REST = 1e-9  # impacts slower than this complete a chatter (the remaining time is below 1e-8)


@njit(cache=True)
def _V(t, tb, vb, s, b):
    return vb + math.sin(t) - math.sin(tb) - s * b * (t - tb)


@njit(cache=True)
def _X(t, tb, xb, vb, s, b):
    dt = t - tb
    return xb + (vb - math.sin(tb)) * dt - (math.cos(t) - math.cos(tb)) - s * b * dt * dt / 2


@njit(cache=True)
def next_release(t, b, a, kind):
    """next time >= t at which a particle at rest is released.
    kind 1: rest in the gap (either window); kind 2: right wall (needs cos < -b); kind 3: left wall (cos > b).
    Returns (time, direction)."""
    c = math.cos(t)
    if kind == 2 and c < -b:
        return t, -1.0
    if kind == 3 and c > b:
        return t, 1.0
    if kind == 1 and abs(c) > b:
        return t, (1.0 if c > 0 else -1.0)
    n1 = math.ceil((t + a) / TWO_PI)
    t1 = TWO_PI * n1 - a  # cos increases through b
    n2 = math.ceil((t - (math.pi - a)) / TWO_PI)
    t2 = TWO_PI * n2 + math.pi - a  # cos decreases through -b
    if kind == 2:
        return t2, -1.0
    if kind == 3:
        return t1, 1.0
    if t1 <= t2:
        return t1, 1.0
    return t2, -1.0


@njit(cache=True)
def advance(t, x, v, mode, s, t_end, b, h):
    """Advance to the next event or to t_end. Returns (t, x, v, mode, s, event, impact_speed)."""
    a = math.acos(b)
    if mode != 0:
        kind = mode
        tr, dirn = next_release(t, b, a, kind)
        if tr >= t_end:
            return t_end, x, 0.0, mode, s, 0, 0.0
        # release: start a flight from rest at tr with sign dirn
        return tr, x, 0.0, 0, dirn, 4, 0.0
    tb, xb, vb = t, x, v
    M = 1.0 + b
    # start of a flight from rest (u = 0, u' = 0): third-order step
    first = True
    for it in range(200000):
        u = s * _V(t, tb, vb, s, b)
        up = s * math.cos(t) - b
        xx = _X(t, tb, xb, vb, s, b)
        d = h - s * xx
        dp = -u
        if d < 0.0:
            d = 0.0
        if u < 0.0:
            u = 0.0
        # safe step for u
        if first and u == 0.0 and abs(up) < 1e-9:
            # start from rest at a release: u' = 0 and u'' = -s sin t > 0, so u(t+h) >= u'' h^2/2 - h^3/6 > 0
            # for h < 3 u''; the step 1.5 |sin t| (at most 1e-4) is safe for u
            hu = min(1e-4, 1.5 * abs(math.sin(t)))
        elif u == 0.0 and up <= 0.0:
            hu = 0.0
        elif up >= 0.0:
            hu = up + math.sqrt(up * up + 2.0 * u)
        else:
            hu = 2.0 * u / (math.sqrt(up * up + 2.0 * u) - up)
        # safe step for d
        if dp >= 0.0:
            hd = (dp + math.sqrt(dp * dp + 2.0 * M * d)) / M
        else:
            hd = 2.0 * d / (math.sqrt(dp * dp + 2.0 * M * d) - dp)
        first = False
        step = min(hu, hd)
        if t + step >= t_end:
            te = t_end
            return te, _X(te, tb, xb, vb, s, b), _V(te, tb, vb, s, b), 0, s, 0, 0.0
        if step > 1e-13:
            t = t + step
            continue
        # an event is reached at about t
        if hd <= hu:
            # wall: one Newton step on X - s h
            vv = _V(t, tb, vb, s, b)
            if vv != 0.0:
                t = t - (_X(t, tb, xb, vb, s, b) - s * h) / vv
            w = abs(_V(t, tb, vb, s, b))
            xw = s * h
            if w < W_REST:
                return t, xw, 0.0, (2 if s > 0 else 3), s, 5, w
            return t, xw, -_V(t, tb, vb, s, b), 0, -s, 1, w
        # velocity zero: one Newton step on V
        dv = math.cos(t) - s * b
        if dv != 0.0:
            tn = t - _V(t, tb, vb, s, b) / dv
            if tn > t:
                t = tn
        xz = _X(t, tb, xb, vb, s, b)
        c = math.cos(t)
        if -s * c > b:
            return t, xz, 0.0, 0, -s, 2, 0.0  # reversal: new sign is that of the force
        return t, xz, 0.0, 1, s, 3, 0.0  # stick
    return t, x, v, mode, s, -1, 0.0


@njit(cache=True)
def adv_mod(tl, noff, x, v, mode, s, t_end, b, h):
    """advance() with the time kept as tl + 2 pi noff, tl in [0, 2 pi) at the start of each call,
    so that the phase keeps full precision over long runs."""
    if tl >= TWO_PI:
        k = math.floor(tl / TWO_PI)
        tl -= k * TWO_PI
        noff += k
    tl2, x, v, mode, s, ev, w = advance(tl, x, v, mode, s, t_end - TWO_PI * noff, b, h)
    return tl2, noff, x, v, mode, s, ev, w


@njit(cache=True)
def run(x0, v0, t0, t_end, b, h, counts):
    """Integrate from (x0, v0) at t0 to t_end; counts[0..5] accumulate events by code (0 unused);
    counts[6] records failures. Returns (x, v, mode)."""
    noff = math.floor(t0 / TWO_PI)
    tl = t0 - TWO_PI * noff
    x, v = x0, v0
    if v > 0:
        mode, s = 0, 1.0
    elif v < 0:
        mode, s = 0, -1.0
    else:
        mode, s = 1, 1.0
        if x >= h:
            mode = 2
        elif x <= -h:
            mode = 3
    for k in range(10000000):
        tl, noff, x, v, mode, s, ev, w = adv_mod(tl, noff, x, v, mode, s, t_end, b, h)
        if ev == -1:
            counts[6] += 1
            return x, v, mode
        if ev == 0:
            return x, v, mode
        counts[ev] += 1
    return x, v, mode


@njit(cache=True)
def classify(x0, v0, b, h, nzf, nextra, nlast):
    """Classification of initial states: 0 = no velocity zero in nzf periods;
    1 = at least one stick (or rest on a wall) during nlast periods after nextra further periods (stick attractor);
    2 = reversals but no stick and no impact in those periods (sliding family); 3 = other or failure.
    Returns (class, time of the first velocity zero)."""
    tl = 0.0
    noff = 0
    x = x0
    v = v0
    mode = 0 if v != 0 else 1
    s = 1.0 if v > 0 else -1.0
    tz = -1.0
    tend = TWO_PI * nzf
    while True:
        tl, noff, x, v, mode, s, ev, w = adv_mod(tl, noff, x, v, mode, s, tend, b, h)
        if ev == 0:
            return 0, tend
        if ev == -1:
            return 3, tl + TWO_PI * noff
        if ev == 2 or ev == 3 or ev == 5:
            tz = tl + TWO_PI * noff
            break
    tend = math.ceil(tz / TWO_PI) * TWO_PI + TWO_PI * nextra
    while tl + TWO_PI * noff < tend - 1e-9:
        tl, noff, x, v, mode, s, ev, w = adv_mod(tl, noff, x, v, mode, s, tend, b, h)
        if ev == -1:
            return 3, tz
        if ev == 0:
            break
    # windows of nlast periods until the fate is clear (at most 200 windows)
    for win in range(200):
        tend2 = tend + TWO_PI * nlast * (win + 1)
        nst = 0
        nimp = 0
        nrev = 0
        while True:
            tl, noff, x, v, mode, s, ev, w = adv_mod(tl, noff, x, v, mode, s, tend2, b, h)
            if ev == 0:
                break
            if ev == 1:
                nimp += 1
            elif ev == 2:
                nrev += 1
            elif ev == 3 or ev == 5:
                nst += 1
            elif ev == -1:
                return 3, tz
        if nst > 0:
            return 1, tz
        if nimp == 0 and nrev > 0:
            return 2, tz
    return 3, tz


def strobe(x0, v0, b, h, n=1, t0=0.0):
    counts = np.zeros(7, dtype=np.int64)
    x, v = x0, v0
    for i in range(n):
        x, v, mode = run(x, v, t0 + TWO_PI * i, t0 + TWO_PI * (i + 1), b, h, counts)
    return x, v, counts


@njit(cache=True)
def stick_map(sp, b, h, ev_out):
    """the stick map Gamma(s): release to the right from rest at position sp at the time -a, run to the first
    stick in the gap; returns (-x_stick, t_stick). ev_out[0..7] receives the event codes in order (-9 = unused)."""
    a = math.acos(b)
    for i in range(ev_out.shape[0]):
        ev_out[i] = -9
    t, x, v, mode, s = -a, sp, 0.0, 0, 1.0
    n = 0
    for k in range(1000):
        t, x, v, mode, s, ev, w = advance(t, x, v, mode, s, 1e9, b, h)
        if n < ev_out.shape[0]:
            ev_out[n] = ev
        n += 1
        if ev == 3:
            return -x, t
        if ev == -1 or ev == 5:
            return math.nan, t
    return math.nan, t


@njit(cache=True)
def run_log(x0, v0, t0, t_end, b, h, log_t, log_e, log_x):
    """Like run() but records the events (time, code, position) into the given arrays.
    Returns (x, v, mode, number of events)."""
    noff = math.floor(t0 / TWO_PI)
    tl = t0 - TWO_PI * noff
    x, v = x0, v0
    if v > 0:
        mode, s = 0, 1.0
    elif v < 0:
        mode, s = 0, -1.0
    else:
        mode, s = 1, 1.0
    n = 0
    for k in range(10000000):
        tl, noff, x, v, mode, s, ev, w = adv_mod(tl, noff, x, v, mode, s, t_end, b, h)
        if ev == 0 or ev == -1:
            return x, v, mode, n
        if n < log_t.shape[0]:
            log_t[n] = tl + TWO_PI * noff
            log_e[n] = ev
            log_x[n] = x
        n += 1
    return x, v, mode, n
