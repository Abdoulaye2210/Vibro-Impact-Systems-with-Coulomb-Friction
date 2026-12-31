"""The stick map Gamma of Theorem 12.3 in floating point.

A release state is a particle at rest at the position s at the phase -a, a = arccos(f/F), where the force increases through the friction
threshold.  gamma(p, s) follows the solution to its next rest and returns the normalized position of that rest, the derivative
Gamma'(s), the number of half periods between the two releases and the numbers of impacts and reversals in between.  After a completed
accumulation of impacts the position is l and the derivative 0.  If there is no rest within the given number of events, 400 by default,
the position is nan.

Run:  python3 stickmap.py       (interval, critical point, fixed point, mean of log|Gamma'| and density at the reference point)
"""

import math

import numpy as np
from numba import njit
from vio import SLOW, leg, par, velocity


@njit(cache=True)
def gamma(p, s0, events=400):
    F, w, f, l, r = p[0], p[1], p[2], p[3], p[4]
    a = math.acos(f / F)
    t0 = -a / w
    t, x, v, s = t0, s0, 0.0, 1
    # derivatives of the state at the fixed time t with respect to s0
    dx, dv = 1.0, 0.0
    hits = turns = 0
    for _ in range(events):
        xw = r if s > 0 else l
        end, te, cov = leg(F, w, f, a, s, t, v, s * (xw - x), t + 1e6)
        c = F * math.cos(w * te)
        dx += (te - t) * dv
        if end == 1:
            vm = velocity(F, w, f, s, t, v, te)
            hits += 1
            if abs(vm) <= SLOW * F / w and s * c >= -f:
                ph = math.pi - a if s > 0 else 2 * math.pi - a  # release from the right or from the left wall
                k = math.ceil((w * te - ph) / (2 * math.pi))
                return l, 0.0, int(round((ph + 2 * math.pi * k + a) / math.pi)), hits, turns
            dv = 2 * c / vm * dx - dv
            dx = -dx
            t, x, v, s = te, xw, -vm, -s
            continue
        t, x, v = te, x + s * cov, 0.0
        if abs(c) > f:
            dv *= (abs(c) - f) / (abs(c) + f)
            s = 1 if c > 0 else -1
            turns += 1
            continue
        k = math.floor((w * te + a) / math.pi)  # the next window begins at the phase (k + 1) pi - a
        n = k + 1
        if n % 2 == 0:
            return x, dx, n, hits, turns
        return l + r - x, -dx, n, hits, turns
    return math.nan, math.nan, 0, hits, turns


@njit(cache=True)
def orbit(p, s, n, skip=0):
    """n iterates after skip transient ones, and the mean of log|Gamma'| along them"""
    out = np.empty(n)
    for _ in range(skip):
        s = gamma(p, s)[0]
    q = 0.0
    for i in range(n):
        out[i] = s
        s, d, _, _, _ = gamma(p, s)
        q += math.log(abs(d)) if d != 0 else -700.0
    return out, q / n


def minimum(p, a, b):
    """critical point of a unimodal branch by golden section, then its value"""
    g = 0.5 * (math.sqrt(5) - 1)
    for _ in range(90):
        u, v = b - g * (b - a), a + g * (b - a)
        if gamma(p, u)[0] < gamma(p, v)[0]:
            b = v
        else:
            a = u
    c = 0.5 * (a + b)
    return c, gamma(p, c)[0]


def root(fun, a, b, steps=80):
    fa = fun(a)
    for _ in range(steps):
        m = 0.5 * (a + b)
        fm = fun(m)
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
    return 0.5 * (a + b)


def main():
    p = par(0.4, 2.0)
    c, lo = minimum(p, -0.75, -0.45)
    hi = gamma(p, lo)[0]
    fix = root(lambda s: gamma(p, s)[0] - s, -0.72, -0.65)
    print(
        "reference point: Gamma maps [%.5f, %.5f] into itself, minimum at %.4f, fixed point %.4f with Gamma' = %.4f"
        % (lo, hi, c, fix, gamma(p, fix)[1])
    )
    print("one step takes %d half periods, with %d impacts and %d reversal" % gamma(p, fix)[2:])
    x, lam = orbit(p, -0.6, 10_000_000, 1000)
    print(
        "mean of log|Gamma'| along 10^7 iterates: %.4f; divided by the time 1.5 T of one step: %.4f per period"
        % (lam, lam / 1.5)
    )
    q = np.array([orbit(p, x[10_000 * i], 1000)[1] for i in range(1000)])
    print(
        "means over stretches of 1000 iterates: between %.3f and %.3f, 5 and 95 percent points %.3f and %.3f"
        % (q.min(), q.max(), *np.quantile(q, (0.05, 0.95)))
    )
    h, e = np.histogram(x[:1_000_000], bins=200, range=(-0.8, -0.4), density=True)
    print(
        "density of 10^6 iterates in bins of width 1/500: largest value %.1f near %.3f"
        % (h.max(), 0.5 * (e[h.argmax()] + e[h.argmax() + 1]))
    )


if __name__ == "__main__":
    main()
