"""The stick map at the reference point: the inequalities behind Theorem 12.4(a) to (d).

(a) A cover of I = [-0.7640, -0.4379] by closed intervals, on each of which the sequence of events R, L, R, reversal, stick is certified,
    with enclosures of Gamma, of its derivative and of the time at which the stick begins.
(b) The fixed point p_* by the interval Newton test.
(c) Two orbits of period five, by a change of sign of Gamma^5 - id.
(d) No orbit of period three: Gamma^3 - id has no zero in I except p_*.
Ball arithmetic with 200 bits; the printed bounds are rounded outward.  Run:  python3 cap_stick.py"""

import time

from fmtexact import interval, up
from vmap import ZERO, Failure, System, arb
from vstick import iterate, stick_map

EVENTS = "RLRVS"


def need(cond, what):
    if not cond:
        raise ArithmeticError("not certified: " + what)


def pieces_of(a, b):
    m = ((a + b) / 2).mid()
    return m, ((b - a) / 2).abs_upper() + arb(2) ** -180


def cover(S, lo, hi, start=64, width=arb("0.0045"), depth=20, room=("4e-6", "3.5e-6"), wait=arb(1)):
    """cover of [lo, hi] with the certified sequence of events; an interval is halved as long as the sequence is not certified or the
    enclosure of Gamma or of the time of the stick is too wide or Gamma does not map it into [lo + room[0], hi - room[1]]
    """
    low, high = lo + arb(room[0]), hi - arb(room[1])
    h = (hi - lo) / start
    ends = [lo] + [(lo + h * k).mid() for k in range(1, start)] + [hi]
    stack = [(ends[k], ends[k + 1], 0) for k in range(start)][::-1]
    done, G, D, T, small = 0, None, ZERO, None, None
    while stack:
        a, b, n = stack.pop()
        m, r = pieces_of(a, b)
        try:
            q = stick_map(S, m, r)
            ok = (
                q.seq == EVENTS
                and q.left
                and 2 * q.b.rad() < width
                and 2 * q.time.rad() < wait
                and q.b > low
                and q.b < high
            )
        except Failure:
            q, ok = None, False
        if not ok:
            need(n < depth, "the sequence of events near %s" % m.str(8, radius=False))
            stack += [(m, b, n + 1), (a, m, n + 1)]
            continue
        done += 1
        G = q.b if G is None else G.union(q.b)
        T = q.time if T is None else T.union(q.time)
        D = D.max(q.d.abs_upper())
        small = r if small is None or r < small else small
    return done, G, D, T, 2 * small


def fixed_point(S, guess, rad="1e-12"):
    """interval Newton test for Gamma(x) - x near the guess"""
    m, r = arb(guess), arb(rad)
    for _ in range(3):  # better center
        q = stick_map(S, m, ZERO)
        m = (m - (q.c - m) / (q.d - 1)).mid()
    q = stick_map(S, m, r)
    c = stick_map(S, m, ZERO)
    N = m - (c.c - m) / (q.d - 1)
    need(arb(m, r).contains_interior(N), "the fixed point")
    p = stick_map(S, N.mid(), N.rad())
    return N, p.d


def float_iterate(S, x, n):
    for _ in range(n):
        x = float(stick_map(S, arb(x), ZERO).c.mid())
    return x


def periodic(S, n, y, say=print):
    """orbit of minimal period n (prime) through a point within 1e-9 of the floating-point number y"""
    x1, x2 = arb(y - 1e-9), arb(y + 1e-9)
    f = [iterate(S, x, ZERO, n)[0] - x for x in (x1, x2)]
    need((f[0] < 0 and f[1] > 0) or (f[0] > 0 and f[1] < 0), "the change of sign of Gamma^%d - id" % n)
    m, r = pieces_of(x1, x2)
    q = stick_map(S, m, r)
    need(not q.b.overlaps(arb(m, r)), "Gamma(y) differs from y")
    say(
        "period %d near y = %.12f: Gamma^%d(x) - x in %s e-9 at y - 1e-9 and in %s e-9 at y + 1e-9; Gamma([y - 1e-9, y + 1e-9]) in %s"
        % (n, y, n, interval(f[0] * 10**9, 5), interval(f[1] * 10**9, 5), interval(q.b, 7))
    )


def orbit(S, y, n):
    x, out = arb(y), []
    for _ in range(n):
        x = iterate(S, x.mid(), x.rad(), 1)[2]
        out.append(x)
    return out


def bisect_periodic(S, n, a, b):
    """zero of Gamma^n - id between two floating-point numbers with different signs"""
    fa = float_iterate(S, a, n) - a
    for _ in range(60):
        m = 0.5 * (a + b)
        fm = float_iterate(S, m, n) - m
        if (fm > 0) == (fa > 0):
            a = m
        else:
            b = m
    return 0.5 * (a + b)


def exclude_three(S, lo, hi, p, start=256, near=arb("0.0007"), depth=14):
    """covers [lo, hi]; returns the number of enclosures, the union of the intervals left around p, and (Gamma^3)' - 1 on it"""
    h = (hi - lo) / start
    ends = [lo] + [(lo + h * k).mid() for k in range(1, start)] + [hi]
    stack = [(ends[k], ends[k + 1], 0) for k in range(start)][::-1]
    count, left = 0, []
    while stack:
        a, b, n = stack.pop()
        m, r = pieces_of(a, b)
        count += 1
        try:
            c, d, val = iterate(S, m, r, 3)
            if not (val - arb(m, r)).overlaps(ZERO) or not (c - m + (d - 1) * arb(0, r)).overlaps(ZERO):
                continue
        except Failure:
            pass
        if b > p - near and a < p + near:
            left.append((a, b))
            continue
        need(n < depth, "Gamma^3 - id near %s" % m.str(8, radius=False))
        stack += [(m, b, n + 1), (a, m, n + 1)]
    A, B = left[0][0], left[-1][1]
    for (a, b), (c, _) in zip(left, left[1:]):
        need(b >= c, "the remaining intervals are adjacent")
    need(A < p and p < B, "p_* lies in the remaining interval")
    D = None
    k = 16
    for i in range(k):
        a, b = A + (B - A) * i / k, A + (B - A) * (i + 1) / k
        m, r = pieces_of(a, b)
        d = iterate(S, m, r, 3)[1] - 1
        D = d if D is None else D.union(d)
    need(D < 0, "Gamma^3 - id is decreasing near p_*")
    return count, A.union(B), D


def main():
    t = time.time()
    S = System("0.4", "2")
    lo, hi = arb("-0.7640"), arb("-0.4379")
    print("(beta, kappa) = (0.4, 2), F = omega = 1, l = -1, r = 1; I = [-0.7640, -0.4379]; 200 bits")
    n, G, D, T, small = cover(S, lo, hi, wait=arb("0.004"))
    need(G > lo and G < hi, "Gamma(I) in the interior of I")
    need(T > arb("7.6516") and T < arb("8.0453"), "the time of the stick")
    print(
        "(a) %d intervals (the smallest of length %s): impacts right, left, right, reversal, stick, release to the left"
        % (n, small.str(2, radius=False))
    )
    print(
        "    Gamma(I) in %s, |Gamma'| <= %s, the stick begins at a time in %s"
        % (interval(G, 7), up(D, 3), interval(T, 4))
    )
    p, dp = fixed_point(S, -0.684323137518)
    print("(b) p_* in %s, Gamma'(p_*) in %s" % (interval(p, 15), interval(dp, 7)))
    ys = [bisect_periodic(S, 5, a, b) for a, b in ((-0.7558835, -0.7558832), (-0.6596696, -0.6596694))]
    print("(c)", end=" ")
    for y in ys:
        periodic(S, 5, y)
        print("    its images: " + ", ".join(interval(x, 12) for x in orbit(S, y, 4)))
        print("   ", end=" ")
    print("|Gamma'|^4 * 1.01e-9 <= %s e-7" % up(D**4 * arb("1.01e-9") * 10**7, 2))
    c, A, d = exclude_three(S, lo, hi, p)
    print(
        "(d) %d enclosures: Gamma^3 - id has no zero in I outside %s, where (Gamma^3)' - 1 in %s"
        % (c, interval(A, 8), interval(d, 4))
    )
    print("all inequalities of Theorem 12.4(a) to (d) hold; %.1f s" % (time.time() - t))


if __name__ == "__main__":
    main()
