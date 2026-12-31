"""The curves beta_q(kappa) for finite gaps, in floating point arithmetic (Section on finite gaps).

A locked motion of the type q = p/r and the order m is a sequence of phases phi_i = s + i alpha + y_i, alpha = (q - 1) pi, with period m and
mean s.  For given s and kappa the conditions that the speed of every arrival is the speed of the next departure are m equations for the
phases and the friction beta.  beta(s) is periodic, and its maximum is beta_q(kappa).  The program follows the solutions from wide gaps
downward and finds
  - the curve beta_q(kappa) and the smallest speed of the motion with the largest friction,
  - the gap kappa_1 at which this smallest speed vanishes,
  - the gap kappa_0 below which every solution with beta >= 0 has a velocity zero.
Output: betaq_finite.json, for every type the rows [kappa, beta_q, smallest speed] and the numbers kappa_1, kappa_0.
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GOLD = (5**0.5 - 1) / 2
N = 96  # values of s per period 2 pi/m


def order(p, r):
    return r if p * r % 2 else 2 * r


def orbit(p, r, k, s, x):
    """phases and friction (numbers x) of the motion with the mean phase s: Newton's method with derivatives by complex steps"""
    m = order(p, r)
    al = np.pi * p / r - np.pi

    def F(x):
        ph, b = x[:m], x[m]
        nx, pr = np.r_[ph[1:], ph[0] + m * al], np.r_[ph[-1] - m * al, ph[:-1]]
        t, u, c = nx - ph + np.pi, ph - pr + np.pi, np.cos
        speed = (k + c(ph) + c(pr)) / u + 2 * np.sin(ph) - b * (t + u) / 2 - (k + c(nx) + c(ph)) / t
        return np.r_[speed, ph.sum() / m - s - al * (m - 1) / 2]

    for _ in range(30):
        f = F(x + 0j).real
        J = np.array([F(x + 1e-30j * e).imag / 1e-30 for e in np.eye(m + 1)]).T
        d = np.linalg.solve(J, f)
        x = x - d
        if np.abs(d).max() > 1:
            break
        if np.abs(d).max() < 1e-13:
            return x
    raise ArithmeticError("Newton's method does not converge")


def follow(p, r, k0, k1, s, x, depth=6):
    """solution at the gap k1 from the solution x at k0; the step is halved if Newton's method fails.  None if there is no solution."""
    if x is None:
        return None
    try:
        return orbit(p, r, k1, s, x)
    except (ArithmeticError, np.linalg.LinAlgError):
        if depth == 0:
            return None
        k = (k0 + k1) / 2
        return follow(p, r, k, k1, s, follow(p, r, k0, k, s, x, depth - 1), depth - 1)


def low(p, r, k, x):
    """smallest speed on the m flights: at their ends and at the critical points of the speed"""
    m = order(p, r)
    al = np.pi * p / r - np.pi
    ph, b = x[:m], x[m]
    nx = np.r_[ph[1:], ph[0] + m * al]
    t = nx - ph + np.pi
    if t.min() <= 0 or abs(b) > 1:
        return -1.0
    W = (k + np.cos(ph) + np.cos(nx)) / t - np.sin(ph) + b * t / 2
    out = []
    for a, w, T in zip(ph, W, t):
        crit = [np.pi * (2 * j + 1) + e * np.arccos(b) - a for j in range(-6, int(T / np.pi) + 6) for e in (-1, 1)]
        out += [w - np.sin(a + z) + np.sin(a) - b * z for z in [0, T] + [z for z in crit if 0 < z < T]]
    return min(out)


def at(p, r, k, S, X, s):
    """solution with the mean phase s, from the solution at the nearest number of S"""
    m = order(p, r)
    j = int(np.argmin([abs(s - q) if x is not None else 9 for q, x in zip(S, X)]))
    try:
        return orbit(p, r, k, s, X[j] + np.r_[np.full(m, s - S[j]), 0])
    except (ArithmeticError, np.linalg.LinAlgError):
        return None


def largest(p, r, k, S, X):
    """the solution with the largest friction, by golden section"""
    m = order(p, r)
    i = int(np.argmax([-9 if x is None else x[m] for x in X]))
    a, b = S[i] - S[1], S[i] + S[1]
    value = lambda s: (lambda x: -9 if x is None else x[m])(at(p, r, k, S, X, s))
    for _ in range(45):
        c, d = b - GOLD * (b - a), a + GOLD * (b - a)
        if value(c) > value(d):
            b = d
        else:
            a = c
    return at(p, r, k, S, X, (a + b) / 2)


def best(p, r, k, S, X):
    """largest value of the smallest speed among the solutions with beta >= 0"""
    m = order(p, r)
    v = [(low(p, r, k, x), s) for s, x in zip(S, X) if x is not None and x[m] >= -1e-15]
    top = max(v)[1] if v else 0.0
    near = [q[1] for q in sorted(v)[-6:]] + [top]
    for s in np.unique(np.concatenate([q + S[1] * np.linspace(-1, 1, 41) for q in near])):
        x = at(p, r, k, S, X, s)
        if x is not None and x[m] >= -1e-15:
            v.append((low(p, r, k, x), s))
    return max(v)[0] if v else -1.0


def curve(p, r, gaps):
    m = order(p, r)
    S = 2 * np.pi * np.arange(N) / (N * m)
    X = [np.r_[s + np.arange(m) * (np.pi * p / r - np.pi), 0.0] for s in S]
    old, rows, ends = 1000.0, [], [None, None]

    def zero(f, ka, Xa, kb):
        """gap between ka (f > 0) and kb (f <= 0) at which f vanishes, by bisection"""
        for _ in range(12):
            k = (ka + kb) / 2
            Xk = [follow(p, r, ka, k, s, x) for s, x in zip(S, Xa)]
            if f(k, Xk) > 0:
                ka, Xa = k, Xk
            else:
                kb = k
        return (ka + kb) / 2

    speed_top = lambda k, X: low(p, r, k, largest(p, r, k, S, X))
    speed_best = lambda k, X: best(p, r, k, S, X)
    for k in np.geomspace(old, gaps[0], 12)[1:-1]:
        X = [follow(p, r, old, k, s, x) for s, x in zip(S, X)]
        old = k
    for k in gaps:
        Y = [follow(p, r, old, k, s, x) for s, x in zip(S, X)]
        if ends[0] is None:
            x = largest(p, r, k, S, Y)
            v = low(p, r, k, x)
            if v > 0:
                rows.append([float(k), float(x[m]), float(v)])
            else:
                ends[0] = zero(speed_top, old, X, k)
        if ends[0] is not None and best(p, r, k, S, Y) <= 0:
            ends[1] = zero(speed_best, old, X, k)
            break
        X, old = Y, k
    if ends[0] is not None:  # last point of the curve
        k0 = rows[-1][0]
        Z = [np.r_[s + np.arange(m) * (np.pi * p / r - np.pi), 0.0] for s in S]
        kk = 1000.0
        for k in np.r_[np.geomspace(1000.0, k0, 60)[1:], ends[0]]:
            Z = [follow(p, r, kk, k, s, x) for s, x in zip(S, Z)]
            kk = k
        x = largest(p, r, ends[0], S, Z)
        rows.append([float(ends[0]), float(x[m]), 0.0])
    return rows, ends


if __name__ == "__main__":
    out = {}
    gaps = np.geomspace(60, 0.3, 121)
    for p, r in ((1, 1), (3, 1), (2, 1), (5, 3), (4, 3), (3, 2), (1, 3), (1, 2), (2, 3), (3, 5), (7, 3), (5, 2)):
        rows, ends = curve(p, r, gaps)
        out["%d/%d" % (p, r)] = {"rows": rows, "kappa_1": ends[0], "kappa_0": ends[1]}
        A = np.array(rows)
        at14 = np.exp(np.interp(np.log(14.08), np.log(A[::-1, 0]), np.log(A[::-1, 1])))
        fmt = lambda v: "none above %.2f" % gaps[-1] if v is None else "%.3f" % v
        print(
            "q = %d/%d, m = %d: beta_q(60) = %.6g, beta_q(14.08) = %.4g, kappa_1 = %s, kappa_0 = %s"
            % (p, r, order(p, r), rows[0][1], at14 if A[-1, 0] < 14.08 else np.nan, fmt(ends[0]), fmt(ends[1])),
            flush=True,
        )
    json.dump(out, open(os.path.join(HERE, "betaq_finite.json"), "w"))
