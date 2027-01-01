"""Larger forcing at f = 0.4, R = 2, omega = 1 (Appendix Q).

1. The amplitudes F at which the locked motions with one crossing per half period appear, lose their stability and end.
2. The periodic motions of Table 27: states, multipliers, determinants and numbers of events.
3. The basins of the three attractors at F = 3 on a grid of 398 x 440 states.
4. The aperiodic motion at F = 50: Lyapunov exponent and mean numbers of events.
Run:  python3 forcing.py"""

import math

import asym_closed as ac
import numpy as np
import vio
from grid import centers
from numba import njit, prange
from scipy.optimize import brentq

f, R = 0.4, 2.0
PI = math.pi


def P(F):
    return vio.params(F, 1.0, f, -R / 2, R / 2)


def point(F):
    """(beta, kappa) on the path"""
    return f / F, R / F


@njit(cache=True)
def tangent(p, x, v, skip, n):
    """largest Lyapunov exponent per period, and events per period, along n periods"""
    T = 2 * math.pi / p[1]
    D, c, log = np.eye(2), np.zeros(8), np.zeros((0, 4))
    a, b, s, ev, rests = 1.0, 0.3, 0.0, np.zeros(4), 0
    for k in range(skip + n):
        D[0, 0] = D[1, 1] = 1.0
        D[0, 1] = D[1, 0] = 0.0
        c[:] = 0.0
        c[6] = c[7] = 1e300
        x, v, _ = vio.core(p, 0.0, x, v, T, D, c, log)
        a, b = D[0, 0] * a + D[0, 1] * b, D[1, 0] * a + D[1, 1] * b
        r = math.hypot(a, b)
        if r == 0.0:
            a, b, r = 1.0, 0.3, 1e-300
        else:
            a, b = a / r, b / r
        if k >= skip:
            s += math.log(r)
            ev += c[:4]
            rests += c[3] > 0
    return s / n, ev / n, rests / n


@njit(cache=True, parallel=True)
def basins(p, xs, vs, A, n):
    """index of the attractor whose state is closest after n periods, and whether the first period is zero-free for ever"""
    T = 2 * math.pi / p[1]
    out, free = np.empty((len(vs), len(xs)), np.int8), np.zeros((len(vs), len(xs)), np.int8)
    for i in prange(len(vs)):
        D, c, log = np.zeros((2, 2)), np.zeros(8), np.zeros((0, 4))
        for j in range(len(xs)):
            x, v = xs[j], vs[i]
            c[:] = 0.0
            c[6] = c[7] = 1e300
            for _ in range(n):
                x, v, _ = vio.core(p, 0.0, x, v, T, D, c, log)
            d = np.hypot(A[:, 0] - x, A[:, 1] - v)
            m = d.argmin()
            out[i, j] = m if d[m] < 1e-3 else -1
            free[i, j] = c[6] > 1e299
    return out, free


def main():
    print("1. fold at F = %.6f" % (PI * f / 2))
    pf = brentq(lambda F: ac.kappa_pf(point(F)[0]) - point(F)[1], 0.63, 1.0, xtol=1e-12)
    end = brentq(lambda F: ac.smallest_speed(point(F)[0], ac.rho_of(*point(F))), pf + 1e-6, 1.2, xtol=1e-12)
    b, k = point(end)
    print(
        "   pitchfork at F = %.6f, end of the pair at F = %.6f with the trace %.4f"
        % (pf, end, ac.trace(b, ac.rho_of(b, k)))
    )
    print(
        "   end of S2 at F = %.6f, end of S1 at F = %.6f"
        % (
            math.sqrt(1 + (PI * f / 2) ** 2),
            brentq(lambda F: ac.kappa_1(point(F)[0]) - point(F)[1], 1.0, 2.5, xtol=1e-12),
        )
    )
    F = 3.0
    ph = math.asin(3 * PI * f / (2 * F))
    W = (R + 2 * F * math.cos(ph)) / (3 * PI)
    th = np.linspace(0, 3 * PI, 200001)
    print(
        "   F = 3, subharmonic motion k = 3: speed %.3f, needed %.2f"
        % (W, (F * (np.sin(ph + th) - math.sin(ph)) + f * th).max())
    )
    print("2.   F    state at t = 0             multipliers                 determinant  impacts  reversals")
    starts = (
        (1.5, (0.627567, -0.118384)),
        (3.0, (0.406442, -0.670759)),
        (3.0, (0.199179, -1.400233)),
        (4.5, (0.215619, -0.829305)),
        (6.0, (0.026747, -0.481606)),
        (12.0, (0.474484, -0.910229)),
        (12.0, (0.786177, -1.021618)),
    )
    for F, z in starts:
        p = P(F)
        z = vio.newton(p, z)
        y, D, n = vio.flow(p, 0.0, z, 2 * PI)
        m = np.linalg.eigvals(D)
        assert abs(y - z).max() < 1e-11
        print(
            "   %5.1f  (%.6f, %.6f)   %s   %.6f   %d+%d   %d"
            % (
                F,
                *z,
                "  ".join("%.6f" % q.real if abs(q.imag) < 1e-12 else "%.6f%+.6fi" % (q.real, q.imag) for q in m),
                np.linalg.det(D),
                n[0],
                n[1],
                n[2],
            )
        )
    p = P(3.0)
    z = np.array([0.5, 0.0])
    foc = vio.newton(p, (0.406442, -0.670759))
    pair = vio.strobe(p, (0.99348, 0.342954), 60)
    other = vio.half(p, pair)[0]
    _, D, n = vio.flow(p, 0.0, pair, 2 * PI)
    print(
        "   F = 3, pair with a rest: (%.6f, %.6f) and (%.6f, %.6f); multipliers %.6f and %.1e; %d impacts, %d reversals, %d rest"
        % (*pair, *other, D[0, 0] + D[1, 1], np.linalg.det(D), n[0] + n[1], n[2], n[3])
    )
    A = np.array([foc, pair, other])
    k, free = basins(p, centers(-1, 1, 398), centers(-6.6, 6.6, 440), A, 200)
    print(
        "3. F = 3, 398 x 440 states after 200 periods: focus %.1f, P %.1f, sigma(P) %.1f percent, none of them %.2f; states without velocity zero: %d"
        % (*(100 * (k == i).mean() for i in range(3)), 100 * (k == -1).mean(), free.sum())
    )
    p = P(50.0)
    q = [tangent(p, x, 0.0, 1000, 20_000) for x in (0.0, 0.1, -0.2, 0.3, -0.4, 0.5, 0.6, -0.7)]
    lam = np.array([a[0] for a in q])
    ev = np.mean([a[1] for a in q], axis=0)
    print(
        "4. F = 50, eight orbits of 20,000 periods: Lyapunov exponent %.3f per period, standard deviation %.3f; per period %.1f impacts, %.1f reversals; a rest in one period of %.0f"
        % (lam.mean(), lam.std(ddof=1), ev[0] + ev[1], ev[2], 1 / np.mean([a[2] for a in q]))
    )
    assert np.isfinite(z).all()


if __name__ == "__main__":
    main()
