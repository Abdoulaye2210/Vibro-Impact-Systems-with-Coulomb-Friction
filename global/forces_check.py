"""Numerical tests of the theorems on other forces and on static friction.

1. Antisymmetric force c(t) = cos t + (1/2) cos 3t: closed formulas for the
   symmetric motions and for the trace of the half-period map.
2. Force without symmetry c(t) = cos t + 0.8 cos(2t + 0.4): phases and traces
   of the locked motions (n, k) = (2, 1), (1, 1), (1, 3) for two wide gaps,
   compared with the limits for R -> infinity.
3. Force (1 + xi) cos t that depends on the relative position xi: motions with
   one round trip in two periods.
4. Survivors after 400 flights in a wide gap for the force of item 1, below
   and above the largest friction of a locked motion.
5. Static friction: the function e-hat of the distances from the wall, its
   largest value of d + e-hat(d) and its jumps.

Units: amplitude and frequency of the force equal to one, T = 2 pi.
These are floating-point tests. Nothing in a proof depends on them.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve

T = 2 * np.pi


def section(text):
    print("\n" + text)


# ------------------------------------------------------------------ 1
def P(t):
    return np.sin(t) + np.sin(3 * t) / 6


def Q(t):
    return -np.cos(t) - np.cos(3 * t) / 18


def c(t):
    return np.cos(t) + 0.5 * np.cos(3 * t)


def half_map(t, W, f, R):
    def pos(s):
        return W * s - (Q(t + s) - Q(t) - P(t) * s) - f * s * s / 2 - R

    grid = np.linspace(1e-6, 20, 4001)
    i = np.argmax(np.array([pos(x) for x in grid]) > 0)
    s = brentq(pos, grid[i - 1], grid[i], xtol=1e-15)
    return t + s - np.pi, W - P(t + s) + P(t) - f * s


def antisymmetric():
    section("1. antisymmetric force cos t + cos(3t)/2, f = 0.3, R = 6")
    f, R, h = 0.3, 6.0, 1e-5
    roots = (
        brentq(lambda t: P(t) - f * T / 4, 0, np.pi / 3),
        brentq(lambda t: P(t) - f * T / 4, 2 * np.pi / 3, np.pi),
    )
    for t0 in roots:
        W = 2 / T * (R + Q(t0 + np.pi) - Q(t0) - np.pi * P(t0) + f * T * T / 8)
        r = half_map(t0, W, f, R)
        a = (half_map(t0 + h, W, f, R)[0] - half_map(t0 - h, W, f, R)[0]) / (2 * h)
        d = (half_map(t0, W + h, f, R)[1] - half_map(t0, W - h, f, R)[1]) / (2 * h)
        print(
            f"  t0 {t0:.8f}  W {W:.8f}  defect {abs(r[0]-t0)+abs(r[1]-W):.1e}"
            f"  trace {a+d:.6f}  formula {2 - T*c(t0)/W:.6f}"
        )
    print(f"  largest friction {np.sqrt(3)/np.pi:.6f}, mean of |c| " f"{(6*np.sqrt(3)-5)/(3*np.pi):.6f}")


# ------------------------------------------------------------------ 2
A2, D2 = 0.8, 0.4


def P2(t):
    return np.sin(t) + A2 / 2 * np.sin(2 * t + D2)


def Q2(t):
    return -np.cos(t) - A2 / 4 * np.cos(2 * t + D2)


def c2(t):
    return np.cos(t) + A2 * np.cos(2 * t + D2)


def flight2(t, W, sg, f, R):
    s = R / W
    for _ in range(50):
        u = W + sg * (P2(t + s) - P2(t)) - f * s
        x = W * s + sg * (Q2(t + s) - Q2(t) - P2(t) * s) - f * s * s / 2 - R
        s -= x / u
        if abs(x / u) < 1e-15 * s:
            break
    return t + s, W + sg * (P2(t + s) - P2(t)) - f * s


def round_trips(z, n, k, f, R):
    t, W = z
    for i in range(2 * n):
        t, W = flight2(t, W, -1 if i % 2 == 0 else 1, f, R)
    return np.array([t - k * T, W])


def G(n, x):
    return 2 / T * sum(P2(x + j * T / n) - P2(x + (2 * j + 1) * T / (2 * n)) for j in range(n))


def dG(n, x):
    return 2 / T * sum(c2(x + j * T / n) - c2(x + (2 * j + 1) * T / (2 * n)) for j in range(n))


def general():
    section("2. force cos t + 0.8 cos(2t + 0.4)")
    for n, k, f in ((2, 1, 0.3), (1, 1, 0.3), (1, 3, 0.1)):
        grid = np.linspace(0, T / n, 721)
        g = G(n, grid) - k * f
        for i in np.where(g[:-1] * g[1:] < 0)[0]:
            th = brentq(lambda x: G(n, x) - k * f, grid[i], grid[i + 1])
            for R in (400.0, 6400.0):
                z = fsolve(lambda z: round_trips(z, n, k, f, R) - z, (th, 2 * n * R / (k * T)), xtol=1e-13)
                h, hw = 1e-4, 1e-4 * np.sqrt(R)
                a = (round_trips(z + [h, 0], n, k, f, R)[0] - round_trips(z - [h, 0], n, k, f, R)[0]) / (2 * h)
                d = (round_trips(z + [0, hw], n, k, f, R)[1] - round_trips(z - [0, hw], n, k, f, R)[1]) / (2 * hw)
                print(
                    f"  n {n} k {k} f {f} R {R:6.0f}: phase {z[0]:.5f} (limit {th:.5f}), "
                    f"R(2 - trace) {R*(2-a-d):9.3f} (limit {(k*T)**2/(2*n)*T*dG(n, th):9.3f})"
                )


# ------------------------------------------------------------------ 3
def flight3(t, w, sg, f, b, R):
    def rhs(s, y):
        return [y[1], ((1 + b * y[0]) * np.cos(t + s) - sg * f) / R]

    def wall(s, y):
        if s < 0.3:
            return -float(sg)
        return y[0] if sg < 0 else y[0] - 1.0

    wall.terminal = True
    so = solve_ivp(
        rhs,
        (0, 30),
        [1.0 if sg < 0 else 0.0, sg * w],
        method="DOP853",
        rtol=1e-13,
        atol=1e-14,
        events=wall,
        max_step=1.0,
    )
    s, y = so.t[-1], so.y[:, -1]
    for _ in range(3):
        d = (y[0] - (0.0 if sg < 0 else 1.0)) / y[1]
        acc = rhs(s, y)[1]
        y = np.array([y[0] - d * y[1] + d * d / 2 * acc, y[1] - d * acc])
        s -= d
    return t + s, abs(y[1])


def position():
    section("3. force (1 + xi) cos t, one round trip in two periods, f = 0.05")
    b, f, m = 1.0, 0.05, 2

    def F(z, R):
        t, w = flight3(z[0], z[1], -1, f, b, R)
        t, w = flight3(t, w, 1, f, b, R)
        return np.array([t - m * T, w])

    th = np.arcsin(f * T / b)
    for R in (400.0, 6400.0):
        for t0 in (th, np.pi - th):
            z = fsolve(lambda z: (F(z, R) - z) * [1, R**0.5], (t0, 2 / (m * T)), xtol=1e-12)
            h, hw = 1e-3, 1e-3 / np.sqrt(R)
            a = (F(z + [h, 0], R)[0] - F(z - [h, 0], R)[0]) / (2 * h)
            d = (F(z + [0, hw], R)[1] - F(z - [0, hw], R)[1]) / (2 * hw)
            limit = (m * T) ** 2 / 2 * m * T * b / T * np.cos(t0)
            print(
                f"  R {R:6.0f}: phase {z[0]:.5f} (limit {t0:.5f}), R(2 - trace) "
                f"{R*(2-a-d):9.3f} (limit {limit:9.3f})"
            )


# ------------------------------------------------------------------ 4
def survivors(f, kappa, n_speed, n_phase, n_flight):
    count = 0
    for i in range(n_speed):
        for j in range(n_phase):
            W = kappa / np.pi * (0.6 + 0.8 * (i + 0.5) / n_speed)
            t = T * (j + 0.5) / n_phase
            alive = True
            for _ in range(n_flight):
                s = kappa / W
                for _ in range(30):
                    u = W - P(t + s) + P(t) - f * s
                    x = W * s - (Q(t + s) - Q(t)) + s * P(t) - 0.5 * f * s * s - kappa
                    if u <= 0:
                        break
                    s -= x / u
                    if abs(x / u) < 1e-13 * s:
                        break
                u = W - P(t + s) + P(t) - f * s
                if u <= 0:
                    alive = False
                    break
                t, W = t + s - np.pi, u
            count += alive
    return count


def wide_gap():
    section("4. states of 60 x 60 with 400 flights without a velocity zero, R = 400, force of item 1")
    for f in (0.50, 0.54, 0.549, 0.556, 0.565):
        print(f"  f = {f}: {survivors(f, 400.0, 60, 60, 400)}")


# ------------------------------------------------------------------ 5
def swing(be, bh):
    ah, S, a = np.arccos(bh), np.sqrt(1 - bh * bh), np.arccos(be)
    s = brentq(lambda s: np.sin(s) + S - be * (s + ah), a + 1e-9, np.pi - a)
    D = bh - np.cos(s) + (s + ah) * S - 0.5 * be * (s + ah) ** 2
    if s <= np.pi / 2:
        return D, D
    t = brentq(lambda t: 2 + S - np.sin(t) - be * (t + ah), np.pi / 2, np.pi - a)
    return D, bh + np.cos(t) + 2 * t - np.pi + (t + ah) * S - 0.5 * be * (t + ah) ** 2


def e_hat(d, be, bh):
    end = np.pi - np.arccos(bh)
    t, pos, v, s = -np.arccos(bh), 0.0, 0.0, 1
    for _ in range(300):

        def travelled(x):
            return v * (x - t) + s * (np.cos(t) - np.cos(x) - np.sin(t) * (x - t)) - be * (x - t) ** 2 / 2

        def speed(x):
            return v + s * (np.sin(x) - np.sin(t)) - be * (x - t)

        grid = np.linspace(t, end, 4001)
        u, X = speed(grid[1:]), travelled(grid[1:])
        zero = int(np.argmax(u <= 0)) if (u <= 0).any() else None
        wall = int(np.argmax(X >= d - pos)) if s > 0 and (X >= d - pos).any() else None
        if wall is not None and (zero is None or wall <= zero):
            lo = grid[wall] if travelled(grid[wall]) < d - pos else t
            if travelled(lo) >= d - pos:
                return 0.0
            t1 = brentq(lambda x: travelled(x) - (d - pos), lo, grid[wall + 1], xtol=1e-14)
            v, pos, t, s = speed(t1), d, t1, -1
            if v < 1e-9:
                return 0.0
            continue
        if zero is None:
            return d - pos - s * X[-1]
        lo = grid[zero] if zero > 0 else t + 1e-12
        t2 = brentq(speed, lo, grid[zero + 1]) if speed(lo) > 0 else grid[zero + 1]
        pos, t, v = pos + s * travelled(t2), t2, 0.0
        if abs(np.cos(t)) <= bh:
            return d - pos
        s = 1 if np.cos(t) > 0 else -1
    return d - pos


def static():
    section("5. static friction: swing, bound for the gap, function e-hat on 600 points")
    for be, bh in ((0.7, 0.7), (0.7, 0.85), (0.67, 0.8)):
        D, kg = swing(be, bh)
        d = np.linspace(1e-3, 1.2 * D, 600)
        e = np.array([e_hat(x, be, bh) for x in d])
        inside = d <= D
        jump = np.max(np.abs(np.diff(e)))
        print(
            f"  kinetic {be} static {bh}: D {D:.6f}, bound {kg:.6f}, largest d + e on the grid "
            f"{np.max((d+e)[inside]):.6f}, e < d: {bool((e < d).all())}, largest step of e {jump:.4f}"
        )
    for bh in (0.7, 0.85, 1 - 1e-9):
        print(f"  kinetic 0.7 static {bh:.2f}: D {swing(0.7, bh)[0]:.4f}")


if __name__ == "__main__":
    antisymmetric()
    general()
    position()
    wide_gap()
    static()
