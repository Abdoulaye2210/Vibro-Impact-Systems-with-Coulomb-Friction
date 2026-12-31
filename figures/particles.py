"""Several particles between elastic walls: every particle has the acceleration cos t - b sgn(v) (scaled units), neighbors collide elastically.  The flights are given in closed form; the next event is
looked for on a fine grid of times and then found by bisection."""

import numpy as np

T = 2 * np.pi


def pos(x, v, s, t, tau, b):
    return x + (v - np.sin(t)) * tau + np.cos(t) - np.cos(t + tau) - b * s * tau * tau / 2


def vel(v, s, t, tau, b):
    return v + np.sin(t + tau) - np.sin(t) - b * s * tau


def simulate(x, v, m, b, k, t1, t0=0.0, dt=0.004, maxev=2000):
    """events: (time, kind, particle, position, velocities before and after); kind 1 impact on the right wall, 2 on the left wall, 3 reversal, 4 rest, 5 release, 6 collision of particle and particle + 1"""
    x, v, m = np.array(x, float), np.array(v, float), np.asarray(m, float)
    n = len(x)
    r = k / 2
    t = t0
    s = np.sign(v).astype(int)
    ev = []
    seg = []

    def settle(i, t):
        """direction of the particle i whose velocity has just vanished at the time t"""
        c = np.cos(t)
        return 0 if abs(c) <= b else int(np.sign(c))

    for i in range(n):
        if s[i] == 0:
            s[i] = settle(i, t)
    while t < t1 - 1e-13 and len(ev) < maxev:
        H = t1 - t
        tau = np.arange(0, H + dt, dt)
        tau[-1] = H if tau[-1] > H else tau[-1]
        best = (H, None)
        for lo in range(0, len(tau) - 1, 64):  # pieces of the grid of times, one after the other
            g = tau[lo : lo + 65]
            P = np.where(s[:, None] == 0, x[:, None], pos(x[:, None], v[:, None], s[:, None], t, g, b))
            V = np.where(s[:, None] == 0, 0.0, vel(v[:, None], s[:, None], t, g, b))
            C = []
            F = [
                ("zero", i, lambda q, i=i: s[i] * vel(v[i], s[i], t, q, b), s[i] * V[i]) for i in range(n) if s[i]
            ] + [
                ("wall", n - 1, lambda q: r - at(n - 1, q), r - P[-1]),
                ("wall", 0, lambda q: at(0, q) + r, P[0] + r),
            ]
            F += [("pair", i, lambda q, i=i: at(i + 1, q) - at(i, q), P[i + 1] - P[i]) for i in range(n - 1)] + [
                ("free", i, lambda q: b - abs(np.cos(t + q)), b - np.abs(np.cos(t + g)))
                for i in range(n)
                if s[i] == 0
            ]

            def at(i, q):
                return x[i] if s[i] == 0 else pos(x[i], v[i], s[i], t, q, b)

            for kind, i, f, y in F:
                pos_ = y > 1e-11
                j = np.flatnonzero(pos_[:-1] & (y[1:] <= 0))
                if not len(j) and lo == 0 and y[0] <= 1e-11 and len(y) > 1 and y[1] < -1e-11:
                    C.append((g[0], kind, i))
                    continue
                if not len(j):
                    continue
                a, c = g[j[0]], g[j[0] + 1]
                for _ in range(60):
                    q = 0.5 * (a + c)
                    if f(q) > 0:
                        a = q
                    else:
                        c = q
                C.append((c, kind, i))
            if C:
                best = min(C, key=lambda q: q[0])
                break
        tau_ = best[0]
        seg.append((t, t + tau_, x.copy(), v.copy(), s.copy()))
        x = np.array([x[i] if s[i] == 0 else pos(x[i], v[i], s[i], t, tau_, b) for i in range(n)])
        v = np.array([0.0 if s[i] == 0 else vel(v[i], s[i], t, tau_, b) for i in range(n)])
        t = t + tau_
        if best[1] is None:
            break
        kind, i = best[1:]
        if kind == "zero":
            v[i] = 0.0
            s[i] = settle(i, t)
            ev.append((t, 4 if s[i] == 0 else 3, i, x[i], 0, 0, 0, 0))
        elif kind == "free":
            for j in range(n):
                if s[j] == 0:
                    s[j] = int(np.sign(np.cos(t)))
                    ev.append((t, 5, j, x[j], 0, 0, 0, 0))
        elif kind == "wall":
            u = v[i]
            v[i] = -u
            s[i] = int(np.sign(v[i])) or settle(i, t)
            x[i] = r if i == n - 1 and u > 0 else -r
            ev.append((t, 1 if u > 0 else 2, i, x[i], u, 0, v[i], 0))
        else:
            a, c, M = v[i], v[i + 1], m[i] + m[i + 1]
            v[i], v[i + 1] = ((m[i] - m[i + 1]) * a + 2 * m[i + 1] * c) / M, (
                2 * m[i] * a + (m[i + 1] - m[i]) * c
            ) / M
            z = 0.5 * (x[i] + x[i + 1])
            x[i] = x[i + 1] = z
            ev.append((t, 6, i, z, a, c, v[i], v[i + 1]))
            for j in (i, i + 1):
                s[j] = int(np.sign(v[j])) if abs(v[j]) > 1e-14 else settle(j, t)
    return seg, ev, x, v


def lines(seg, b, n=60):
    """times and positions of all particles along the motion"""
    A, B, C = [], [], []
    for t, t2, x, v, s in seg:
        g = np.linspace(0, t2 - t, max(3, int(n * (t2 - t)) + 2))
        A.append(t + g)
        B.append(np.where(s[:, None] == 0, x[:, None], pos(x[:, None], v[:, None], s[:, None], t, g, b)))
        C.append(np.where(s[:, None] == 0, 0.0, vel(v[:, None], s[:, None], t, g, b)))
    return np.concatenate(A), np.concatenate(B, 1), np.concatenate(C, 1)
