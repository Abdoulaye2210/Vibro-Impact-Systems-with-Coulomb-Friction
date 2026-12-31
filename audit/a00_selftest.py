"""Tests of the audit integrator against a general solver of differential equations (scipy, DOP853) that knows nothing of the closed form."""

import numpy as np, aud as A
from scipy.integrate import solve_ivp


def ode(p, z, tend):
    """event driven with DOP853; returns the events (time, kind) and the final state"""
    t, x, v = 0.0, *z
    ev = []
    c = lambda t: p.F * np.cos(p.w * t)
    mode = 1 if v > 0 else -1
    while t < tend - 1e-13:
        if mode == 0:
            g = lambda q: abs(c(q)) - p.f
            q = np.linspace(t, tend, 4001)
            G = np.array([g(u) for u in q])
            i = np.where(G[1:] > 1e-9)[0]
            if len(i) == 0:
                t = tend
                break
            lo, hi = q[i[0]], q[i[0] + 1]
            for _ in range(80):
                m = (lo + hi) / 2
                if g(m) > 0:
                    hi = m
                else:
                    lo = m
            t = hi
            mode = 1 if c(t) > 0 else -1
            v = 0.0
            ev.append((t, 6))
            h = 1e-4
            a1 = -p.F * p.w * np.sin(p.w * t)
            a2 = -p.F * p.w**2 * np.cos(p.w * t)  # Taylor step away from the release, where the acceleration is zero
            if t + h >= tend:
                t = tend
                break
            x += a1 * h**3 / 6 + a2 * h**4 / 24 - a1 * p.w**2 * h**5 / 120
            v = a1 * h**2 / 2 + a2 * h**3 / 6 - a1 * p.w**2 * h**4 / 24
            t += h
            continue
        s = mode
        rhs = lambda t, y: [y[1], c(t) - s * p.f]
        e1 = lambda t, y: (p.r - y[0]) if s > 0 else (y[0] - p.l)
        e1.terminal = True
        e1.direction = -1
        e2 = lambda t, y: s * y[1] + (1e-14 if t < t0 + 1e-6 else 0)
        e2.terminal = True
        e2.direction = -1
        t0 = t
        r = solve_ivp(rhs, (t, tend), [x, v], method="DOP853", rtol=1e-12, atol=1e-14, events=[e1, e2], max_step=0.05)
        t = r.t[-1]
        x, v = r.y[:, -1]
        if r.status == 0:
            break
        if len(r.t_events[0]):
            ev.append((t, 1 if s > 0 else 2))
            x = p.r if s > 0 else p.l
            v = -p.er * v
            mode = -s
        else:
            v = 0.0
            if abs(c(t)) > p.f:
                mode = 1 if c(t) > 0 else -1
                ev.append((t, 3))
            else:
                mode = 0
                ev.append((t, 4))
        if len(ev) > 300:
            return None
    return ev, (x, v)


rng = np.random.default_rng(7)
W = 0
n = 0
bad = 0
sk = 0
for b, k in ((0.4, 2.0), (0.3, 10.0), (0.4 / 3, 2 / 3.0), (0.7, 1.5)):
    p = A.par(b, k)
    for i in range(45):
        z = np.array([rng.uniform(-0.49 * k, 0.49 * k), rng.uniform(-3, 3)])
        E = A.events(p, z, 2 * A.T)
        if (E[:, 1] == 5).any():
            sk += 1
            continue  # a chatter: infinitely many impacts, tested separately
        r = ode(p, z, 2 * A.T)
        if r is None:
            sk += 1
            continue
        e, y = r
        a = [(t, int(q)) for t, q in E[:, :2] if q != 0]
        if len(a) != len(e) or any(x[1] != w[1] for x, w in zip(a, e)):
            bad += 1
            print("different events", b, k, z, len(a), len(e))
            continue
        n += 1
        W = max(W, max([abs(x[0] - w[0]) for x, w in zip(a, e)] + [0]), abs(E[-1, 2] - y[0]), abs(E[-1, 3] - y[1]))
print(
    "motions compared",
    n,
    " with a chatter, left out",
    sk,
    " different events",
    bad,
    " largest difference of a time or a state %.1e" % W,
)
# chatter: ratio of successive impact speeds against the limit sqrt((c-f)/(c+f)) at the accumulation time
p = A.par(0.4, 2.0)
E = A.events(p, (0.95, 0.30), 2 * A.T, t0=-1.1)
i = np.where(E[:, 1] == 5)[0][0]
w = np.abs(E[(E[:, 1] == 1) & (E[:, 0] <= E[i, 0])][:, 3])
w = w[w > 1e-7]
c = np.cos(E[i, 0])
print(
    "chatter: accumulation time %.6f, c = %.4f, last ratios" % (E[i, 0], c),
    (w[1:] / w[:-1])[-4:],
    "limit",
    np.sqrt((c - 0.4) / (c + 0.4)),
)
