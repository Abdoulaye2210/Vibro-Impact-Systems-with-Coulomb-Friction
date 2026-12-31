"""Table 1: the matrices of the events from differences of the flow around one event, 40 digits.
Table 22 and the theorem on the two curves: the invariant curve with the given rotation number from orbits of the audit integrator.
"""

import numpy as np, mpmath as mp, aud as A, orb as O

mp.mp.dps = 40
rng = np.random.default_rng(5)
T = 2 * np.pi


def fl(x, v, t0, t1, s, F, w, f):
    tau = t1 - t0
    return (
        x
        + v * tau
        + F / w**2 * (mp.cos(w * t0) - mp.cos(w * t1))
        - F / w * mp.sin(w * t0) * tau
        - s * f * tau**2 / 2,
        v + F / w * (mp.sin(w * t1) - mp.sin(w * t0)) - s * f * tau,
    )


def through(x, v, t0, ts, t1, s, F, w, f, kind, wall, er):
    if kind == "impact":
        tt = mp.findroot(lambda t: fl(x, v, t0, t, s, F, w, f)[0] - wall, ts)
        X, V = fl(x, v, t0, tt, s, F, w, f)
        V = -er * V
        return fl(X, V, tt, t1, -s, F, w, f)
    tt = mp.findroot(lambda t: fl(x, v, t0, t, s, F, w, f)[1], ts)
    X, V = fl(x, v, t0, tt, s, F, w, f)
    return fl(X, mp.mpf(0), tt, t1, -s, F, w, f)


worst = {}
for trial in range(60):
    F, w, f = [mp.mpf(float(q)) for q in (rng.uniform(0.5, 3), rng.uniform(0.5, 2), 0)]
    f = F * mp.mpf(float(rng.uniform(0.05, 0.6)))
    er = mp.mpf(float(rng.uniform(0.3, 1))) if trial % 2 else mp.mpf(1)
    ts = mp.mpf(float(rng.uniform(0, 6.28))) / w
    d = mp.mpf(".02")
    M = mp.matrix([[1, d], [0, 1]])
    Mi = M**-1
    kind = "impact" if trial % 4 < 2 or abs(F * mp.cos(w * ts)) < f * mp.mpf("1.1") else "reversal"
    c = F * mp.cos(w * ts)
    if kind == "impact":
        s = 1 if rng.random() < 0.5 else -1
        vm = s * mp.mpf(float(rng.uniform(0.3, 3)))
        wall = mp.mpf(s)
    else:
        s = -1 if c > 0 else 1
        vm = mp.mpf(0)
        wall = mp.mpf(0)
    x0, v0 = fl(wall, vm, ts, ts - d, s, F, w, f)
    h = mp.mpf(10) ** -14
    cols = []
    for e in ((h, 0), (0, h)):
        p = through(x0 + e[0], v0 + e[1], ts - d, ts, ts + d, s, F, w, f, kind, wall, er)
        q = through(x0 - e[0], v0 - e[1], ts - d, ts, ts + d, s, F, w, f, kind, wall, er)
        cols.append([(p[0] - q[0]) / (2 * h), (p[1] - q[1]) / (2 * h)])
    S = Mi * mp.matrix([[cols[0][0], cols[1][0]], [cols[0][1], cols[1][1]]]) * Mi
    if kind == "impact":
        gam = ((1 + er) * c + (1 - er) * f * mp.sign(vm)) / vm
        E = mp.matrix([[-er, 0], [gam, -er]])
        det = er**2
        name = "impact, elastic" if er == 1 else "impact with restitution"
    else:
        E = mp.matrix([[1, 0], [0, (abs(c) - f) / (abs(c) + f)]])
        det = (abs(c) - f) / (abs(c) + f)
        name = "reversal"
    r = max(abs(S[i, j] - E[i, j]) for i in (0, 1) for j in (0, 1))
    r = max(r, abs(mp.det(S) - det))
    a = worst.setdefault(name, [0, 0])
    a[0] += 1
    a[1] = max(a[1], r)
print("Table 1: largest difference between the matrix from the flow and the entry of the table")
[print("   %-26s %2d random events, %s" % (k, v[0], mp.nstr(v[1], 3))) for k, v in worst.items()]
p = A.par(0.4, 2.0)
z = rng.uniform([-1, -2.2], [1, 2.2], (20000, 2))
g, D = A.regime_many(p, z)
for r, nm in ((2, "(c), a rest"), (3, "(d), completed chatter")):
    s = []
    for q in z[g == r][:60]:
        J = np.column_stack(
            [(A.Phi(p, q + e) - A.Phi(p, q - e)) / 2e-6 for e in (np.array([1e-6, 0]), np.array([0, 1e-6]))]
        )
        s.append(np.linalg.svd(J, compute_uv=False))
    s = np.array(s)
    print(
        "   regime %s: %d states, singular values of the derivative of the stroboscopic map: largest up to %.2e, median of the smallest %.1e, largest of the smallest %.1e"
        % (nm, len(s), s[:, 0].max(), np.median(s[:, 1]), s[:, 1].max())
    )
pi_ = np.pi


def wba(x):
    n = len(x)
    t = np.arange(1, n + 1) / (n + 1.0)
    w = np.exp(-1 / (t * (1 - t)))
    w /= w.sum()
    return w


def curve(b, k, y, step, om, lo, hi, N):
    """the invariant curve with rotation number om: start (phi0+d, E0) on the horizontal through the fixed point"""
    p = A.par(b, k)
    c = np.array([y[0], y[1] ** 2 / 2])

    def orb(d, n):
        o = A.wall_orbit(p, c[0] + d, y[1], n * step)
        o = np.vstack([[c[0] + d, y[1]], o])
        q = np.c_[o[:, 0], o[:, 1] ** 2 / 2][::step]
        return q

    def rot(d, n):
        q = orb(d, n) - c
        a = np.arctan2(q[:, 1], q[:, 0])
        da = np.diff(a)
        da = (da + pi_) % (2 * pi_) - pi_
        r = float((wba(da) * da).sum() / (2 * pi_))
        return abs(r) if abs(r) < 0.5 else r

    f = lambda d: rot(d, N) - om
    a, b_ = lo, hi
    fa, fb = f(a), f(b_)
    print("      rotation numbers at the ends of the bracket %.8f %.8f, wanted %.10f" % (fa + om, fb + om, om))
    assert fa * fb < 0
    from scipy.optimize import brentq

    d = brentq(f, a, b_, xtol=1e-15)
    q = orb(d, N)
    n = np.arange(len(q))
    w = wba(q[:, 0])
    s = np.sign(1)
    best = None
    for sg in (1, -1):
        K = np.arange(-160, 161) if step == 1 else np.arange(-600, 601)
        th = np.exp(-2j * pi_ * sg * np.mod(n * om, 1.0))
        zc = (q[:, 0] - c[0]) + 1j * (q[:, 1] - c[1])
        C = np.array([(w * zc * th**kk).sum() for kk in K])
        ar = pi_ * (K * np.abs(C) ** 2).sum()
        best = (ar, C) if best is None or abs(ar) > abs(best[0]) else best
    return d, best[0], np.abs(best[1][0]) + np.abs(best[1][-1]), q


def speeds(b, k, q, flights):
    m = 9.0
    for a, E in q:
        t, W, s = a, np.sqrt(2 * E), -1
        for _ in range(flights):
            # one flight on the reduced wall: speed W + s(sin tau - sin t) - b(tau - t); the flight ends when the path is k
            tau = t + np.linspace(0, 9, 9001)
            u = W + s * (np.sin(tau) - np.sin(t)) - b * (tau - t)
            X = W * (tau - t) + s * (np.cos(t) - np.cos(tau) - np.sin(t) * (tau - t)) - b * (tau - t) ** 2 / 2
            i = int(np.argmax(X >= k))
            m = min(m, u[: i + 1].min())
            fr = (k - X[i - 1]) / (X[i] - X[i - 1])
            t = tau[i - 1] + fr * (tau[i] - tau[i - 1])
            W = u[i - 1] + fr * (u[i] - u[i - 1])
            s = -s
    return m


print("Table 22 and the two curves")
g5 = (np.sqrt(5) - 1) / 2
om1 = 1 / (4 + 1 / (1 + 1 / (10 + g5)))
y = O.sym(0.3, 10.0, 1)
print("   [0;4,1,10,1,1,...] = %.12f" % om1)
d, a, tail, q = curve(0.3, 10.0, y, 1, om1, 0.02, 1.05, 20000)
print(
    "   S1, (0.3, 10): curve through (phi0 + %.10f, E0), area %.11f (theorem 3.07936277282 +- 3e-12), size of the last coefficients %.0e, smallest speed %.4f (table: at least 2.161)"
    % (d, a, tail, speeds(0.3, 10.0, q[:400], 2))
)
E = A.events(p, A.fixed(p, (0.10028, 0.541943))[0], T)
y, _ = O.solve(0.4, 2.0, [E[0, 0], abs(E[0, 3]), E[1, 0], abs(E[1, 3])])
omA = (5 - np.sqrt(5)) / 10
print("   (5 - sqrt 5)/10 = %.12f" % omA)
c_ = y[0]
lo = hi = None
for dd in np.arange(0.03, 0.4, 0.0005):
    o = A.wall_orbit(p, y[0] + dd, y[1], 8000)
    o = np.vstack([[y[0] + dd, y[1]], o])
    if len(o) < 8000:
        break
    qq = np.c_[o[:, 0] - y[0], o[:, 1] ** 2 / 2 - y[1] ** 2 / 2][::2]
    an = np.arctan2(qq[:, 1], qq[:, 0])
    da = (np.diff(an) + pi_) % (2 * pi_) - pi_
    r = abs((wba(da) * da).sum() / (2 * pi_))
    if r > omA:
        lo = dd
    else:
        hi = dd
        break
print("      bracket", lo, hi)
d, a, tail, q = curve(0.4, 2.0, y, 2, omA, lo, hi, 40000)
print(
    "   A, (0.4, 2): curve through (phi0 + %.10f, E0), area %.14f (theorem 0.00424121409681 +- 4e-15), size of the last coefficients %.0e, smallest speed %.5f (table: at least 0.0602)"
    % (d, a, tail, speeds(0.4, 2.0, q[:400], 2))
)
