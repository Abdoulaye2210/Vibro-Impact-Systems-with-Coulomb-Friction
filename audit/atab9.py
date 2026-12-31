"""Table 24, search by refinement: all points of W^u(S1) in one fundamental domain, on the side epsilon, whose orbit lies on W^s(S1) inside the box B
after exactly n = j_r - j_0 periods.  Intervals of the starting parameter whose images can pass through the box are cut again and again.
"""

import numpy as np, aud as A, orb as O, time

T9 = [
    (0.36, 2.2, -1, 10, 26, 0.0019),
    (0.38, 2.0, -1, 8, 20, 0.0018),
    (0.38, 2.1, 1, 10, 24, 0.0016),
    (0.38, 2.2, 1, 13, 31, 0.0025),
    (0.39, 2.0, -1, 9, 22, 0.0018),
    (0.39, 2.1, -1, 11, 26, 0.0019),
    (0.40, 2.0, -1, 9, 22, 0.0018),
    (0.41, 2.0, -1, 9, 24, 0.0021),
    (0.42, 2.0, 1, 10, 25, 0.0026),
    (0.44, 1.8, 1, 8, 20, 0.0019),
    (0.44, 2.0, -1, 14, 33, 0.0028),
]
rho = 1e-3
t0 = time.time()
ROWS = globals().get("ROWS", range(len(T9)))
DN = globals().get("DN", (0,))


def setup(b, k):
    p = A.par(b, k)
    S = A.fixed(p, O.state(b, k, O.sym(b, k, 1)))[0]
    l, V = [q.real for q in np.linalg.eig(A.tangent(p, S))]
    i = int(np.argmax(np.abs(l)))
    eu = V[:, i] * np.sign(V[0, i])
    es = V[:, 1 - i] * np.sign(V[0, 1 - i])
    return p, S, l[i], eu, es, np.linalg.inv(np.c_[eu, es])


def crossings(p, S, lu, eu, M, ep, n, N0=400001, cap=60000):
    q = 0
    s = 1.0
    while rho * s > 1e-5:
        s /= lu
        q += 1  # start 1e-5 from S1: closer starts lose digits, and W^u is straight there up to 1e-10

    def fly(a):
        o, f = A.lock_many(p, S + (a * s)[:, None] * eu, q + n)
        w = (o - S) @ M.T
        w[f != 0] = np.nan
        return w

    a = np.linspace(1 / lu, 1.0, N0) * ep * rho
    lo, hi = a[:-1], a[1:]
    w = fly(a)
    wl, wh = w[:-1], w[1:]
    for lev in range(20):
        ok = np.isfinite(wl).all(1) & np.isfinite(wh).all(1)
        lo, hi, wl, wh = lo[ok], hi[ok], wl[ok], wh[ok]
        d = wh - wl
        L = np.hypot(*d.T)
        t = np.clip(-(wl * d).sum(1) / np.maximum(L**2, 1e-300), 0, 1)
        r = np.hypot(*(wl + t[:, None] * d).T)
        keep = np.where(
            np.where(
                L > rho,
                r < rho + 0.6 * L,
                (wl[:, 0] * wh[:, 0] <= 0) & (np.minimum(np.abs(wl[:, 1]), np.abs(wh[:, 1])) < 1.1 * rho),
            )
        )[0]
        if len(keep) > cap:
            keep = keep[np.argsort(r[keep] / np.maximum(L[keep], 1e-12))[:cap]]
        if len(keep) == 0:
            return s, q, []
        lo, hi, L = lo[keep], hi[keep], L[keep]
        if L.max() < 1e-6:
            break
        m = 9
        g = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, m)[None]
        w = fly(g.ravel()).reshape(len(lo), m, 2)
        lo, hi, wl, wh = g[:, :-1].ravel(), g[:, 1:].ravel(), w[:, :-1].reshape(-1, 2), w[:, 1:].reshape(-1, 2)
    out = []
    for x, y in zip(lo, hi):
        c = 0.5 * (x + y)
        v = fly(np.array([c]))[0]
        if (
            np.isfinite(v).all()
            and abs(v[1]) <= rho * 1.0001
            and abs(v[0]) < 1e-6
            and not any(abs(c - u[0]) < 1e-9 * rho + 2 * abs(y - x) for u in out)
        ):
            out.append((c, v[1], v[0]))
    return s, q, out


for i in ROWS:
    b, k, ep, j0, jr, gam = T9[i]
    p, S, lu, eu, es, M = setup(b, k)
    for dn in DN:
        n = jr - j0 + dn
        s, q, out = crossings(p, S, lu, eu, M, ep, n)
        txt = []
        for a, st, un in out:
            z = S + a * s * eu
            o = z
            t = eu.copy()
            imp = set()
            for m in range(q + n):
                t = A.tangent(p, o) @ t
                t /= np.hypot(*t)
                if m >= q:
                    E = A.events(p, o, A.T)
                    imp.add(tuple(int(e) for e in E[:-1, 1]))
                o = A.Phi(p, o)
            c = M @ t
            txt.append(
                "start %+.3f rho, stable coordinate %+.3f rho, slope %.5f, events %s"
                % (a / rho, st / rho, abs(c[1] / c[0]), sorted(imp))
            )
        print(
            "(%.2f, %.1f), multiplier %.6f, side %+d, %d periods: %d homoclinic points; certified slope %.4f; %s; %.0f s"
            % (b, k, lu, ep, n, len(out), gam, " | ".join(txt[:8]), time.time() - t0),
            flush=True,
        )
