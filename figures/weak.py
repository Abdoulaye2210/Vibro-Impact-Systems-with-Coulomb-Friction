"""Attracting motions without velocity zero at the reference point when the walls return the fraction e of the speed, and the states of a
grid that they attract.  Motions are followed with the reduced map from impact to impact (fast.c); at the right wall a motion of period
pT is an orbit of period p of the map P2 (two steps).  Unsettled motions are examined for a period, the periodic point is computed with
Newton's method and added to the list, until every motion of the grid is settled."""

from common import *
import theory as th, fast

b, k = 0.4, 2.0


def P2(e, z, p):
    o, n = fast.orbit(b, k, z[0], z[1], 2 * p, e)
    if n < 2 * p:
        return None
    q = o[-1].copy()
    q[0] -= T * np.round((q[0] - z[0]) / T)
    return q


def newton_p(e, z, p):
    z = np.array(z, float)
    for _ in range(50):
        f = P2(e, z, p)
        if f is None:
            return None
        J = np.empty((2, 2))
        for i in range(2):
            h = np.zeros(2)
            h[i] = 1e-7
            u, v = P2(e, z + h, p), P2(e, z - h, p)
            if u is None or v is None:
                return None
            J[:, i] = (u - v) / 2e-7
        d = np.linalg.solve(J - np.eye(2), f - z)
        z = z - d
        if np.abs(d).max() < 1e-13:
            break
    return z, np.abs(P2(e, z, p) - z).max(), J


def points(e, z, p):
    o, n = fast.orbit(b, k, z[0], z[1], 2 * p, e)
    return o[1::2]


def settle(e, xv, N, eps, log=print):
    """returns for every state: -1 velocity zero, or the number of the sink; and the list of sinks (period, points)"""
    pw = fast.first_departure(b, k, xv, e)
    ok = ~np.isnan(pw[:, 0])
    res = np.full(len(xv), -1)
    idx = np.where(ok)[0]
    pw = pw[ok]
    A, Ap = th.A(b, k), th.Ap(b, k)
    sinks = []
    for z in ((A[0], A[2]), (Ap[0], Ap[2])):
        z = np.array(z)
        for q in np.linspace(1, e, 6)[1:]:
            z, err, J = newton_p(q, z, 1)
        sinks.append((1, z[None, :], np.sort(np.abs(np.linalg.eigvals(J)))))
    rounds = 0
    while len(idx) and rounds < 12:
        att = np.vstack([s[1] for s in sinks])
        lab = np.concatenate([[i] * len(s[1]) for i, s in enumerate(sinks)])
        r, st, last = fast.sinks(b, k, e, pw, N, att, eps)
        res[idx[r == -1]] = -1
        res[idx[r >= 0]] = lab[r[r >= 0]]
        m = r == -2
        idx, pw = idx[m], last[m]
        log("   round %d: %d states not settled" % (rounds, m.sum()))
        rounds += 1
        if not m.any():
            break
        new = 0
        for z in pw[:: max(1, len(pw) // 40)]:
            o, n = fast.orbit(b, k, z[0], z[1], 400, e)
            if n < 400:
                continue
            o = np.vstack([z, o[1::2]])
            d = np.abs(np.exp(1j * o[1:, 0]) - np.exp(1j * z[0])) + np.abs(o[1:, 1] - z[1])
            p = int(np.argmin(d)) + 1
            small = [q for q in range(1, p) if d[q - 1] < 3 * d[p - 1]]
            p = small[0] if small else p
            if d[p - 1] > 2e-3:
                continue
            R = newton_p(e, z, p)
            if R is None:
                continue
            zz, err, J = R
            for q in [
                q for q in range(1, p) if p % q == 0
            ]:  # the smallest period of the point that Newton's method found
                if np.abs(P2(e, zz, q) - zz).max() < 1e-9:
                    p = q
                    zz, err, J = newton_p(e, zz, p)
                    break
            mu = np.abs(np.linalg.eigvals(J))
            if err < 1e-10 and mu.max() < 1 and np.abs(zz - z).max() < 0.05:
                Q = points(e, zz, p)
                known = np.vstack([s[1] for s in sinks])
                if (
                    min(np.abs(np.exp(1j * known[:, 0]) - np.exp(1j * Q[0, 0])) + np.abs(known[:, 1] - Q[0, 1]))
                    > 1e-7
                ):
                    sinks.append((p, Q, np.sort(mu)))
                    new += 1
                    log(
                        "      new sink of period %d, moduli of the multipliers %s, e^(4p)^(1/2) = %.6f"
                        % (p, np.round(np.sort(mu), 6), e ** (2 * p))
                    )
    if len(idx):
        res[idx] = -2
    return res, sinks
