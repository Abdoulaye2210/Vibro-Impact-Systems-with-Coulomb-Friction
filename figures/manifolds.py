"""Stable and unstable manifolds of the saddles S1 and S2 at the reference point, as far as their motions have no velocity zero, and the
homoclinic orbit of S1.  The inverse of the stroboscopic map on zero-free states is the map of the time-reversed motion x(-t), which
obeys the same equation with the friction -b."""

from common import *
import theory as th

b, k = 0.4, 2.0


def fwd(P):
    """image of every point under Phi and a flag: no zero of the velocity in the period"""
    P = np.atleast_2d(P)
    tz, f1, d1, fin, fe = vio.many(b, k, P, 1, Nfate=1)
    return fin, tz < 0


def bwd(P):
    P = np.atleast_2d(P) * np.array([1.0, -1.0])
    tz, f1, d1, fin, fe = vio.many(-b, k, P, 1, Nfate=1)
    return fin * np.array([1.0, -1.0]), tz < 0


def saddle(z):
    _, _, J = vio.flow(b, k, z, jac=True)
    l, V = np.linalg.eig(J)
    i = np.argsort(-np.abs(l.real))
    l, V = l.real[i], V.real[:, i]
    V = V * np.sign(V[0])
    return l[0], V[:, 0], l[1], V[:, 1]


def branch(z, e, lam, s0, n, images, step):
    """images of the points z + s e, s0 <= |s| < lam s0 (both given with sign), as long as the motions are zero-free"""
    P = z + (np.sign(s0) * np.geomspace(abs(s0), abs(s0 * lam), n))[:, None] * e
    out = [P]
    for _ in range(images):
        Q, ok = step(P)
        P = Q[ok]
        out.append(P)
        if not len(P):
            break
    return out


def newton_homoclinic(target, n=15, m=18):
    """point of W^u and W^s of S1 next to the given state: Phi^n(p + s e_u) = Phi^{-m}(p + r e_s)"""
    p = th.zS1(b, k)
    lu, eu, ls, es = saddle(p)
    U = lambda s: orbit(p + s * eu, n, fwd)[-1]
    S_ = lambda r: orbit(p + r * es, m, bwd)[-1]

    def scan(e, lam, cnt, step):
        best = None
        for sg in (1, -1):
            s = sg * np.geomspace(1e-9, 1e-6, 60001) if step is fwd else sg * np.geomspace(1e-10, 1e-7, 60001)
            P = p + s[:, None] * e
            idx = np.arange(len(s))
            for _ in range(cnt):
                Q, ok = step(P)
                P, idx = Q[ok], idx[ok]
            d = np.hypot(*(P - target).T)
            j = int(np.argmin(d))
            if best is None or d[j] < best[0]:
                best = (d[j], s[idx[j]])
        return best

    du, s = scan(eu, lu, n, fwd)
    ds, r = scan(es, 1 / ls, m, bwd)
    print("   nearest computed points of W^u and W^s:", du, ds)
    for _ in range(12):
        F = U(s) - S_(r)
        hs, hr = s * 1e-6, r * 1e-6
        A_ = np.column_stack([(U(s + hs) - U(s - hs)) / (2 * hs), -(S_(r + hr) - S_(r - hr)) / (2 * hr)])
        d = np.linalg.solve(A_, F)
        s, r = s - d[0], r - d[1]
        if np.abs(F).max() < 1e-15:
            break
    tu, ts_ = A_[:, 0] / np.hypot(*A_[:, 0]), A_[:, 1] / np.hypot(*A_[:, 1])
    ang = np.degrees(np.arccos(min(1, abs(tu @ ts_))))
    print("   residual %.1e, angle between the manifolds %.3f degrees" % (np.abs(F).max(), ang))
    A1 = orbit(p + s * eu, n, fwd)
    A2 = orbit(p + r * es, m, bwd)
    return p, (lu, eu, ls, es), s, r, np.array(A1), np.array(A2)[::-1], ang  # zeta_0..zeta_n, zeta_n..zeta_{n+m}


def orbit(z, n, step):
    out = [np.array(z)]
    for _ in range(n):
        Q, ok = step(out[-1])
        out.append(Q[0])
        if not ok[0]:
            raise ValueError("velocity zero")
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    P = np.column_stack([rng.uniform(-0.95, 0.95, 20000), rng.uniform(0.3, 1.3, 20000)])
    Q, ok = fwd(P)
    R, ok2 = bwd(Q[ok])
    print(
        "inverse of the map: %d states, all zero-free backward: %s, largest error %.1e"
        % (ok.sum(), ok2.all(), np.abs(R - P[ok]).max())
    )
    p, (lu, eu, ls, es), s, r, A1, A2, ang = newton_homoclinic(np.array([-0.0466363, 0.5052146]))
    print("multipliers of S1", lu, ls, " S2", saddle(th.zS2(b, k))[0], saddle(th.zS2(b, k))[2])
    print("zeta_15 =", A1[15], " zeta_16 =", A2[1], " |zeta_15 - S1| = %.4f" % np.hypot(*(A1[15] - p)))
    np.savez(DATA + "/homoclinic.npz", p=p, A1=A1, A2=A2, s=s, r=r, lu=lu, ls=ls, eu=eu, es=es, ang=ang)
