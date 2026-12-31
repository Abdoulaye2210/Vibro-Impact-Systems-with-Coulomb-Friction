"""Invariant curves with a prescribed rotation number, found on orbits of the reduced map: independent check of Theorem 8.10."""

import numpy as np, vio, theory as th

TP = 2 * np.pi


def norm_frame(J):
    """linear symplectic coordinates in which J (det 1, elliptic) is a rotation by an angle in (0, pi); returns (B, theta)"""
    lam, V = np.linalg.eig(J)
    i = int(np.argmax(lam.imag))
    v = V[:, i]
    B = np.column_stack([v.real, -v.imag])
    d = np.linalg.det(B)
    if d < 0:
        B = np.column_stack([v.real, v.imag])
        d = -d
    B = B / np.sqrt(abs(d))
    R = np.linalg.solve(B, J @ B)
    th_ = np.arctan2(R[1, 0], R[0, 0])
    return B, th_


def wba(ang):
    """weighted average of the increments of an angle (the weights exp(-1/(s(1-s))))"""
    d = np.diff(ang)
    d = d - TP * np.round((d - np.median(d)) / TP)
    n = len(d)
    s = (np.arange(n) + 1) / (n + 1)
    w = np.exp(-1 / (s * (1 - s)))
    return (w * d).sum() / w.sum()


def rotation(points, c, B):
    y = np.linalg.solve(B, (points - c).T)
    a = np.arctan2(y[1], y[0])
    d = np.diff(a)
    d = np.mod(d + np.pi, TP) - np.pi
    return d, y


def rot_number(points, c, B, guess):
    """rotation number in (0,1) of an orbit around c; guess: rotation number at c"""
    y = np.linalg.solve(B, (points - c).T)
    a = np.arctan2(y[1], y[0])
    d = np.diff(a)
    d = d - TP * np.round((d - TP * guess) / TP)
    n = len(d)
    s = (np.arange(n) + 1) / (n + 1)
    w = np.exp(-1 / (s * (1 - s)))
    return (w * d).sum() / w.sum() / TP


def poly_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))


def g_jac(b, k, phi, W, m):
    """derivative of g^m in the coordinates (phi, E) by the chain rule"""
    J = np.eye(2)
    for _ in range(m):
        o, n = vio.gorbit(b, k, phi, W, 1)
        p2, W2 = o[0]
        th_ = p2 - phi + np.pi
        u = W2  # arrival speed = departure speed
        # kappa = W th + cos(phi+th) - cos(phi) + th sin(phi) - b th^2/2
        dth_dphi = -(-np.sin(phi + th_) + np.sin(phi) + th_ * np.cos(phi)) / u
        dth_dW = -th_ / u
        dW_dphi = -np.cos(phi + th_) * (1 + dth_dphi) + np.cos(phi) - b * dth_dphi
        dW_dW = 1 - np.cos(phi + th_) * dth_dW - b * dth_dW
        M = np.array([[1 + dth_dphi, dth_dW / W], [W2 * dW_dphi, W2 * dW_dW / W]])  # with dE = W dW
        J = M @ J
        phi, W = p2, W2
    return J


def orbitE(b, k, phi, W, N, m):
    o, n = vio.gorbit(b, k, phi, W, N * m)
    o = o[m - 1 :: m]
    P = np.column_stack([o[:, 0], 0.5 * o[:, 1] ** 2])
    return np.vstack([[phi, 0.5 * W * W], P]), n == N * m


def curve(b, k, c, m, omega, rmax, N=200000):
    """orbit on the invariant curve of rotation number omega around the fixed point c = (phi, W) of g^m"""
    c2 = np.array([c[0], 0.5 * c[1] ** 2])
    B, t0 = norm_frame(g_jac(b, k, c[0], c[1], m))
    guess = t0 / TP
    omega = np.sign(guess) * omega

    def f(r, N=20000):
        z = c2 + B @ np.array([r, 0.0])
        P, ok = orbitE(b, k, z[0], np.sqrt(2 * z[1]), N, m)
        return (rot_number(P, c2, B, guess) - omega) if ok else np.nan

    rs = np.linspace(rmax / 200, rmax, 200)
    v = np.array([f(r, 3000) for r in rs])
    i = [j for j in range(199) if np.isfinite(v[j]) and np.isfinite(v[j + 1]) and v[j] * v[j + 1] < 0]
    print(
        "   rotation number at the centre %.10f" % guess,
        " radii with a change of sign:",
        [round(rs[j], 5) for j in i],
    )
    lo, hi = rs[i[0]], rs[i[0] + 1]
    flo = f(lo)
    for _ in range(46):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm * flo > 0:
            lo, flo = mid, fm
        else:
            hi = mid
    z = c2 + B @ np.array([0.5 * (lo + hi), 0.0])
    P, ok = orbitE(b, k, z[0], np.sqrt(2 * z[1]), N, m)
    y = np.linalg.solve(B, (P - c2).T)
    a = np.arctan2(y[1], y[0])
    P = P[np.argsort(a)]
    return P, c2, B, guess, 0.5 * (lo + hi)


def to_time0(b, k, P):
    """states at the time 2 pi of the motions that leave the right wall at the phase P[:,0] with the energy P[:,1]"""
    out = np.empty_like(P)
    for i, (p, E) in enumerate(P):
        z, ev = vio.flow(b, k, (k / 2, -np.sqrt(2 * E)), t0=p, t1=TP)
        out[i] = z
    return out
