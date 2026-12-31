"""The constant omega_0(kappa) of the splitting of the separatrices of S2 near the fold beta = 2/pi, in multiple precision (floating point).

At beta = 2/pi the reduced map g has the parabolic fixed point p = (pi/2, kappa/pi).  With phi = pi/2 + x an orbit satisfies

  R = 2 cos x - (1/pi)(2 pi + x_+ - x_-) + (kappa - sin x_- - sin x)/(pi + x - x_-) - (kappa - sin x - sin x_+)/(pi + x_+ - x) = 0,

x_- = x(tau - 1), x_+ = x(tau + 1).  The formal solution is x = sum_{k >= 2} a_k tau^{-k}, a_2 = 6 kappa/pi^2, a_3 = 0.  The solutions psi_-, psi_+
with this expansion for Re tau -> -inf, +inf are computed by summing the series far away and iterating g.  Then

  omega_0 = lim_{T -> inf} exp(2 pi T) det( psi_-'(-iT), psi_-(-iT) - psi_+(-iT) ),    psi = (phi, E).

Usage: python stokes.py [kappa ...]
"""

import sys
import mpmath as mp


def mul(a, b, n):
    c = [mp.mpf(0)] * (n + 1)
    for i, u in enumerate(a[: n + 1]):
        if u:
            for j in range(min(len(b), n + 1 - i)):
                if b[j]:
                    c[i + j] += u * b[j]
    return c


def recip(a, n):
    r = [1 / a[0]] + [mp.mpf(0)] * n
    for k in range(1, n + 1):
        r[k] = -r[0] * sum((a[j] * r[k - j] for j in range(1, k + 1) if j < len(a)), mp.mpf(0))
    return r


def sincos(a, n):
    """sin and cos of a series without constant term: s' = c a', c' = -s a'"""
    s = [mp.mpf(0)] * (n + 1)
    c = [mp.mpf(1)] + [mp.mpf(0)] * n
    for k in range(1, n + 1):
        s[k] = sum((j * a[j] * c[k - j] for j in range(1, k + 1)), mp.mpf(0)) / k
        c[k] = -sum((j * a[j] * s[k - j] for j in range(1, k + 1)), mp.mpf(0)) / k
    return s, c


def shift(a, e, n):
    """coefficients of x(tau + e) in z = 1/tau: (tau + e)^{-k} = z^k (1 + e z)^{-k}"""
    r = [mp.mpf(0)] * (n + 1)
    for k in range(1, n + 1):
        if a[k]:
            t = a[k]
            for j in range(n + 1 - k):
                r[k + j] += t
                t = t * (-(k + j)) / (j + 1) * e
    return r


def residual(a, kappa, n):
    p = shift(a, 1, n)
    m = shift(a, -1, n)
    pi = mp.pi
    s0, c0 = sincos(a, n)
    sp, _ = sincos(p, n)
    sm, _ = sincos(m, n)
    d1 = [a[i] - m[i] for i in range(n + 1)]
    d1[0] += pi
    d2 = [p[i] - a[i] for i in range(n + 1)]
    d2[0] += pi
    n1 = [-sm[i] - s0[i] for i in range(n + 1)]
    n1[0] += kappa
    n2 = [-s0[i] - sp[i] for i in range(n + 1)]
    n2[0] += kappa
    q1 = mul(n1, recip(d1, n), n)
    q2 = mul(n2, recip(d2, n), n)
    r = [2 * c0[i] - (p[i] - m[i]) / pi + q1[i] - q2[i] for i in range(n + 1)]
    r[0] -= 2
    return r


def formal(kappa, K):
    kappa = mp.mpf(kappa)
    a = [mp.mpf(0)] * (K + 3)
    a[2] = 6 * kappa / mp.pi**2
    comp = None
    for k in range(3, K + 1):
        r = residual(a[: k + 3], kappa, k + 2)[k + 2]
        if k == 3:
            comp = r
            continue  # the free translation; r must vanish
        a[k] = -r / (kappa / mp.pi**2 * (k * (k + 1) - 12))
    return a[: K + 1], comp


class Parabolic:
    def __init__(self, kappa):
        self.k = mp.mpf(kappa)
        self.b = 2 / mp.pi

    def fwd(self, ph, W, D=None):
        b, k = self.b, self.k
        t = mp.pi + (ph * 0)
        sp, cp = mp.sin(ph), mp.cos(ph)
        for _ in range(60):
            sq, cq = mp.sin(ph + t), mp.cos(ph + t)
            W2 = W - sq + sp - b * t
            d = (W * t + cq - cp + t * sp - b * t * t / 2 - k) / W2
            t -= d
            if abs(d) < mp.mpf(10) ** (-mp.mp.dps + 6):
                break
        sq, cq = mp.sin(ph + t), mp.cos(ph + t)
        W2 = W - sq + sp - b * t
        if D is None:
            return ph + t - mp.pi, W2
        tp = -(-sq + sp + t * cp) / W2
        tw = -t / W2
        a, c = D
        return (
            ph + t - mp.pi,
            W2,
            ((1 + tp) * a + tw * c, (-cq * (1 + tp) + cp - b * tp) * a + (1 - cq * tw - b * tw) * c),
        )

    def back(self, ph, W, D=None):  # inverse with the reversor and beta -> -beta
        self.b = -self.b
        try:
            r = self.fwd(-ph, W, None if D is None else (-D[0], D[1]))
        finally:
            self.b = -self.b
        return (-r[0], r[1]) if D is None else (-r[0], r[1], (-r[2][0], r[2][1]))


def value(a, tau):
    """phi and W at tau from the series, with the derivative of phi; W from the departure formula"""
    z = 1 / tau
    x = sum((c * z**k for k, c in enumerate(a)), mp.mpf(0))
    return x


def omega0(kappa, dps=60, K=44, N=70, T=(7, 8, 9)):
    mp.mp.dps = dps
    a, comp = formal(kappa, K)
    M = Parabolic(kappa)
    kappa = mp.mpf(kappa)
    b = 2 / mp.pi

    def state(tau):  # (phi, W) and derivatives with respect to tau
        def pw(t):
            x, y = value(a, t), value(a, t + 1)
            ph, q = mp.pi / 2 + x, mp.pi / 2 + y
            th = mp.pi + q - ph
            return ph, (kappa + mp.cos(ph) + mp.cos(q)) / th + b * th / 2 - mp.sin(ph)

        h = mp.mpf(10) ** (-dps // 4)
        p = [pw(tau + j * h) for j in (-2, -1, 1, 2)]
        f = pw(tau)
        d = [(p[0][i] - 8 * p[1][i] + 8 * p[2][i] - p[3][i]) / (12 * h) for i in range(2)]
        return f[0], f[1], (d[0], d[1])

    out = []
    for t in T:
        tau = mp.mpc(0, -t)
        ph, W, D = state(tau - N)
        for _ in range(N):
            ph, W, D = M.fwd(ph, W, D)
        q, V, _ = state(tau + N)
        for _ in range(N):
            q, V = M.back(q, V)
        dphi, dE = ph - q, (W * W - V * V) / 2
        out.append(mp.exp(2 * mp.pi * t) * (D[0] * dE - W * D[1] * dphi))
    return out, comp, a


if __name__ == "__main__":
    for k in sys.argv[1:] or ["0.7", "1", "2", "3", "5", "10"]:
        out, comp, a = omega0(k)
        print(
            "kappa = %s: compatibility at order 5: %s, omega_0 at T = 7, 8, 9: %s"
            % (k, mp.nstr(comp, 3), ", ".join(mp.nstr(v, 14) for v in out)),
            flush=True,
        )
