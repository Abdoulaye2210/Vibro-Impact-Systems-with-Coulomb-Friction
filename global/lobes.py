"""Homoclinic orbits of the saddles S1, S2 of the reduced map g and the areas of the lobes of their tangles, in multiple precision.

g(phi, E) = (phi + th - pi, W'^2/2), E = W^2/2, preserves dphi^dE and has the generating function h (see the paper):
    dh = E' dphi' - E dphi.
If z and z' are two homoclinic points of the fixed point p and the arcs of the two manifolds between them bound a lobe, the area of the lobe is
    | sum over n of [ h(z_n, z_{n+1}) - h(z'_n, z'_{n+1}) ] |.

The inverse of g is computed with the reversor R(phi, E) = (-phi, E): g_beta^{-1} = R g_{-beta} R.
Usage: python lobes.py            (prints the table of lobe areas)
"""

import sys, math, json
import mpmath as mp


class Reduced:
    def __init__(self, beta, kappa, saddle=2, dps=40):
        mp.mp.dps = dps
        self.b = mp.mpf(str(beta))
        self.k = mp.mpf(str(kappa))
        self.dps = dps
        ph1 = mp.asin(mp.pi * self.b / 2)
        C = mp.cos(ph1)
        self.ph = ph1 if saddle == 1 else mp.pi - ph1
        W = (self.k + 2 * mp.cos(self.ph)) / mp.pi
        self.W = W
        self.E = W * W / 2
        D = self.step(self.ph, W, self.b, True)[3]
        t = D[0][0] + D[1][1]
        r = mp.sqrt(t * t / 4 - 1)
        self.lu = t / 2 + r if t > 0 else t / 2 - r
        self.ls = 1 / self.lu
        # eigenvectors (1, m) in the coordinates (phi, E)
        self.mu = (self.lu - D[0][0]) / D[0][1]
        self.ms = (self.ls - D[0][0]) / D[0][1]
        self.h0 = self.h(self.ph, mp.pi)

    def step(self, ph, W, b, jac=False):
        """one flight: (phi', W', th[, D]) ; D is the derivative in the coordinates (phi, E)"""
        k = self.k
        fp, fW, fb, fk = float(ph), float(W), float(b), float(k)
        f = lambda s: fW * s + math.cos(fp + s) - math.cos(fp) + s * math.sin(fp) - 0.5 * fb * s * s - fk
        v = lambda s: fW - math.sin(fp + s) + math.sin(fp) - fb * s
        s, ds = 0.0, 0.02
        while f(s) < 0:
            s += ds
            if v(s) <= 0:
                raise ValueError("velocity zero")
        for _ in range(60):
            d = f(s) / v(s)
            s -= d
            if abs(d) < 1e-14:
                break
        t = mp.mpf(s)
        sp, cp = mp.sin(ph), mp.cos(ph)
        for _ in range(max(2, int(math.log2(self.dps / 14)) + 2)):
            sq, cq = mp.sin(ph + t), mp.cos(ph + t)
            W2 = W - sq + sp - b * t
            t -= (W * t + cq - cp + t * sp - b * t * t / 2 - k) / W2
        sq, cq = mp.sin(ph + t), mp.cos(ph + t)
        W2 = W - sq + sp - b * t
        if not jac:
            return ph + t - mp.pi, W2, t
        tp = -(-sq + sp + t * cp) / W2
        tw = -t / W2
        a, bb, c, d = 1 + tp, tw, -cq * (1 + tp) + cp - b * tp, 1 - cq * tw - b * tw
        return ph + t - mp.pi, W2, t, [[a, bb / W], [W2 * c, W2 * d / W]]

    def h(self, ph, t):
        """generating function at the departure phase ph and the flight time t"""
        b, k = self.b, self.k
        pa = ph + t
        m = (mp.cos(ph) - mp.cos(pa)) / t
        c = (ph + pa) / 2
        # N = int_ph^pa [(sin x - m) + b (x - c)]^2 dx
        S2 = t / 2 - (mp.sin(2 * pa) - mp.sin(2 * ph)) / 4
        xs = (mp.sin(pa) - pa * mp.cos(pa)) - (mp.sin(ph) - ph * mp.cos(ph)) - c * (mp.cos(ph) - mp.cos(pa))
        N = S2 - m * m * t + 2 * b * xs + b * b * t**3 / 12
        return -k * k / (2 * t) + (k / t) * (mp.cos(pa) - mp.cos(ph)) - k * b * (ph + pa) / 2 + N / 2

    def unstable(self, tau, n):
        """g^n(p + tau e_u): the point, its derivative with respect to tau and the action sum"""
        ph = self.ph + tau
        E = self.E + tau * self.mu
        W = mp.sqrt(2 * E)
        a, c = mp.mpf(1), self.mu
        A = mp.mpf(0)
        for _ in range(n):
            q, W2, t, D = self.step(ph, W, self.b, True)
            A += self.h(ph, t) - self.h0
            a, c = D[0][0] * a + D[0][1] * c, D[1][0] * a + D[1][1] * c
            ph, W = q, W2
        return ph, W * W / 2, a, c, A

    def stable(self, sig, n):
        """g^{-n}(p + sig e_s)"""
        ph = -(self.ph + sig)
        E = self.E + sig * self.ms
        W = mp.sqrt(2 * E)
        a, c = -mp.mpf(1), self.ms
        A = mp.mpf(0)
        for _ in range(n):
            q, W2, t, D = self.step(ph, W, -self.b, True)
            A += self.h(-q, t) - self.h0
            a, c = D[0][0] * a + D[0][1] * c, D[1][0] * a + D[1][1] * c
            ph, W = q, W2
        return -ph, W * W / 2, -a, c, A

    def homoclinic(self, tau, sig, n1, n2, verbose=False):
        """Newton for g^{n1}(p + tau e_u) = g^{-n2}(p + sig e_s); returns tau, sig, the common point and the action"""
        for it in range(60):
            u = self.unstable(tau, n1)
            s = self.stable(sig, n2)
            r1, r2 = u[0] - s[0], u[1] - s[1]
            det = -u[2] * s[3] + s[2] * u[3]
            dt = -(-r1 * s[3] + s[2] * r2) / det
            ds = -(u[2] * r2 - u[3] * r1) / det
            # keep the relative steps small
            f = min(mp.mpf(1), mp.mpf("0.3") / max(abs(dt / tau), abs(ds / sig), mp.mpf("1e-60")))
            tau += f * dt
            sig += f * ds
            if verbose:
                print(it, mp.nstr(r1, 5), mp.nstr(r2, 5), mp.nstr(tau, 12), mp.nstr(sig, 12))
            if max(abs(dt / tau), abs(ds / sig)) < mp.mpf(10) ** (-self.dps // 2 + 2):
                break
        u = self.unstable(tau, n1)
        s = self.stable(sig, n2)
        return tau, sig, u, max(abs(u[0] - s[0]), abs(u[1] - s[1])), u[4] + s[4]


def lobe_wide(beta, kappa, dps=40, npts=10):
    """lobe area of the tangle of S2 (separatrix loop around S1): the two primary homoclinic orbits, from the sign changes of the splitting"""
    M = Reduced(beta, kappa, 2, dps)
    ph1 = mp.asin(mp.pi * M.b / 2)
    lam = M.lu
    t0 = mp.mpf(10) ** (-dps // 2)

    def upoint(x):  # unstable branch towards the well, x in [0, 1): position in a fundamental domain
        tau = -t0 * lam**x
        ph, W = M.ph + tau, mp.sqrt(2 * (M.E + tau * M.mu))
        n = 0
        while ph > ph1:  # first state with phi <= phi_1
            ph, W, _ = M.step(ph, W, M.b)
            n += 1
            if n > 5000:
                raise ValueError("no crossing")
        return tau, n

    # stable branch followed backward: through phi_1, to the turning point, and back; m0 = number of steps to the second passage of phi_1
    ph, W = -(M.ph - t0), mp.sqrt(2 * (M.E - t0 * M.ms))
    m0 = 0
    phase = 0
    while True:
        ph, W, _ = M.step(ph, W, -M.b)
        m0 += 1
        if phase == 0 and -ph < ph1:
            phase = 1
        elif phase == 1 and -ph > ph1:
            break

    def spoint(target):  # stable parameter with phi = target near the second passage
        f = lambda y: M.stable(-t0 * lam**y, m0)[0] - target
        y1 = mp.mpf(0)
        y0 = y1
        v1 = f(y1)
        v0 = v1
        while v0 > 0:  # smaller sigma: less far backward, smaller phi
            y0 -= mp.mpf("0.15")
            v0 = f(y0)
            if y0 < -2.5:
                raise ValueError("stable branch")
        for _ in range(14):
            c = (y0 + y1) / 2
            v = f(c)
            if v > 0:
                y1 = c
            else:
                y0 = c
        sig = -t0 * lam ** ((y0 + y1) / 2)
        for _ in range(12):
            s = M.stable(sig, m0)
            d = (s[0] - target) / s[2]
            sig -= d
            if abs(d / sig) < mp.mpf(10) ** (-dps // 2):
                break
        return sig

    def split(x):
        tau, n = upoint(x)
        u = M.unstable(tau, n)
        sig = spoint(u[0])
        return u[1] - M.stable(sig, m0)[1], tau, sig, n

    rec = [split(mp.mpf(i) / npts) for i in range(npts + 1)]
    out = []
    for i in range(npts):
        a, b = rec[i], rec[i + 1]
        if a[0] * b[0] < 0:
            x0, x1, v0, v1 = mp.mpf(i) / npts, mp.mpf(i + 1) / npts, a[0], b[0]
            for _ in range(4):  # regula falsi, then Newton in both parameters
                x = x0 + (x1 - x0) * abs(v0) / (abs(v0) + abs(v1))
                c = split(x)
                if c[0] * v0 > 0:
                    x0, v0 = x, c[0]
                else:
                    x1, v1 = x, c[0]
            out.append(M.homoclinic(c[1], c[2], c[3], m0))
    acts = [o[4] for o in out]
    err = max(o[3] for o in out) if out else None
    return M, out, acts, err, max(abs(v[0]) for v in rec)


if __name__ == "__main__":
    args = [a.split(",") for a in sys.argv[1:]] or [("0.3", "10"), ("0.3", "20"), ("0", "20")]
    for beta, kappa in args:
        try:
            M, out, acts, err, amp = lobe_wide(beta, kappa, int(30 + 3 * float(kappa) ** 0.5))
        except ValueError as e:
            print(beta, kappa, e, flush=True)
            continue
        if len(acts) < 2:
            print(beta, kappa, "homoclinic orbits found:", len(acts), flush=True)
            continue
        print(
            "beta %s kappa %s multiplier %s, two homoclinic orbits with residual %s, lobe area %s, largest splitting %s"
            % (beta, kappa, mp.nstr(M.lu, 12), mp.nstr(err, 2), mp.nstr(abs(acts[0] - acts[1]), 12), mp.nstr(amp, 5)),
            flush=True,
        )
