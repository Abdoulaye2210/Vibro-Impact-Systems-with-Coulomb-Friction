"""Every number of Tables 1 to 21 and 24 to 28 of the paper that can be computed again, from the closed forms (theory.py), the
40-digit Taylor computation (birkhoff.py) and the event-driven integrator (vio.c)."""

from common import *
import theory as th, birkhoff as bk, curves as cu, mpmath as mp
from scipy.optimize import brentq


def head(s):
    print("\n##", s, flush=True)


def t1():
    head("Table 1: factors at the events, from differences of the flow over a short time around the event")
    rng = np.random.default_rng(1)
    b, k = 0.4, 2.0
    for e in (1.0, 0.9):
        worst = 0
        for _ in range(200):
            z = np.array([rng.uniform(-1, 1), rng.uniform(-2, 2)])
            _, ev = vio.flow(b, k, z, e=e)
            i = [q for q in ev if q[0] in (1, 2) and abs(q[3]) > 0.3 and q[1] > 0.1]
            if not i:
                continue
            ts = i[0][1]
            v = i[0][3]
            d = 0.02
            z0, _ = vio.flow(b, k, z, t1=ts - d, e=e)
            D = np.empty((2, 2))
            h = 1e-6
            _, e2 = vio.flow(b, k, z0, t0=ts - d, t1=ts + d, e=e)
            if len(e2) != 1:
                continue
            for c in range(2):
                u = np.zeros(2)
                u[c] = h
                D[:, c] = (
                    vio.flow(b, k, z0 + u, t0=ts - d, t1=ts + d, e=e)[0]
                    - vio.flow(b, k, z0 - u, t0=ts - d, t1=ts + d, e=e)[0]
                ) / (2 * h)
            Fl = np.array([[1, d], [0, 1.0]])
            S = np.linalg.inv(Fl) @ D @ np.linalg.inv(Fl)
            c = np.cos(ts)
            g = ((1 + e) * c + (1 - e) * b * np.sign(v)) / v
            worst = max(worst, np.abs(S - np.array([[-e, 0], [g, -e]])).max())
        print("impact, e = %.1f: largest difference from the matrix of the table %.1e" % (e, worst))
    worst = 0
    n = 0
    for _ in range(400):
        z = np.array([rng.uniform(-1, 1), rng.uniform(-2, 2)])
        _, ev = vio.flow(b, k, z)
        i = [q for q in ev if q[0] == 3 and abs(abs(np.cos(q[1])) - b) > 0.1 and q[1] > 0.1]
        if not i:
            continue
        ts = i[0][1]
        d = 0.02
        z0, _ = vio.flow(b, k, z, t1=ts - d)
        _, e2 = vio.flow(b, k, z0, t0=ts - d, t1=ts + d)
        if len(e2) != 1:
            continue
        D = np.empty((2, 2))
        h = 1e-6
        for c in range(2):
            u = np.zeros(2)
            u[c] = h
            D[:, c] = (
                vio.flow(b, k, z0 + u, t0=ts - d, t1=ts + d)[0] - vio.flow(b, k, z0 - u, t0=ts - d, t1=ts + d)[0]
            ) / (2 * h)
        Fl = np.array([[1, d], [0, 1.0]])
        S = np.linalg.inv(Fl) @ D @ np.linalg.inv(Fl)
        c = abs(np.cos(ts))
        worst = max(worst, np.abs(S - np.diag([1, (c - b) / (c + b)])).max())
        n += 1
    print("reversal: %d events, largest difference %.1e" % (n, worst))


def t2():
    head("Table 2: kappa, beta_pf, beta_pd, beta_end, |rho| at the end")
    for k in (1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4):
        bp = th.bpf(k)
        r = lambda b: th.rho(b, k)
        m = lambda b: th.mspeed(b, r(b))
        be = brentq(m, 1e-4, bp - 1e-7, xtol=1e-14)
        tr = lambda b: th.trA(b, r(b)) + 2
        pd = "none" if tr(be + 1e-12) > 0 else "%.6f" % brentq(tr, be + 1e-12, bp - 1e-7, xtol=1e-14)
        print("%.1f  %.6f  %s  %.6f  %.4f   trace at the end %.4f" % (k, bp, pd, be, r(be), th.trA(be, r(be))))


def measured(b, k, m, c, radii):
    """first Birkhoff coefficient of g^m at c = (phi, W) from the rotation numbers and areas of two invariant curves"""
    c2 = np.array([c[0], 0.5 * c[1] ** 2])
    B, t0 = cu.norm_frame(cu.g_jac(b, k, c[0], c[1], m))
    q = []
    for r in radii:
        z = c2 + B @ np.array([r, 0.0])
        P, ok = cu.orbitE(b, k, z[0], np.sqrt(2 * z[1]), 60000, m)
        rn = cu.rot_number(P, c2, B, t0 / T)
        y = np.linalg.solve(B, (P - c2).T)
        a = np.arctan2(y[1], y[0])
        P = P[np.argsort(a)]
        I = abs(cu.poly_area(P)) / T
        q.append(((abs(rn) * T - abs(t0)) / I, I))
    (s1, I1), (s2, I2) = q
    return (s1 * I2 - s2 * I1) / (I2 - I1), abs(t0), s1, s2


def t3():
    head("Tables 3 and 21: S1, reduced map: theta, b1 (40 digits), measured on orbits")
    for b, k in ((0.50, 2), (0.55, 2), (0.60, 2), (0.45, 3.5), (0.20, 8)):
        t, b1, re, res, _ = bk.S1(mp.mpf(str(b)), mp.mpf(str(k)))
        W = th.S1(b, k)
        me = measured(b, k, 1, W, (0.001, 0.002))
        print(
            "(%.2f, %g)  %s  %s   measured %.6f   (Re %.1e, closure %.1e)"
            % (b, k, mp.nstr(t, 16), mp.nstr(b1, 14), me[0], float(re), float(res))
        )
    t, b1, *_ = bk.S1(mp.mpf("0.5"), mp.mpf(2))
    print("consistency, G at (0.50,2): theta", mp.nstr(2 * mp.pi - 2 * t, 16), " -2 b1", mp.nstr(-2 * b1, 14))


def t4():
    head("Tables 4 and 21: A at kappa = 2: rotation number, theta, b1 (40 digits), measured on orbits")
    for s in ("0.37", "0.38", "0.39", "0.3998", "0.4", "0.40003", "0.4002", "0.41", "0.42", "0.44"):
        t, b1, re, res, _ = bk.A(mp.mpf(s), mp.mpf(2))
        a = th.A(float(s), 2.0)
        try:
            me = measured(float(s), 2.0, 2, (a[0], a[2]), (0.0015, 0.003))[0]
        except Exception as ex:
            me = np.nan
        print("%-8s %.5f  %s  %s   measured %.5g" % (s, float(t / (2 * mp.pi)), mp.nstr(t, 16), mp.nstr(b1, 13), me))


def t9():
    head("Table 24: S1 and its larger multiplier under Phi")
    for b, k in (
        (0.36, 2.2),
        (0.38, 2.0),
        (0.38, 2.1),
        (0.38, 2.2),
        (0.39, 2.0),
        (0.39, 2.1),
        (0.40, 2.0),
        (0.41, 2.0),
        (0.42, 2.0),
        (0.44, 1.8),
        (0.44, 2.0),
    ):
        z = th.zS1(b, k)
        t = th.trS(b, k, 1)
        print("%.2f %.1f  (%.8f, %.8f)  %.6f" % (b, k, z[0], z[1], t / 2 + np.sqrt(t * t / 4 - 1)))


PTS = {
    (0.38, 2.0): (-0.886071, -0.513632, 3, -0.878017161289),
    (0.39, 2.0): (-0.821159, -0.488277, 3, -0.821144494362),
    (0.40, 2.0): (-0.763929, -0.438241, 5, -0.759164093578),
    (0.41, 2.0): (-0.714274, -0.366859, 7, -0.711339936272),
    (0.38, 2.1): (-0.844098, -0.364473, 3, -0.844037097528),
    (0.39, 2.1): (-0.785754, -0.325336, 5, -0.778207399300),
}


def t10():
    head(
        "Tables 25 and 26: the stick map: Gamma(I), fixed point, slope, period, point of the periodic orbit; critical point, entropy, growth, mean of log|Gamma'|"
    )
    for (b, k), (i0, i1, n, y) in PTS.items():
        G = lambda s: vio.stick(b, k, s)
        s = np.linspace(i0, i1, 20001)
        g = np.array([G(q) for q in s])
        j = int(np.argmin(g))
        d = lambda q, h=1e-6: (G(q + h) - G(q - h)) / (2 * h)
        cs = brentq(lambda q: d(q, 1e-5), s[j] - 2e-4, s[j] + 2e-4, xtol=1e-12)
        ps = brentq(lambda q: G(q) - q, i0, i1, xtol=1e-14) if (G(i0) - i0) * (G(i1) - i1) < 0 else np.nan
        r = [q for q in range(20000) if (g[q] - s[q]) * (g[q + 1] - s[q + 1]) < 0]
        fp = [brentq(lambda q: G(q) - q, s[q], s[q + 1], xtol=1e-15) for q in r]

        def it(q, m=n):
            for _ in range(m):
                q = G(q)
            return q

        yy = (
            brentq(lambda q: it(q) - q, y - 1e-6, y + 1e-6, xtol=1e-15)
            if (it(y - 1e-6) - y + 1e-6) * (it(y + 1e-6) - y - 1e-6) < 0
            else y - (it(y) - y) / ((it(y + 1e-8) - it(y - 1e-8)) / 2e-8 - 1)
        )
        o = [cs]
        sg = []
        for q in range(75):
            o.append(G(o[-1]))
            sg.append(np.sign(o[-1] - cs))
        th_ = np.cumprod(sg)
        D = lambda t: 1 + np.sum(th_ * t ** np.arange(1, 76))
        tt = np.linspace(0.4, 0.95, 5501)
        v = np.array([D(q) for q in tt])
        m = np.where(v[:-1] * v[1:] < 0)[0]
        t0 = brentq(D, tt[m[0]], tt[m[0] + 1], xtol=1e-16)
        L = 0.0
        q = G(cs)
        N = 200000
        orb = vio.stick_orbit(b, k, float(q), 0, N)
        dd = np.array([d(x, 1e-6) for x in orb])
        L = np.log(np.abs(dd)).mean()
        print(
            "(%.2f, %.1f) Gamma(I) = [%.7f, %.7f]  p* = %s slope %s  n = %d y = %.12f (closure %.0e, minimal %s)  c* = %.10f  h = %.10f  growth %.10f  mean %.3f"
            % (
                b,
                k,
                g.min(),
                g.max(),
                np.round(fp, 12),
                np.round([d(q) for q in fp], 6),
                n,
                yy,
                abs(it(yy) - yy),
                all(abs(it(yy, m_) - yy) > 1e-3 for m_ in range(1, n)),
                cs,
                -np.log(t0),
                1 / t0,
                L,
            ),
            flush=True,
        )


def t12():
    head("Table 27: motions of period T at larger forcing")
    for F, z0 in (
        (1.5, (0.627567, -0.118384)),
        (3, (0.406442, -0.670759)),
        (3, (0.199179, -1.400233)),
        (4.5, (0.215619, -0.829305)),
        (6, (0.026747, -0.481606)),
        (12, (0.474484, -0.910229)),
        (12, (0.786177, -1.021618)),
    ):
        z, err, J, ev = newton(0.4 / F, 2 / F, np.array(z0) / F)
        print(
            "%4g (%.6f, %.6f) closure %.0e  multipliers %s  det %.6f  %d+%d  %d"
            % ((F, z[0] * F, z[1] * F, err * F, np.round(np.linalg.eigvals(J), 4), np.linalg.det(J)) + counts(ev)[:3])
        )


def t13():
    head("Table 28: comparison with the published study")
    t = th.trS(0.6, 20, 2)
    print("saddle at (0.6, 20): %.6f, %.6f" % (t / 2 - np.sqrt(t * t / 4 - 1), t / 2 + np.sqrt(t * t / 4 - 1)))
    print(
        "kappa_1(2/pi) = %.6f" % th.k1(2 / np.pi - 1e-15),
        " 2/(3 pi) = %.6f" % (2 / (3 * np.pi)),
        " beta_s = %.4f" % th.BS,
        " rho_s:",
        np.round([th.rhos(q) for q in (0.1, 0.2, 0.3, 0.4, 0.5)], 5),
    )
    w = 2 * np.pi
    F = w * w
    f = 24.65
    R = brentq(lambda R: th.trS_sigma(f / F, R * w * w / F, 1) + 1, 0.5, 1.5, xtol=1e-13)
    print("resonance 3:1 at R = %.6f" % R)
    z = np.array([0.8 / 2 * 0.2, 1.0])
    b, k = 0.005, 0.8
    best = None
    rng = np.random.default_rng(0)
    for _ in range(4000):
        try:
            z, err, J, ev = newton(b, k, (rng.uniform(-0.4, 0.4), rng.uniform(0.2, 2)), it=25)
        except Exception:
            continue
        c = counts(ev)
        if err < 1e-11 and c[2] == 0 and c[3] == 0 and c[0] == 3 and c[1] == 3:
            best = (z, np.trace(J))
            break
    print(
        "motion with three crossings per half period at (0.005, 0.8): state",
        best[0] if best else None,
        " trace of D Phi %.6f" % (best[1] if best else np.nan),
    )


if __name__ == "__main__":
    for q in (t1, t2, t3, t4, t9, t10, t12, t13):
        q()
