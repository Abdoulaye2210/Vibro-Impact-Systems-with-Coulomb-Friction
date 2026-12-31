"""Tables 3, 21, 23, 24, 25, 26, 28 and 32 again, with the programs of the audit."""

import numpy as np, aud as A, orb as O, birk as K, mpmath as mp, time, sys
from scipy.optimize import brentq

pi = np.pi
T = 2 * pi
mp.mp.dps = 45
t00 = time.time()
parts = globals().get("PARTS", "3 6 8 9 10 11 13 16").split()


def Astate(b, k, y=[None]):
    p = A.par(0.4, 2.0)
    E = A.events(p, A.fixed(p, (0.10028, 0.541943))[0], T)
    y, _ = O.solve(0.4, 2.0, [E[0, 0], abs(E[0, 3]), E[1, 0], abs(E[1, 3])])
    for q in np.linspace(0.4, b, max(2, int(abs(b - 0.4) / 1e-3) + 2))[1:]:
        y, _ = O.solve(q, 2.0, y)
    return y


def bb(b, k, y, half):
    B, Q = mp.mpf(b), mp.mpf(k)
    Y = K.closed_A(B, Q, y)
    r = K.b1(B, Q, Y, half=half)
    s = 1 if r[0] > 0 else -1
    return abs(r[0]) * 2 * mp.pi, r[1] * s


if "3" in parts or "6" in parts:
    print("--- Tables 3 and 21")
    T6 = [
        ("0.50", "2", 2.66101784174338, -36.1632730676, 1),
        ("0.55", "2", 2.28208031447704, -30.8325657055, 1),
        ("0.60", "2", 1.80934774145662, -7.0775939841, 1),
        ("0.45", "3.5", 2.00478579673855, 2.49116976851, 1),
        ("0.20", "8", 1.51734677624410, -0.058745960525, 1),
        ("0.42", "2", 1.49174469525928, -89.1856963519, 0),
        ("0.44", "2", 1.11292774887072, -170.126692965, 0),
        ("0.3998", "2", 1.80593596532568, 1.83357393285, 0),
        ("0.40", "2", 1.80302138035850, 0.226955954073, 0),
        ("0.40003", "2", 1.80258393257852, -0.0114023059731, 0),
        ("0.4002", "2", 1.80010377375307, -1.34938643347, 0),
        ("0.50", "2", 0.96114962369283, 72.3265461351, 2),
    ]
    for b, k, th, c, h in T6:
        y = O.sym(float(b), float(k), 1) if h else Astate(float(b), 2.0)
        a, v = bb(b, k, y, h == 1)
        print(
            "   (%s, %s) %s: angle %s (table %.14f), b1 %s (table %.12g); differences %.0e, %.0e"
            % (
                b,
                k,
                {1: "S1, g", 0: "A, G", 2: "S1, G"}[h],
                mp.nstr(a, 15),
                th,
                mp.nstr(v, 13),
                c,
                float(abs(a - th)),
                float(abs(v - c)),
            )
        )
    print("   last column of Table 3: slope of the rotation angle against the action on orbits of g")
    for b, k, meas in (
        (0.5, 2.0, -36.163273),
        (0.55, 2.0, -30.832584),
        (0.6, 2.0, -7.077594),
        (0.45, 3.5, 2.491170),
        (0.2, 8.0, -0.058746),
    ):
        y = O.sym(b, k, 1)
        p = A.par(b, k)
        c = np.array([y[0], y[1] ** 2 / 2])
        D = O.step(-1, b, k, y[0], y[1], y[0] + pi)
        G = np.diag([1, y[1]])
        D = G @ D @ np.linalg.inv(G)
        lam, V = np.linalg.eig(D)
        q = V[:, 0]
        B = np.c_[q.real, -q.imag]
        B /= np.sqrt(abs(np.linalg.det(B)))
        th0 = np.arccos(np.trace(D) / 2)
        out = []
        for I in (4e-5, 2e-5, 1e-5, 5e-6):
            s = c + B @ np.array([np.sqrt(2 * I), 0])
            o = A.wall_orbit(p, s[0], np.sqrt(2 * s[1]), 40000)
            P = np.c_[o[:, 0], o[:, 1] ** 2 / 2] - c
            z = np.linalg.solve(B, P.T)
            th = np.unwrap(np.arctan2(z[1], z[0]))
            n = len(th) - 1
            w = np.arange(1, n) / n
            g = np.exp(-1 / (w * (1 - w)))
            r = abs(np.sum(g * np.diff(th)[1:]) / g.sum())
            an = np.mod(np.arctan2(z[1], z[0]), T)
            od = np.argsort(an)
            R2 = (z**2).sum(0)[od]
            an = an[od]
            da = np.diff(np.r_[an, an[0] + T])
            J = 0.5 * np.sum((R2 + np.roll(R2, -1)) / 2 * da) / T
            out.append((J, (r - th0) / J))
        J, s_ = np.array(out).T
        co = np.polyfit(J, s_, 2)
        print("   (%.2f, %.1f): slopes %s, limit %.6f, table %.6f" % (b, k, np.round(s_, 5), co[-1], meas))
if "8" in parts:
    print("--- Table 23")
    p = A.par(0.4, 2.0)
    S1 = np.array([0.343526059342073371, 0.775319501010618814])
    eu = np.array([0.79665101227305635, 0.60443954589711846])
    es = np.array([0.42150486203375798, 0.90682614170628251])
    rho, kk, ell = 1e-3, 0.02, 6e-4
    TB = {
        0: (0.3430481, 0.7749568, 2e-5, -1.566, 2.476, 0.800, 0.232),
        1: (0.3418515, 0.7740499, 3.90e-6, -3.016, 3.017, 0.800, 0.270),
        2: (0.3384176, 0.7714524, 1.72e-6, -3.040, 3.041, 0.800, 0.506),
        3: (0.3279097, 0.7635514, 7.80e-7, -3.051, 3.052, 0.800, 0.887),
        4: (0.2955697, 0.7396501, 3.83e-7, -2.943, 2.947, 0.801, 0.979),
        5: (0.1965061, 0.6695078, 2.17e-7, -1.674, 1.684, 0.800, 1.367),
        6: (-0.0466363, 0.5052146, 3.42e-7, -3.715, 3.705, 0.801, 1.517),
        7: (0.2365571, 0.5714195, 1.75e-7, -2.350, 2.340, 0.801, 1.030),
        8: (0.3073065, 0.6974625, 1.19e-7, -2.779, 2.776, 0.800, 2.021),
        9: (0.3313094, 0.7489541, 1.25e-7, -2.999, 2.998, 0.801, 2.247),
        10: (0.3394751, 0.7665942, 1.59e-7, -3.041, 3.041, 0.800, 2.799),
        11: (0.3421885, 0.7724462, 1.41e-7, -3.046, 3.046, 0.801, 3.005),
        12: (0.3430755, 0.7743674, 1.35e-7, 1.779, -1.877, 0.342, 0.0018),
    }
    z = S1 - 3.0422216e-8 * eu
    for n in range(9):
        z = A.Phi(p, z)
    t = eu / np.hypot(*eu)
    cen = [S1 - 0.6 * rho * eu]
    tan = [None]
    q = z
    t = A.tangent(p, q) @ t
    t /= np.hypot(*t)
    q = A.Phi(p, q)
    for j in range(1, 13):
        cen.append(q.copy())
        tan.append(t.copy())
        t = A.tangent(p, q) @ t
        t /= np.hypot(*t)
        q = A.Phi(p, q)
    cen.append(S1)
    nr = lambda u: np.array([-u[1], u[0]])
    FR = (
        [np.c_[0.4 * rho * eu, kk * rho * es]]
        + [np.c_[ell * tan[j], TB[j][2] * nr(tan[j])] for j in range(1, 13)]
        + [np.c_[rho * eu, rho * es]]
    )
    g = 0.4
    for j in range(13):
        row = TB[j]
        pr = np.array(row[:2])
        c0 = cen[j] if j == 0 else pr
        c1 = cen[j + 1] if j in (0, 12) and j == 12 else (np.array(TB[j + 1][:2]) if j < 12 else S1)
        s = np.linspace(-1, 1, 9)
        im = lambda u, w, a, b_: np.linalg.solve(FR[j + 1], A.Phi(p, a + FR[j] @ np.array([u, w])) - b_)
        L = np.array([im(-1.0, w, c0, c1)[0] for w in s])
        Q = np.array([im(1.0, w, c0, c1)[0] for w in s])
        lo, hi = (L.max(), Q.min()) if j < 12 else (L.min(), Q.max())
        W = np.array([im(u, w, cen[j], cen[j + 1]) for u in np.linspace(-1, 1, 161) for w in np.linspace(-1, 1, 5)])
        sm = np.abs(W[np.abs(W[:, 0]) <= 1, 1]).max()
        sl = 0
        for u in np.linspace(-1, 1, 33):
            M = np.linalg.solve(FR[j + 1], A.tangent(p, cen[j] + FR[j] @ np.array([u, 0.0])) @ FR[j])
            for h in (-g, g):
                v = M @ np.array([1, h])
                sl = max(sl, abs(v[1] / v[0]))
        g = 1.05 * row[6]
        ok = (
            (abs(lo) >= abs(row[3]) - 3e-4)
            and (abs(hi) >= abs(row[4]) - 3e-4)
            and sm <= row[5] * 1.005
            and sl <= row[6] * 1.005 + 5e-5
        )
        print(
            "   j=%2d center off by %.1e; u' left %.4f [%.3f] right %.4f [%.3f]; |s'| %.4f [%.3f]; slope %.4f [%.4g] %s"
            % (
                j,
                np.abs(cen[j] - pr).max(),
                lo,
                row[3],
                hi,
                row[4],
                sm,
                row[5],
                sl,
                row[6],
                "consistent" if ok else "CHECK",
            )
        )
if "9" in parts:
    print("--- Table 24")
    T9 = [
        (0.36, 2.2, 0.46314988, 0.87622032, 2.581621, -1, 10, 26),
        (0.38, 2.0, 0.37246841, 0.79354722, 3.438129, -1, 8, 20),
        (0.38, 2.1, 0.40210819, 0.82537821, 2.820818, 1, 10, 24),
        (0.38, 2.2, 0.43174798, 0.85720920, 2.227859, 1, 13, 31),
        (0.39, 2.0, 0.35800417, 0.78433398, 3.247753, -1, 9, 22),
        (0.39, 2.1, 0.38701611, 0.81616497, 2.631660, -1, 11, 26),
        (0.40, 2.0, 0.34352606, 0.77531950, 3.047328, -1, 9, 22),
        (0.41, 2.0, 0.32901819, 0.76650695, 2.835577, -1, 9, 24),
        (0.42, 2.0, 0.31446305, 0.75789976, 2.610642, 1, 10, 25),
        (0.44, 1.8, 0.23371052, 0.67765453, 3.449224, 1, 8, 20),
        (0.44, 2.0, 0.28513137, 0.74131651, 2.107127, -1, 14, 33),
    ]
    for b, k, x, v, lu, ep, j0, jr in T9:
        p = A.par(b, k)
        S = O.state(b, k, O.sym(b, k, 1))
        J = A.tangent(p, S)
        l, V = [q_.real for q_ in np.linalg.eig(J)]
        i = int(np.argmax(np.abs(l)))
        eu = V[:, i] * np.sign(V[0, i])
        es = V[:, 1 - i] * np.sign(V[0, 1 - i])
        M = np.linalg.inv(np.c_[eu, es])
        rho = 1e-3
        n = jr - j0
        # orbits that start in N0: a between -rho and -0.2 rho (or the mirror) on the unstable line; those that are back in B after n periods
        a = ep * rho * np.linspace(0.2, 1.0, 400001)
        Z = S + a[:, None] * eu + 0 * es
        o, fz = A.strobe_many(p, Z, n)
        w = (o - S) @ M.T
        m = (fz == 0) & (np.abs(w) < rho).all(1)
        # correct for the curvature of the manifold: start far closer and follow
        q = 0
        a2 = a
        while np.abs(a2).max() > 1e-7:
            a2 = a2 / l[i]
            q += 1

        def back(
            u,
        ):  # the orbits that start at S + u eu: the unstable coordinate at the end of those that are back in B
            o2, fz2 = A.strobe_many(p, S + u[:, None] * eu, q + n)
            w2 = (o2 - S) @ M.T
            return w2, fz2 == 0

        w2, z0 = back(a2)
        near = np.where(z0, np.hypot(w2[:, 0], w2[:, 1]), 9.0)
        c = np.argsort(near)[:40]
        u0 = np.unique(np.clip(c[:, None] + np.arange(-2, 3), 0, len(a2) - 1))
        step = abs(a2[1] - a2[0])
        found = False
        cnt = 0
        # finer grids around the samples that come closest to S1
        for r_ in range(3):
            fine = (
                np.unique(np.concatenate([np.linspace(a2[v] - step, a2[v] + step, 401) for v in u0]))
                if r_ == 0
                else np.unique(np.concatenate([np.linspace(v - step, v + step, 401) for v in best]))
            )
            w3, z3 = back(fine)
            m3 = z3 & (np.abs(w3) < rho).all(1)
            d = np.diff(np.sign(np.where(m3, w3[:, 0], np.nan)))
            cnt = max(cnt, int(m3.sum()))
            found = found or bool((np.abs(d) == 2).any())
            if found:
                break
            near = np.where(z3, np.hypot(w3[:, 0], w3[:, 1]), 9.0)
            best = fine[np.argsort(near)[:40]]
            step /= 200
        print(
            "   (%.2f, %.1f): S1 off by %.0e, multiplier %.6f [%.6f]; orbits from N0 on the side %+d after %d periods: %d of the samples are in B, the unstable coordinate changes sign among them: %s"
            % (b, k, np.abs(S - (x, v)).max(), l[i], lu, ep, n, cnt, found)
        )
if "10" in parts:
    print("--- Table 25")
    I10 = [
        (0.38, 2.0, -0.886071, -0.513632, -0.8860647, -0.5136358, -0.800412544544, -2.165838, 3, -0.878017161289),
        (0.39, 2.0, -0.821159, -0.488277, -0.8211549, -0.4882806, -0.741250290443, -2.062065, 3, -0.821144494362),
        (0.40, 2.0, -0.763929, -0.438241, -0.7639250, -0.4382449, -0.684323137518, -2.014437, 5, -0.759164093578),
        (0.41, 2.0, -0.714274, -0.366859, -0.7142695, -0.3668629, -0.629747969286, -2.018301, 7, -0.711339936272),
        (0.38, 2.1, -0.844098, -0.364473, -0.8440938, -0.3644785, -0.732563990108, -2.171505, 3, -0.844037097528),
        (0.39, 2.1, -0.785754, -0.325336, -0.7857489, -0.3253410, -0.676031715852, -2.111754, 5, -0.778207399300),
    ]
    for b, k, lo, hi, g0, g1, ps, sl, n, y in I10:
        p = A.par(b, k)
        G = lambda s: A.gamma_orbit(p, s, 1)[0][0]
        s = np.linspace(lo, hi, 20001)
        kd = np.array([A.gamma_orbit(p, v, 1) for v in s[::40]], dtype=object)
        g = np.array([G(v) for v in s])
        r = brentq(lambda v: G(v) - v, ps - 1e-3, ps + 1e-3, xtol=1e-15)
        h = 1e-5
        d = (8 * (G(r + h) - G(r - h)) - (G(r + 2 * h) - G(r - 2 * h))) / (12 * h)
        o, _ = A.gamma_orbit(p, y, n)
        per = [m for m in range(1, n + 1) if abs(o[m - 1] - y) < 1e-6]
        print(
            "   (%.2f, %.1f): image of I [%.7f, %.7f], printed [%.7f, %.7f], inside: %s; one event sequence: %s; fixed point %.12f [%.12f], slope %.6f [%.6f]; period %d point returns within %.0e, smaller period: %s"
            % (
                b,
                k,
                g.min(),
                g.max(),
                g0,
                g1,
                bool(g.min() >= g0 - 1e-9 and g.max() <= g1 + 1e-9 and g0 > lo and g1 < hi),
                len(set(int(q[1][0]) for q in kd)) == 1,
                r,
                ps,
                d,
                sl,
                n,
                abs(o[n - 1] - y),
                per[0] != n if per else "none",
            )
        )
if "11" in parts:
    print("--- Table 26")
    T11 = [
        (0.38, 2.0, -0.7189380485, 0.5407446026, 1.7172850813, 0.449, -0.9, -0.5),
        (0.39, 2.0, -0.6603127260, 0.4812118250, 1.6180339887, -0.869, -0.8, -0.5),
        (0.40, 2.0, -0.6003845883, 0.4425287333, 1.5566385696, 0.346, -0.75, -0.45),
        (0.41, 2.0, -0.5388109248, 0.4029728774, 1.4962663084, 0.363, -0.7, -0.38),
        (0.38, 2.1, -0.6256187335, 0.4812118250, 1.6180339887, -0.660, -0.8, -0.4),
        (0.39, 2.1, -0.5658810839, 0.4421894538, 1.5561105235, 0.315, -0.75, -0.35),
    ]
    for b, k, c, h, e, lam, u, v in T11:
        p = A.par(b, k)
        G = lambda s: A.gamma_orbit(p, s, 1)[0][0]
        d = lambda s, q=2e-5: (8 * (G(s + q) - G(s - q)) - (G(s + 2 * q) - G(s - 2 * q))) / (12 * q)
        cs = brentq(d, c - 0.01, c + 0.01, xtol=1e-13)
        # kneading series of the critical orbit; the smallest zero in (0,1) is exp(-h)
        o, _ = A.gamma_orbit(p, cs, 1001000)
        eps = np.where(o[:120] > cs, 1.0, -1.0)
        th = np.cumprod(eps)
        Dt = lambda t: 1 + np.sum(th * t ** np.arange(1, 121))
        tt = np.linspace(0.5, 0.75, 5001)
        val = np.array([Dt(t) for t in tt])
        i = np.where(val[1:] * val[:-1] <= 0)[0][0]
        t0 = brentq(Dt, tt[i], tt[i + 1], xtol=1e-15)
        w = o[1000:]
        q = 1e-7
        L = np.mean([np.log(abs(G(s + q) - G(s - q)) / (2 * q)) for s in w[:300000]])
        print(
            "   (%.2f, %.1f): c* %.8f [%.10f]; h %.9f [%.10f]; growth %.9f [%.10f]; mean log slope over 300,000 points %.4f [%.3f]; the orbit is periodic of period 3 at the end: %s"
            % (b, k, cs, c, -np.log(t0), h, 1 / t0, e, L, lam, bool(abs(w[-1] - w[-4]) < 1e-9)),
            flush=True,
        )
if "13" in parts:
    print("--- Table 28")
    om = 2 * pi
    F = om**2
    b = 24.65 / F
    C = np.sqrt(1 - (pi * b / 2) ** 2)
    print(
        "   resonance 3:1: R = %.6f" % (C * (2 * pi**2 / 3 - 2)),
        "trace of the half map there",
        2 - 2 * pi**2 * C / (C * (2 * pi**2 / 3 - 2) + 2 * C),
    )
    print(
        "   2/(3 pi) = %.6f, k1(2/pi) = %.6f"
        % (
            2 / 3 / pi,
            brentq(lambda k: O.minspeed(2 / pi - 1e-12, k, O.sym(2 / pi - 1e-12, k, 1)), 0.3, 1.0, xtol=1e-12),
        )
    )
    print(
        "   sliding multipliers",
        [
            round(float(((np.sqrt(1 - (pi * q / 2) ** 2) - q) / (np.sqrt(1 - (pi * q / 2) ** 2) + q)) ** 2), 5)
            for q in (0.1, 0.2, 0.3, 0.4, 0.5)
        ],
        "beta_s %.4f" % (1 / np.sqrt(1 + pi**2 / 4)),
    )
    for q in (0.1, 0.2, 0.3, 0.4, 0.5):
        p = A.par(q, 20.0)
        s1 = np.arcsin(pi * q / 2)
        z = np.array([0.3, q * (pi / 2 - s1)])
        J = A.jac(p, z, h=1e-5)
        g_, D_ = A.regime_many(p, [z])
        print(
            "      f = %.1f, integrator: state returns within %.0e, eigenvalues" % (q, np.abs(A.Phi(p, z) - z).max()),
            np.round(np.sort(np.linalg.eigvals(J).real), 5),
            "product of the reversal factors %.5f" % D_[0],
        )
    p = A.par(0.005, 0.8)
    z, e = A.fixed(p, (0.2569718, 1.1761382))
    J = A.tangent(p, z)
    E = A.events(p, z, T)
    print(
        "   three crossings per half period: state",
        z,
        "closure %.0e, trace %.6f, rotation number %.4f, impacts per period %d at phases"
        % (e, np.trace(J), np.arccos(np.trace(J) / 2) / T, len(E) - 1),
        np.round(E[:3, 0], 5),
    )
    p = A.par(0.6, 20.0)
    z = O.state(0.6, 20.0, O.sym(0.6, 20.0, 2))
    print("   saddle at (0.6, 20):", np.sort(np.linalg.eigvals(A.tangent(p, z))))
    # symmetric formulas: agreement of the integrator with the closed form over a set of parameters
    m = 0
    for b in np.linspace(0.05, 0.6, 12):
        for k in (3.0, 5.0, 10.0, 20.0):
            for i in (1, 2):
                y = O.sym(b, k, i)
                if y[1] > 0 and O.minspeed(b, k, y) > 0.02:
                    z = O.state(b, k, y)
                    m = max(m, np.abs(A.Phi(A.par(b, k), z) - z).max())
    print("   closure of S1 and S2 over a set of parameters: %.0e" % m)
if "16" in parts:
    print("--- Table 32")
    p = A.par(0.4, 2.0)
    z = A.fixed(p, (0.10028, 0.541943))[0]
    T16 = {
        (25, 60): (22.9, 0.183, 0.347, 52.8),
        (25, 300): (23.3, 0.121, 0.319, 37.8),
        (25, 1200): (23.2, 0.100, 0.331, 30.1),
        (1000, 60): (16.2, 0.089, 0.440, 20.1),
        (1000, 300): (16.1, 0.021, 0.434, 4.8),
        (1000, 1200): (16.1, 0.008, 0.367, 2.3),
    }
    for n in (60, 300, 1200):
        X = z[0] - 0.1 + 0.2 * (np.arange(n) + 0.5) / n
        V = z[1] - 0.07 + 0.14 * (np.arange(n) + 0.5) / n
        a, b = np.meshgrid(X, V)
        fz = A.first_zero_many(p, np.c_[a.ravel(), b.ravel()], 1000).reshape(n, n)
        for N in (25, 1000):
            M = (fz >= N).astype(float)
            m = M.reshape(n // 5, 5, n // 5, 5).mean((1, 3))
            S = -np.where(
                (m > 0) & (m < 1), m * np.log(np.where(m > 0, m, 1)) + (1 - m) * np.log(np.where(m < 1, 1 - m, 1)), 0
            )
            B = (m > 0) & (m < 1)
            print(
                "   %4d periods, %4d x %4d: %.1f%%, S_b %.3f, S_bb %.3f, both %.1f%%   table"
                % (N, n, n, 100 * M.mean(), S.mean(), S[B].mean(), 100 * B.mean()),
                T16[(N, n)],
                flush=True,
            )
print("time %.0f s" % (time.time() - t00))
