"""The tests (1) to (6) of the integrator (Appendix S.1, comparison with the published study in Appendix S.2).

Run:  python3 checks.py"""

import math

import asym_closed as ac
import numpy as np
import vio
from chat_basin import end_time
from grid import centers
from numba import njit, prange
from scipy.integrate import quad

PI = math.pi


def test1():
    print("(1) symmetric motions")
    worst = [0.0, 0.0]
    pts = [(0.4, 2), (0.55, 2), (0.6, 20), (0.3, 10), (0.3, 50)] + [(b, 2) for b in (0.467, 0.48, 0.55, 0.62, 0.636)]
    for b, k in pts:
        for j in (1, 2):
            z = ac.state_S(b, k, j)
            y, D, free = vio.dstrobe(vio.par(b, k), z)
            e, t = abs(y - z).max(), D[0, 0] + D[1, 1]
            r = abs(t / ac.trace_S(b, k, j) - 1)
            assert free and e < 1e-13 and r < 1e-12
            worst = [max(worst[0], e), max(worst[1], r)]
            if (b, k) == (0.4, 2):
                print(
                    "    S%d at the reference point: (%.9f, %.9f), error %.0e, trace %.10f, closed form %.10f"
                    % (j, *z, e, t, ac.trace_S(b, k, j))
                )
    print("    all points: errors at most %.1e, traces to relative %.1e" % tuple(worst))
    for j, bs in ((1, (0.2, 0.4, 0.6)), (2, (0.2, 0.4, 0.56, 0.60, 0.63))):
        for b in bs:
            k0 = (ac.kappa_1, ac.kappa_2)[j - 1](b)
            up = vio.dstrobe(vio.par(b, k0 + 2e-4), ac.state_S(b, k0 + 2e-4, j))[2]
            k = k0 - 2e-4
            speed = k + 2 * (3 - 2 * j) * ac.C(b)
            down = speed > 0 and vio.dstrobe(vio.par(b, k), ac.state_S(b, k, j))[2]
            assert up and not down
    print(
        "    existence curves: at all eight points the motion is zero-free at the threshold + 2e-4 and not at the threshold - 2e-4"
    )


def test2():
    r = ac.rho_of(0.4, 2.0)
    p = vio.par(0.4, 2.0)
    z = vio.newton(p, (0.1, 0.54))
    ev = [q for q in vio.events(p, 0.0, z, 2 * PI) if q[1] in (vio.RIGHT, vio.LEFT)]
    ph, end = ev[0][0], ev[1][0]
    y, D, _ = vio.dstrobe(p, z)
    print(
        "(2) the motion A from Newton's method: phi = %.12f, delta = %.12f, W = %.10f, trace %.12f"
        % (ph, end - ph, ev[0][3], D[0, 0] + D[1, 1])
    )
    c = ac.motion(0.4, -r)
    print(
        "    closed form:                       phi = %.12f, delta = %.12f, W = %.10f, trace %.12f"
        % (c[0], c[1], c[2], ac.trace(0.4, r))
    )
    print("    sum rule sin(phi) - sin(phi + delta) - 0.4 pi = %.0e" % (math.sin(ph) - math.sin(end) - 0.4 * PI))


def regime(n):
    if n[vio.CHATTER] or n[vio.WALL]:
        return "d"
    return "c" if n[vio.REST] else ("b" if n[vio.REVERSAL] else "a")


def difference(p, z, h):
    """central difference of Phi, with the pattern of events at the shifted points"""
    M, pat = np.empty((2, 2)), []
    for j in (0, 1):
        e = np.zeros(2)
        e[j] = h
        a, b = vio.flow(p, 0.0, z + e, 2 * PI), vio.flow(p, 0.0, z - e, 2 * PI)
        M[:, j] = (a[0] - b[0]) / (2 * h)
        pat += [tuple(a[2][:6]), tuple(b[2][:6])]
    return M, pat


def action(p, z, n=400):
    """the action of the zero-free motion from z, by Gauss quadrature between the impacts, with Q(0) = q(z)"""
    l, r, f = p[3], p[4], p[2]
    t = [0.0] + [q[0] for q in vio.events(p, 0.0, z, 2 * PI)] + [2 * PI]
    R = r - l
    x, v = z
    Q = (x - l) if v > 0 else 2 * R - (x - l)
    s = 0.0
    for a, b in zip(t, t[1:]):
        X = lambda q, a=a, x=x, v=v: x + vio.displacement(1.0, 1.0, f, 1 if v > 0 else -1, a, v, q)
        V = lambda q, a=a, v=v: vio.velocity(1.0, 1.0, f, 1 if v > 0 else -1, a, v, q)
        L = lambda q, X=X, V=V, Q=Q, x=x: 0.5 * V(q) ** 2 + math.cos(q) * (X(q) - l) - f * (Q + abs(X(q) - x))
        s += quad(L, a, b, epsabs=1e-13, epsrel=1e-13)[0]
        Q += abs(X(b) - x)
        x, v = (r if v > 0 else l), -V(b)
    return s


def test3():
    p, rng = vio.par(0.4, 2.0), np.random.default_rng(5)
    count, worst = {"a": 0, "b": 0, "c": 0}, {"a": 0.0, "b": 0.0, "c": 0.0}
    exact, hits = [], set()
    while min(count.values()) < 40 or len(exact) < 30:
        z = np.array([rng.uniform(-1, 1), rng.uniform(-2.2, 2.2)])
        y, D, n = vio.flow(p, 0.0, z, 2 * PI)
        g = regime(n)
        if g == "d":
            continue
        # three steps and one extrapolation; states with an event close by are left out
        ok, q = True, []
        for h in (2e-5, 1e-5):
            M, pat = difference(p, z, h)
            ok &= all(t == tuple(n[:6]) for t in pat)
            q.append(M)
        size = abs(D).max()
        if not ok or size > 40 or n[7] < 0.05 or size < 1e-3:
            continue
        M = (4 * q[1] - q[0]) / 3
        if count[g] < 40:
            count[g] += 1
            worst[g] = max(worst[g], abs(M - D).max() / size)
        if g == "a" and len(exact) < 30 and n[0] + n[1] >= 2:
            h = 1e-5
            dS = np.array(
                [
                    (
                        8 * (action(p, z + h * e) - action(p, z - h * e))
                        - (action(p, z + 2 * h * e) - action(p, z - 2 * h * e))
                    )
                    / (12 * h)
                    for e in np.eye(2)
                ]
            )
            # Phi^*(v dx) - v dx in the coordinates of the state
            form = y[1] * D[0] - np.array([z[1], 0.0])
            exact.append(abs(form - dS).max() / max(1.0, abs(form).max()))
            hits.add(int(n[0] + n[1]))
    print(
        "(3) derivatives at 40 random states of the regimes (a), (b), (c): relative difference from central differences at most %.1e, %.1e, %.1e"
        % tuple(worst.values())
    )
    print(
        "    exactness at 30 zero-free states with %s impacts: relative error at most %.1e"
        % (" or ".join(str(h) for h in sorted(hits)), max(exact))
    )


def test4():
    p = vio.par(0.4, 2.0)
    ev = vio.events(p, -1.1, (0.95, 0.30), 2.0)
    w = [abs(q[3]) for q in ev if q[1] == vio.RIGHT]
    c = math.cos(end_time(*[(q[0], abs(q[3])) for q in ev if q[1] == vio.RIGHT][-1], 0.4))
    print(
        "(4) accumulation of impacts: ratios %.6f, %.6f, limit %.6f"
        % (w[-4] / w[-5], w[-3] / w[-4], math.sqrt((c - 0.4) / (c + 0.4)))
    )
    bad = 0.0
    for b in (0.1, 0.2, 0.3, 0.4, 0.5):
        q = vio.par(b, 10.0)
        z = np.array([0.0, b * (PI / 2 - math.asin(PI * b / 2))])
        D = vio.flow(q, 0.0, z, 2 * PI)[1]
        bad = max(bad, abs(np.linalg.det(D) / ((ac.C(b) - b) / (ac.C(b) + b)) ** 2 - 1))
    print(
        "    multipliers of the sliding family at beta = 0.1, ..., 0.5: relative difference from the closed form at most %.0e"
        % bad
    )


@njit(cache=True, parallel=True)
def two_periods(p, xs, vs):
    """number of states with a velocity zero in the first period and none in the second"""
    T = 2 * math.pi / p[1]
    s = 0
    for i in prange(len(vs)):
        D, n, log = np.zeros((2, 2)), np.zeros(8), np.zeros((0, 4))
        for j in range(len(xs)):
            n[6] = n[7] = 1e300
            x, v, _ = vio.core(p, 0.0, xs[j], vs[i], T, D, n, log)
            if n[6] < 1e299:
                n[6] = 1e300
                vio.core(p, 0.0, x, v, T, D, n, log)
                s += n[6] > 1e299
    return s


def test6():
    print("(6) numbers of the published study")
    # their formula (7): the symmetric solutions with the phase psi = arcsin(pi f / (2 F)) - pi
    worst = 0.0
    for F, f, w, R in ((1.0, 0.4, 1.0, 2.0), (1.0, 0.6, 1.0, 20.0), (1.0, 0.05, 2 * PI, 2.0)):
        p = vio.params(F, w, f, -R / 2, R / 2)
        for j in (1, 2):
            ph = math.asin(PI * f / (2 * F))
            ph = ph if j == 1 else PI - ph
            W = R * w / PI + 2 * F * math.cos(ph) / (PI * w)
            z = np.array(
                [R / 2 + vio.displacement(F, w, f, 1, ph / w, W, 0.0), vio.velocity(F, w, f, 1, ph / w, W, 0.0)]
            )
            worst = max(worst, abs(vio.strobe(p, z) - z).max())
    print("    symmetric motions at their three parameter sets return with errors at most %.0e" % worst)
    t = ac.trace_S(0.6, 20.0, 2)
    m = 0.5 * (t + math.sqrt(t * t - 4))
    print("    saddle at (0.6, 20): multipliers %.6f and %.6f" % (1 / m, m))
    # resonance 3:1 of S1 for omega = 2 pi, F = omega^2, f = 24.65: trace of D sigma equal to -1
    b = 24.65 / (4 * PI * PI)
    k = (2 * PI**2 / 3 - 2) * ac.C(b)
    print("    resonance 3:1 at R = %.6f; frequency omega/3 needs f <= 2 F/(3 pi) = %.6f F" % (k, 2 / (3 * PI)))
    for name, p, vmax, nx, nv in (
        ("reference point, |v| <= 2.5", vio.par(0.4, 2.0), 2.5, 1000, 1250),
        (
            "Figure 5(c), omega = 2 pi, R = 2, f = 0.05, |v| <= 6",
            vio.params(1.0, 2 * PI, 0.05, -1.0, 1.0),
            6.0,
            1000,
            1200,
        ),
        ("Figure 3(f), omega = 1, R = 20, f = 0.6, |v| <= 6", vio.par(0.6, 20.0), 6.0, 241, 240),
    ):
        s = two_periods(p, centers(p[3], p[4], nx), centers(-vmax, vmax, nv))
        print(
            "    velocity zero in the first period and none in the second: %.3f percent of %d states (%s)"
            % (100 * s / (nx * nv), nx * nv, name)
        )


def main():
    test1()
    test2()
    test3()
    test4()
    print("(5) twist: see twist_sym.py and twist_A.py")
    test6()


if __name__ == "__main__":
    main()
