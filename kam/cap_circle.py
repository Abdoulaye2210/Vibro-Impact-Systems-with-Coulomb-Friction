"""Computer-assisted proof of an invariant circle at a definite distance from an elliptic motion (the theorem on islands of
a definite size), with the a posteriori theorem of the appendix on invariant curves.

Two cases (F = omega = 1):
  A   the return map G of the asymmetric motion A at (beta, kappa) = (0.4, 2), rotation number (5 - sqrt 5)/10,
      the noble number [0; 3, 1, 1, 1, ...];
  S1  the reduced map g of the symmetric motion S1 at (0.3, 10), rotation number [0; 4, 1, 10, 1, 1, 1, ...].
Both maps are written in the canonical coordinates X = (phase, W^2/2) at the impacts on the right wall and then in
Z = S^-1 (X - X0), with a fixed matrix S (the linear normalization of the appendix on the Birkhoff coefficients times a scale) and a fixed point X0
near the motion; both are exact binary numbers, so that no property of the motion itself is used.

Step 1 (floating point): an approximate parameterization K0(theta) = sum_k c_k exp(2 pi i k theta), z = Z1 + i Z2, from
        weighted Birkhoff averages along one orbit, refined by Newton's method in 300-bit arithmetic.
Step 2 (rigorous, ball arithmetic of python-flint): the constants of the a posteriori theorem on the strip |Im theta| <= rho, the
        error F o K0 - K0(. + omega) through its discrete Fourier transform with a bound of the aliasing, the
        two inequalities of the theorem, and the area enclosed by the circle.

Run:  python3 cap_circle.py A   > ../logs/cap_circle_A.log
      python3 cap_circle.py S1  > ../logs/cap_circle_S1.log
"""

import math
import sys
import time
import numpy as np
from numba import njit
from flint import arb, acb, acb_poly, ctx, fmpq

ctx.prec = 420
PI = arb.pi()

CASES = {
    "A": dict(
        beta="0.4",
        kappa="2",
        flights=2,
        cf=[3],
        scale=0.038,
        r=(0.0362, 0.0370),
        N=16384,
        Ne=16384,
        kmax=5200,
        rho=fmpq(1, 1000),
        rhoh=fmpq(4, 1000),
        tube=fmpq(1, 10**12),
        nre=16384,
        nim=4,
        nih=4,
        star=(0.12, 0.16),
    ),
    "S1": dict(
        beta="0.3",
        kappa="10",
        flights=1,
        cf=[4, 1, 10],
        scale=1.0,
        r=(0.93, 0.965),
        N=2048,
        Ne=4096,
        kmax=700,
        rho=fmpq(10, 1000),
        rhoh=fmpq(20, 1000),
        tube=fmpq(1, 1000000),
        nre=2048,
        nim=6,
        nih=10,
        star=(0.3, 0.5),
    ),
}


# ================================================================================================ step 1: floating point
@njit(cache=True)
def f_flight(ph, W, b, k, s):
    th = 0.0
    for it in range(100000):
        u = W - s * (math.sin(ph + th) - math.sin(ph)) - b * th
        up = -s * math.cos(ph + th) - b
        d = k - (W * th + s * (math.cos(ph + th) - math.cos(ph)) + s * th * math.sin(ph) - b * th * th / 2)
        if u <= 0:
            return -1.0, 0.0
        if d < 0:
            d = 0.0
        hu = up + math.sqrt(up * up + 2 * u) if up >= 0 else 2 * u / (math.sqrt(up * up + 2 * u) - up)
        hd = 2 * d / (math.sqrt(u * u + 2 * (1 + b) * d) + u)
        st = min(hu, hd)
        if st < 1e-15 * max(1.0, th) or (hd <= hu and st < 1e-13):
            if hd <= hu:
                f = k - (W * th + s * (math.cos(ph + th) - math.cos(ph)) + s * th * math.sin(ph) - b * th * th / 2)
                th = th + f / u
                return th, W - s * (math.sin(ph + th) - math.sin(ph)) - b * th
            return -1.0, 0.0
        th += st
    return -1.0, 0.0


@njit(cache=True)
def f_map(ph, W, b, k, flights):
    th, W1 = f_flight(ph, W, b, k, 1.0)
    if th < 0:
        return 1e9, 0.0
    if flights == 1:
        return ph + th - math.pi, W1
    t1 = ph + th
    th2, W2 = f_flight(t1, W1, b, k, -1.0)
    if th2 < 0:
        return 1e9, 0.0
    return t1 + th2 - 2 * math.pi, W2


@njit(cache=True)
def f_orbit(ph, E, b, k, flights, out):
    W = math.sqrt(2 * E)
    for i in range(out.shape[0]):
        out[i, 0] = ph
        out[i, 1] = W * W / 2
        ph, W = f_map(ph, W, b, k, flights)
        if ph > 1e8:
            return i + 1
    return out.shape[0]


def f_center(case):
    b = float(case["beta"])
    k = float(case["kappa"])
    pi = math.pi
    if case["flights"] == 1:
        ph = math.asin(pi * b / 2)
        W = (k + 2 * math.cos(ph)) / pi
        return ph, W * W / 2
    K = lambda r: pi * pi * math.sin(r) / (2 * r) - 2 * math.cos(r) - 2 * r * math.sin(r)
    kA = lambda r: math.sqrt(1 - (pi * b / (2 * math.cos(r))) ** 2) * K(r)
    lo_, hi_ = 1e-9, math.acos(pi * b / 2) - 1e-9
    for _ in range(200):
        m = (lo_ + hi_) / 2
        if kA(m) > k:
            lo_ = m
        else:
            hi_ = m
    r = -(lo_ + hi_) / 2
    psi = math.asin(pi * b / (2 * math.cos(r)))
    W = pi * math.cos(psi) * math.sin(r) / (2 * r) + b * r
    return psi - r, W * W / 2


def f_normal(case):
    ph0, E0 = f_center(case)
    b = float(case["beta"])
    k = float(case["kappa"])
    h = 1e-6

    def F(p, e):
        a, w = f_map(p, math.sqrt(2 * e), b, k, case["flights"])
        return np.array([a, w * w / 2])

    m = np.column_stack([(F(ph0 + h, E0) - F(ph0 - h, E0)) / (2 * h), (F(ph0, E0 + h) - F(ph0, E0 - h)) / (2 * h)])
    ct = (m[0, 0] + m[1, 1]) / 2
    st = math.sqrt(1 - ct * ct)
    refl = m[1, 0] < 0
    if refl:
        m = np.array([[m[0, 0], -m[0, 1]], [-m[1, 0], m[1, 1]]])
    ga = math.sqrt(st / m[1, 0])
    L = np.array([[ga, (m[0, 0] - ct) * ga / st], [0, m[1, 0] * ga / st]])
    if refl:
        L = np.diag([1.0, -1.0]) @ L
    return ph0, E0, L


def noble_float(cf):
    x = (math.sqrt(5) + 1) / 2
    for a in reversed(cf):
        x = a + 1 / x
    return 1 / x


@njit(cache=True)
def f_birkhoff(z1, z2, om_hi, om_lo, ks, cr, ci):
    """Fourier coefficients of the circle by weighted Birkhoff averages; om = om_hi + om_lo, om_hi with 26 bits"""
    n = z1.shape[0]
    tot = 0.0
    for i in range(n):
        t = (i + 0.5) / n
        w = math.exp(-1.0 / (t * (1 - t)))
        tot += w
        ph = (i * om_hi) % 1.0 + (i * om_lo) % 1.0
        ph = ph % 1.0
        x = z1[i] * w
        y = z2[i] * w
        # powers of exp(-2 pi i ph) by recursion restarted from the center
        c1 = math.cos(2 * math.pi * ph)
        s1 = -math.sin(2 * math.pi * ph)
        m = ks.shape[0] // 2
        a = 1.0
        b = 0.0
        for j in range(m + 1):
            cr[m + j] += x * a - y * b
            ci[m + j] += x * b + y * a
            if j > 0:
                cr[m - j] += x * a + y * b
                ci[m - j] += -x * b + y * a
            a, b = a * c1 - b * s1, a * s1 + b * c1
    return tot


def initial_guess(case, kfit):
    ph0, E0, L = f_normal(case)
    b = float(case["beta"])
    k = float(case["kappa"])
    om = noble_float(case["cf"])
    Li = np.linalg.inv(L)

    def angle_rate(r, n=60000):
        out = np.zeros((n, 2))
        X = np.array([ph0, E0]) + L @ np.array([r, 0.0])
        m = f_orbit(X[0], X[1], b, k, case["flights"], out)
        if m < n:
            raise RuntimeError("orbit lost")
        Y = (out - np.array([ph0, E0])) @ Li.T
        d = np.diff(np.unwrap(np.arctan2(Y[:, 1], Y[:, 0]))) / (2 * math.pi)
        t = (np.arange(len(d)) + 0.5) / len(d)
        w = np.exp(-1 / (t * (1 - t)))
        return (d * w).sum() / w.sum() - om

    a, c = case["r"]
    fa = angle_rate(a)
    for _ in range(60):
        m = (a + c) / 2
        fm = angle_rate(m)
        if (fm > 0) == (fa > 0):
            a = m
        else:
            c = m
    r = (a + c) / 2
    out = np.zeros((1500000, 2))
    X = np.array([ph0, E0]) + L @ np.array([r, 0.0])
    f_orbit(X[0], X[1], b, k, case["flights"], out)
    Y = (out - np.array([ph0, E0])) @ Li.T / case["scale"]
    oh = math.floor(om * 2**26) / 2**26
    ol = om - oh
    ks = np.arange(-kfit, kfit + 1)
    cr = np.zeros(len(ks))
    ci = np.zeros(len(ks))
    tot = f_birkhoff(Y[:, 0], Y[:, 1], oh, ol, ks, cr, ci)
    return r, ph0, E0, L * case["scale"], ks, (cr + 1j * ci) / tot


# ================================================================================================ maps in ball arithmetic
def lo(x):
    return arb(x.lower())


def hi(x):
    return arb(x.upper())


def mag(x):
    """upper bound of |x| for a real or complex ball"""
    return hi(abs(x))


def mid(x):
    return acb(arb(x.real.mid()), arb(x.imag.mid())) if isinstance(x, acb) else arb(x.mid())


def root(x):
    """square root of a ball in the right half plane, with a mean value bound of the radius:
    |sqrt(m + h) - sqrt(m)| = |h|/|sqrt(m + h) + sqrt(m)| and Re sqrt(z) >= sqrt(Re z)"""
    if not isinstance(x, acb):
        return x.sqrt()
    m = mid(x)
    q = m.sqrt()
    h = x - m
    r = lo(x.real)
    if not r > 0:
        raise ValueError("root of a ball that leaves the right half plane")
    e = hi(mag(h) / (r.sqrt() + lo(q.real)))
    return q + acb(arb(0, 1) * e, arb(0, 1) * e)


def inside(Y, T):
    if isinstance(T, acb):
        Y = acb(Y)
        return T.real.contains_interior(Y.real) and T.imag.contains_interior(Y.imag)
    return T.contains_interior(Y)


class SectionMap:
    """the map in the coordinates Z, for real or complex balls"""

    def __init__(self, case, X0, S):
        self.beta = arb(case["beta"])
        self.kappa = arb(case["kappa"])
        self.flights = case["flights"]
        self.X0 = X0
        self.S = S
        d = S[0][0] * S[1][1] - S[0][1] * S[1][0]
        self.det = d
        self.Si = [[S[1][1] / d, -S[0][1] / d], [-S[1][0] / d, S[0][0] / d]]
        self.star = [None, None]  # convex sets of flight times used for uniqueness

    # ---- one flight: distance D(theta) and speed u(theta)
    def D(self, ph, W, th, s):
        return W * th + ((ph + th).cos() - ph.cos()) * s + th * ph.sin() * s - th * th * self.beta / 2 - self.kappa

    def u(self, ph, W, th, s):
        return W - ((ph + th).sin() - ph.sin()) * s - th * self.beta

    def time(self, ph, W, s, guess, rad, which):
        """enclosure of the flight time; proves existence and uniqueness of the root in guess +- rad"""
        m = guess
        phm, Wm = mid(ph), mid(W)
        for _ in range(8 if rad is None else 3):
            m = mid(m - self.D(phm, Wm, m, s) / self.u(phm, Wm, m, s))
        if rad is None:
            rad = arb(2) ** (-220)
        for _ in range(40):
            T = m + (acb(arb(0, 1) * rad, arb(0, 1) * rad) if isinstance(m, acb) else arb(0, 1) * rad)
            du = self.u(ph, W, T, s)
            if not du.real > 0:
                raise ValueError("speed not positive")
            Y = m - self.D(ph, W, m, s) / du
            if inside(Y, T):
                if self.star[which] is not None:
                    if not self.u(ph, W, self.star[which], s).real > 0:
                        raise ValueError("uniqueness of the flight time")
                    if not inside(T, self.star[which]):
                        raise ValueError("flight time outside the convex set")
                return Y
            rad = rad * 2
        raise ValueError("interval Newton for the flight time")

    def flight(self, ph, E, s, guess, rad, which, order):
        """(ph, E) -> (ph + th, u^2/2) with first (order >= 1) and second (order 2) derivatives in (ph, E)"""
        b = self.beta
        W = root(E * 2)
        th = self.time(ph, W, s, guess, rad, which)
        a = ph + th
        sa, ca, sp, cp = a.sin(), a.cos(), ph.sin(), ph.cos()
        u = W - (sa - sp) * s - th * b
        val = (a, u * u / 2)
        if order == 0:
            return th, val, None, None
        # derivatives of D(ph, W, th) = 0 and of u(ph, W, th); variables p = ph, w = W
        Dp = (sp - sa) * s + th * cp * s
        Dw = th
        Dt = u
        tp = -Dp / u
        tw = -Dw / u
        up_ = (cp - ca) * s
        ut = -ca * s - b  # partial derivatives of u
        Up = up_ + ut * tp
        Uw = 1 + ut * tw  # total derivatives of u
        # in the coordinates (ph, E): d/dE = (1/W) d/dW
        i = 1 / W
        J = [[1 + tp, tw * i], [u * Up, u * Uw * i]]
        if order == 1:
            return th, val, J, None
        # second derivatives; D_t = u, D_pt = up_, D_wt = 1, D_tt = ut
        Dpp = -ca * s + cp * s - th * sp * s
        Dpw = 0
        tpp = -(Dpp + up_ * tp * 2 + ut * tp * tp) / u
        tpw = -(Dpw + tp + up_ * tw + ut * tp * tw) / u
        tww = -(tw * 2 + ut * tw * tw) / u
        upp = (sa - sp) * s
        upt = sa * s
        utt = sa * s
        Upp = upp + upt * tp * 2 + utt * tp * tp + ut * tpp
        Upw = upt * tw + utt * tp * tw + ut * tpw
        Uww = utt * tw * tw + ut * tww
        i3 = i * i * i
        # d2/dE2 = (1/W^2) d2/dW2 - (1/W^3) d/dW
        a2 = (tpp, tpw * i, tww * i * i - tw * i3)
        e_pp = Up * Up + u * Upp
        e_pw = Up * Uw + u * Upw
        e_ww = Uw * Uw + u * Uww
        e_w = u * Uw
        E2 = (e_pp, e_pw * i, e_ww * i * i - e_w * i3)
        return th, val, J, (a2, E2)

    def __call__(self, Z, guesses, rad=None, order=0):
        """value, matrix DF and second derivatives ((F1_11, F1_12, F1_22), (F2_...)) in the coordinates Z"""
        S, Si, X0 = self.S, self.Si, self.X0
        X = [X0[0] + S[0][0] * Z[0] + S[0][1] * Z[1], X0[1] + S[1][0] * Z[0] + S[1][1] * Z[1]]
        ths = []
        th, V, J, H = self.flight(X[0], X[1], 1, guesses[0], rad, 0, order)
        ths.append(th)
        shift = PI
        if self.flights == 2:
            th, V2, J2, H2 = self.flight(V[0], V[1], -1, guesses[1], rad, 1, order)
            ths.append(th)
            if order >= 1:
                if order == 2:
                    HH = []
                    for c in range(2):
                        h11, h12, h22 = H2[c]
                        q = []
                        for p, r in ((0, 0), (0, 1), (1, 1)):
                            v = (
                                h11 * J[0][p] * J[0][r]
                                + h12 * (J[0][p] * J[1][r] + J[1][p] * J[0][r])
                                + h22 * J[1][p] * J[1][r]
                            )
                            idx = p + r
                            v = v + J2[c][0] * H[0][idx] + J2[c][1] * H[1][idx]
                            q.append(v)
                        HH.append(tuple(q))
                    H = HH
                J = [[J2[p][0] * J[0][q] + J2[p][1] * J[1][q] for q in range(2)] for p in range(2)]
            V = V2
            shift = 2 * PI
        Y = [V[0] - shift - X0[0], V[1] - X0[1]]
        val = [Si[0][0] * Y[0] + Si[0][1] * Y[1], Si[1][0] * Y[0] + Si[1][1] * Y[1]]
        if order == 0:
            return val, None, None, ths
        JS = [[J[p][0] * S[0][q] + J[p][1] * S[1][q] for q in range(2)] for p in range(2)]
        M = [[Si[p][0] * JS[0][q] + Si[p][1] * JS[1][q] for q in range(2)] for p in range(2)]
        if order == 1:
            return val, M, None, ths
        HS = []
        for c in range(2):
            h11, h12, h22 = H[c]
            q = []
            for p, r in ((0, 0), (0, 1), (1, 1)):
                q.append(
                    h11 * S[0][p] * S[0][r] + h12 * (S[0][p] * S[1][r] + S[1][p] * S[0][r]) + h22 * S[1][p] * S[1][r]
                )
            HS.append(q)
        H2_ = [[Si[c][0] * HS[0][j] + Si[c][1] * HS[1][j] for j in range(3)] for c in range(2)]
        return val, M, H2_, ths


# ================================================================================================ Fourier tools
def grid(coeffs, N, shift=None):
    """values at theta_j = j/N (or j/N + shift) of sum_k c_k e^{2 pi i k theta}; coeffs: dict k -> acb"""
    a = [acb(0)] * N
    for k, c in coeffs.items():
        if shift is not None:
            c = c * acb(0, 2 * PI * k * shift).exp()
        a[k % N] = a[k % N] + c
    v = acb.dft(a, inverse=True)
    return [x * N for x in v]


def transform(vals):
    N = len(vals)
    v = acb.dft(vals)
    return [x / N for x in v]


def noble(cf):
    x = (arb(5).sqrt() + 1) / 2
    for a in reversed(cf):
        x = a + 1 / x
    return 1 / x


def bracket(a, b):
    return a[0] * b[1] - a[1] * b[0]


# ================================================================================================ Newton's method (step 1)
def refine(F, c, om, N, kmax, guesses, steps):
    """quasi-Newton iteration of the a posteriori theorem with 300-bit numbers (no error control: only midpoints are kept)"""
    for it in range(steps):
        z = grid(c, N)
        zp = grid({k: v * acb(0, 2 * PI * k) for k, v in c.items()}, N)
        zs = grid(c, N, om)
        zps = grid({k: v * acb(0, 2 * PI * k) for k, v in c.items()}, N, om)
        eta1 = []
        eta2 = []
        tt = []
        fr = []
        emax = 0.0
        g = list(guesses)
        for j in range(N):
            Z = [mid(z[j].real), mid(z[j].imag)]
            Kp = [mid(zp[j].real), mid(zp[j].imag)]
            Zs = [mid(zs[j].real), mid(zs[j].imag)]
            Kps = [mid(zps[j].real), mid(zps[j].imag)]
            V, M, _, ths = F(Z, g, order=1)
            g = [mid(t) for t in ths]
            q = Kp[0] * Kp[0] + Kp[1] * Kp[1]
            Nn = [-Kp[1] / q, Kp[0] / q]
            qs = Kps[0] * Kps[0] + Kps[1] * Kps[1]
            Ns = [-Kps[1] / qs, Kps[0] / qs]
            e = [V[0] - Zs[0], V[1] - Zs[1]]
            emax = max(emax, abs(float(e[0])), abs(float(e[1])))
            DN = [M[0][0] * Nn[0] + M[0][1] * Nn[1], M[1][0] * Nn[0] + M[1][1] * Nn[1]]
            eta1.append(acb(mid(-bracket(e, Ns))))
            eta2.append(acb(mid(-bracket(Kps, e))))
            tt.append(mid(bracket(DN, Ns)))
            fr.append((Z, Kp, Nn))
        print("   Newton step %d: error %.2e, average of t %.6f" % (it, emax, float(sum(tt, arb(0)) / N)))
        stop = emax < 1e-95 or (it > 0 and emax > last / 10)
        last = emax
        sys.stdout.flush()

        def solve(rhs):
            h = transform(rhs)
            out = [acb(0)] * N
            for k in range(-(N // 2) + 1, N // 2):
                if k and abs(k) <= kmax:
                    out[k % N] = mid(h[k % N] / (1 - acb(0, 2 * PI * k * om).exp()))
            return [mid((x * N).real) for x in acb.dft(out, inverse=True)]

        x2 = solve(eta2)
        T = sum(tt, arb(0)) / N
        cst = (sum((e.real for e in eta1), arb(0)) / N - sum((t * x for t, x in zip(tt, x2)), arb(0)) / N) / T
        x2 = [mid(x + cst) for x in x2]
        x1 = solve([acb(mid(e.real - t * x)) for e, t, x in zip(eta1, tt, x2)])
        new = []
        for (Z, Kp, Nn), a, b in zip(fr, x1, x2):
            new.append(acb(mid(Z[0] + Kp[0] * a + Nn[0] * b), mid(Z[1] + Kp[1] * a + Nn[1] * b)))
        h = transform(new)
        c = {k: mid(h[k % N]) for k in range(-kmax, kmax + 1)}
        if stop:
            break
    return c


# ================================================================================================ rigorous part
UN = acb(arb(0, 1), arb(0, 1))
HALF = arb(1) / 2


class Circle:
    """K0 and its continuation to a strip: z(theta) = sum c_k e(k theta), zt(theta) = sum conj(c_-k) e(k theta),
    e(x) = exp(2 pi i x), K0 = ((z + zt)/2, (z - zt)/(2i)).  On a box with center m, z is enclosed by its Taylor
    polynomial of degree two at m and a bound of the third derivative on the strip; the values at the centers of a
    row of boxes are computed with one discrete Fourier transform each."""

    def __init__(self, c, q):
        self.c = c
        self.K = max(c)
        self.t = {k: c[-k].conjugate() for k in c}
        self.third = hi(
            sum((mag(v) * (2 * PI * abs(k)) ** 3 * (2 * PI * abs(k) * q).exp() for k, v in c.items()), arb(0))
        )

    def row(self, n, y, shift=None, order=2):
        """values of z, zt and of their derivatives at theta = (2i + 1)/(2n) + shift + i y, i = 0, ..., n - 1"""
        sh = arb(fmpq(1, 2 * n)) + (0 if shift is None else shift)
        fac = {k: acb(-2 * PI * k * y, 2 * PI * k * sh).exp() for k in self.c}
        out = []
        for co in (self.c, self.t):
            for d in range(order + 1):
                a = [acb(0)] * n
                for k, v in co.items():
                    if d and k == 0:
                        continue
                    a[k % n] = a[k % n] + v * fac[k] * (acb(0, 2 * PI * k) ** d if d else 1)
                w = acb.dft(a, inverse=True)
                out.append([x * n for x in w])
        return out

    def box(self, row, i, dx, dy):
        """K0, K0', z', zt' on the box |Re theta - m| <= dx, |Im theta - y| <= dy around the i-th center"""
        d = acb(arb(0, dx), arb(0, dy))
        h = hi((arb(dx) ** 2 + arb(dy) ** 2).sqrt())
        T = self.third
        r0 = UN * hi(T * h * h * h / 6)
        r1 = UN * hi(T * h * h / 2)
        z = row[0][i] + d * (row[1][i] + d * row[2][i] * HALF) + r0
        dz = row[1][i] + d * row[2][i] + r1
        zt = row[3][i] + d * (row[4][i] + d * row[5][i] * HALF) + r0
        dzt = row[4][i] + d * row[5][i] + r1
        return [(z + zt) * HALF, (z - zt) * acb(0, -HALF)], [(dz + dzt) * HALF, (dz - dzt) * acb(0, -HALF)], dz, dzt


def validate(name, case, F, c, om, gamma, guesses):
    t00 = time.time()
    N = case["Ne"]
    rho = arb(case["rho"])
    rhoh = arb(case["rhoh"])
    tube = arb(case["tube"])
    n = case["nre"]
    C = Circle(c, rhoh)
    K = C.K
    e2 = lambda k, q: (2 * PI * abs(k) * q).exp()
    norm1 = lambda q, p: hi(sum((mag(v) * (2 * PI * abs(k)) ** p * e2(k, q) for k, v in c.items()), arb(0)))
    kap0 = norm1(rho, 1)  # sup of |z'|, |zt'| on the strip, hence of |K0'| (max norm)
    k0 = norm1(arb(0), 0)
    k1 = norm1(arb(0), 1)
    print(
        "  Fourier modes |k| <= %d, grid %d, strip rho = %s, larger strip %s, tube r = %s"
        % (K, N, case["rho"], case["rhoh"], case["tube"])
    )
    print("  sup |K0'| <= %s on the strip" % kap0.str(8))
    # ---- convex sets that contain all flight times: found by sampling, then verified on every box
    samples = [[], []]
    g = list(guesses)
    for z in grid(c, 1024):
        _, _, _, ths = F([mid(z.real), mid(z.imag)], g, order=0)
        g = [mid(t) for t in ths]
        for w, t in enumerate(ths):
            samples[w].append(float(t))
    mr, mi = case["star"]
    F.star = [
        None if not s else acb(arb((min(s) + max(s)) / 2, (max(s) - min(s)) / 2 + mr), arb(0, mi)) for s in samples
    ]
    print(
        "  convex sets of flight times: %s"
        % ", ".join("[%.4f, %.4f] + i[-%.2f, %.2f]" % (min(s) - mr, max(s) + mr, mi, mi) for s in samples if s)
    )

    def guess_at(x):
        i = int(x * 1024) % 1024
        return [s[i] for s in samples if s]

    dx = 1 / (2 * n) * (1 + 1e-12)
    # ---- bounds of DF, D2F on the tube around K0(strip), and of K0'.K0' from below; only Im >= 0 is needed because
    #      K0 and F are real on real points
    a = arb(0)
    b = arb(0)
    m2 = None
    cnt = 0
    nim = case["nim"]
    for j in range(nim):
        y = rho * (2 * j + 1) / (2 * nim)
        dy = float((rho / (2 * nim)).upper()) * (1 + 1e-12)
        row = C.row(n, y)
        for i in range(n):
            Kb, Kp, dz, dzt = C.box(row, i, dx, dy)
            Z = [Kb[0] + UN * tube, Kb[1] + UN * tube]
            _, M, H, _ = F(Z, [acb(t) for t in guess_at((i + 0.5) / n)], rad=arb("0.001"), order=2)
            a = a.max(mag(M[0][0]) + mag(M[0][1])).max(mag(M[1][0]) + mag(M[1][1]))
            for q in range(2):
                b = b.max(mag(H[q][0]) + 2 * mag(H[q][1]) + mag(H[q][2]))
            q = lo(abs(dz)) * lo(abs(dzt))  # |K0'.K0'| = |z' zt'|
            m2 = q if m2 is None else m2.min(q)
            cnt += 1
    a = hi(a)
    b = hi(b)
    m2 = lo(m2)
    print(
        "  on the tube: |DF| <= %s, |D2F| <= %s; |K0'.K0'| >= %s  (%d boxes, %.0f s)"
        % (a.str(6), b.str(6), m2.str(6), cnt, time.time() - t00)
    )
    sys.stdout.flush()
    if not m2 > 0:
        print("  FAILED: K0'.K0' not bounded away from zero")
        return False
    # ---- crude bound of the error on the larger strip, which also proves that F o K0 is analytic there
    Mh = arb(0)
    cnt = 0
    nih = case["nih"]
    for j in range(nih):
        y = rhoh * (2 * j + 1) / (2 * nih)
        dy = float((rhoh / (2 * nih)).upper()) * (1 + 1e-12)
        row = C.row(n, y)
        rs = C.row(n, y, om)
        for i in range(n):
            Kb, _, _, _ = C.box(row, i, dx, dy)
            Ks, _, _, _ = C.box(rs, i, dx, dy)
            V, _, _, _ = F(Kb, [acb(t) for t in guess_at((i + 0.5) / n)], rad=arb("0.001"), order=0)
            Mh = Mh.max(mag(V[0] - Ks[0])).max(mag(V[1] - Ks[1]))
            cnt += 1
    Mh = hi(Mh)
    print(
        "  crude bound of the error on the larger strip: %s  (%d boxes, %.0f s)" % (Mh.str(5), cnt, time.time() - t00)
    )
    sys.stdout.flush()
    # ---- error on the strip rho from the discrete Fourier transform
    z = grid(c, N)
    zs = grid(c, N, om)
    e1 = []
    e2_ = []
    smax = 0.0
    for j in range(N):
        V, _, _, _ = F([z[j].real, z[j].imag], [arb(t) for t in guess_at(j / N)], order=0)
        e1.append(acb(V[0] - zs[j].real))
        e2_.append(acb(V[1] - zs[j].imag))
        smax = max(smax, float(mag(e1[-1])), float(mag(e2_[-1])))
    eps = arb(0)
    q = (-2 * PI * rhoh).exp()
    for comp in (e1, e2_):
        h = transform(comp)
        s = arb(0)
        for k in range(-(N // 2), N // 2):
            alias = 2 * Mh * q ** (N - abs(k)) / (1 - q**N)
            s = s + (mag(h[k % N]) + alias) * e2(k, rho)
        d = (-2 * PI * (rhoh - rho)).exp()
        s = s + 2 * Mh * d ** (N // 2) / (1 - d)
        eps = eps.max(hi(s))
    eps = hi(eps)
    print("  error: %.2e on the grid; norm on the strip rho <= %s" % (smax, eps.str(4)))
    # ---- average of t over the circle: enclosure on boxes of the real line
    nb = 4 * n
    tav = arb(0)
    row = C.row(nb, arb(0))
    rs = C.row(nb, arb(0), om)
    dxb = 1 / (2 * nb) * (1 + 1e-12)
    re = lambda v: [v[0].real, v[1].real]
    for i in range(nb):
        Kb, Kp, _, _ = C.box(row, i, dxb, 0.0)
        _, Kps, _, _ = C.box(rs, i, dxb, 0.0)
        Kb, Kp, Kps = re(Kb), re(Kp), re(Kps)
        _, M, _, _ = F(Kb, [arb(t) for t in guess_at((i + 0.5) / nb)], rad=arb("0.0001"), order=1)
        q = Kp[0] * Kp[0] + Kp[1] * Kp[1]
        Nn = [-Kp[1] / q, Kp[0] / q]
        qs = Kps[0] * Kps[0] + Kps[1] * Kps[1]
        Ns = [-Kps[1] / qs, Kps[0] / qs]
        DN = [M[0][0] * Nn[0] + M[0][1] * Nn[1], M[1][0] * Nn[0] + M[1][1] * Nn[1]]
        tav = tav + bracket(DN, Ns) / nb
    print("  average of t in %s  (%.0f s)" % (tav.str(6), time.time() - t00))
    sys.stdout.flush()
    # ---- the flights that start on the circle are real flights: positive speed until the wall is reached
    ok_real = True
    smin = None
    row = C.row(n, arb(0))
    for i in range(n):
        Kb, _, _, _ = C.box(row, i, dx, 0.0)
        Z = [Kb[0].real + arb(0, 1) * tube, Kb[1].real + arb(0, 1) * tube]
        X = [F.X0[0] + F.S[0][0] * Z[0] + F.S[0][1] * Z[1], F.X0[1] + F.S[1][0] * Z[0] + F.S[1][1] * Z[1]]
        g = [arb(t) for t in guess_at((i + 0.5) / n)]
        ph, E = X
        s = 1
        for fl in range(F.flights):
            W = root(E * 2)
            th1 = F.time(ph, W, s, g[fl], arb("0.001"), fl)
            # smallest speed: end points and critical points cos(ph + t) = -s beta of the speed
            cand = [W, F.u(ph, W, th1, s)]
            cc = (-s * F.beta).acos()
            for m_ in range(-2, 4):
                for v in (cc + 2 * m_ * PI, -cc + 2 * m_ * PI):
                    t = v - ph
                    if not (t < 0 or t > th1):
                        cand.append(F.u(ph, W, t, s))
            m = min((lo(q) for q in cand), key=float)
            smin = m if smin is None else smin.min(m)
            ok_real = ok_real and (m > 0)
            ph, E, s = ph + th1, cand[1] * cand[1] / 2, -s
    print("  speed of the motions near the circle >= %s: %s" % (smin.str(5), ok_real))
    # ---- constants of the a posteriori theorem
    r = tube
    mt = lo(m2 - 4 * kap0 * r - 2 * r * r)
    if not mt > 0:
        print("  FAILED: tube too large")
        return False
    kap1 = hi(kap0 + r)
    nu = hi(kap1 / mt)
    nr = hi(r / mt + kap0 * (4 * kap0 * r + 2 * r * r) / (m2 * mt))
    s_inv = lo(abs(tav)) - hi(2 * b * r * nu * nu + 4 * a * nu * nr)
    if not s_inv > 0:
        print(
            "  FAILED: twist not bounded below (%s, variation %s)"
            % (tav.str(5), hi(2 * b * r * nu * nu + 4 * a * nu * nr).str(5))
        )
        return False
    s = hi(1 / s_inv)
    tb = hi(2 * a * nu * nu)
    d0 = rho / 12
    cd = hi(1 / (8 * PI * PI * gamma * d0 * d0))
    X2 = hi(2 * kap1 * cd * (1 + s * tb) + 2 * s * nu)
    X1 = hi(cd * (2 * nu + tb * X2))
    Dd = hi(kap1 * X1 + nu * X2)
    Y = hi((nu + X1 + tb * X2) / d0 + b * Dd * Dd / 2)
    i1 = hi(512 * Y * eps)
    i2 = hi(2 * Dd * eps / (r * d0))
    print(
        "  constants: kappa_1 = %s, nu = %s, t_bar = %s, s = %s, gamma = %s"
        % (kap1.str(6), nu.str(6), tb.str(6), s.str(6), gamma.str(6))
    )
    print("             D = %s, Y = %s" % (Dd.str(4), Y.str(4)))
    print(
        "  inequalities of the a posteriori theorem: 512 Y eps <= %s, 2 D eps/(r delta_0) <= %s"
        % (i1.str(3), i2.str(3))
    )
    good = (i1 < 1) and (i2 < 1) and ok_real
    dist = hi(2 * Dd * eps)
    distp = hi(dist / d0)
    # ---- area enclosed, in the coordinates (phase, W^2/2); it equals the area in the plane (x, v) at a fixed time
    A0 = PI * abs(sum((v * v.conjugate() * k for k, v in c.items()), acb(0)).real)
    err = dist * kap1 + k0 * distp + dist * distp
    area = (A0 + arb(0, 1) * err) * abs(F.det)
    # winding number: |z| > dist on the circle
    zmin = None
    for x in grid(c, N):
        v = lo(abs(x)) - hi(k1 / (2 * N))
        zmin = v if zmin is None else zmin.min(v)
    # the term k = 1 dominates the sum of the other terms, so K0 winds once around 0, and so does every curve closer than |K0|
    rest = hi(sum((mag(v) for k, v in c.items() if k != 1), arb(0)))
    one = lo(mag(c[1]))
    print(
        "  distance between the invariant circle and K0 <= %s; |K0| >= %s on the circle" % (dist.str(3), zmin.str(4))
    )
    print(
        "  winding number one: sum of |c_k|, k != 1, is at most %s, and |c_1| >= %s: %s"
        % (rest.str(4), one.str(4), bool(rest < one))
    )
    print("  area enclosed by the invariant circle: %s" % area.str(12))
    print(
        "  invariant circle proved: %s  (total %.0f s)"
        % (good and bool(zmin > dist) and bool(rest < one), time.time() - t00)
    )
    return good


def save(name, c, g):
    """approximate circle: Fourier coefficients to 120 digits and the flight times used as first guesses"""
    with open("../data/circle_%s.txt" % name, "w") as f:
        f.write(
            "# k, Re c_k, Im c_k of the approximate circle of cap_circle.py, case %s; first line: flight times\n"
            % name
        )
        f.write(" ".join(t.str(40, radius=False) for t in g) + "\n")
        for k in sorted(c):
            f.write("%d %s %s\n" % (k, c[k].real.str(120, radius=False), c[k].imag.str(120, radius=False)))


def load(name):
    c = {}
    with open("../data/circle_%s.txt" % name) as f:
        f.readline()
        g = [mid(arb(t)) for t in f.readline().split()]
        for l in f:
            k, a, b = l.split()
            c[int(k)] = mid(acb(arb(a), arb(b)))
    return c, g


if __name__ == "__main__":
    name = sys.argv[1]
    case = CASES[name]
    print(
        "case %s: (beta, kappa) = (%s, %s), ball arithmetic with %d bits"
        % (name, case["beta"], case["kappa"], ctx.prec)
    )
    om = noble(case["cf"])
    A = max(case["cf"][1:] + [1])
    gamma = arb(1) / (A + 2)  # |k omega - m| >= gamma/|k|
    gamma = lo(gamma.min(om))  # k = 1 in the first interval of the continued fraction
    print("  rotation number omega = %s, |k omega - m| >= %s/|k|" % (om.str(20), gamma.str(6)))
    ph0, E0, L = f_normal(case)
    S = L * case["scale"]
    X0 = [arb(ph0), arb(E0)]
    Sb = [[arb(float(S[i, j])) for j in range(2)] for i in range(2)]
    F = SectionMap(case, X0, Sb)
    if len(sys.argv) > 2 and sys.argv[2] == "newton":
        r, _, _, _, ks, cf = initial_guess(case, min(700, case["kmax"]))
        print("  initial circle: r = %.10f, largest coefficient %.6f" % (r, abs(cf).max()))
        # keep the coefficients above the rounding noise of the averages; Newton's method produces the others
        big = {int(k): abs(v) for k, v in zip(ks, cf)}
        top = max(big)
        cut = top
        for k in range(1, top - 12):
            if all(max(big[k + i], big[-k - i]) < 2e-13 for i in range(12)):
                cut = k
                break
        print("  coefficients kept for the start of Newton's method: |k| <= %d" % cut)
        c = {int(k): acb(float(v.real), float(v.imag)) for k, v in zip(ks, cf) if abs(k) <= cut}
        W0 = math.sqrt(2 * E0)
        t1, W1 = f_flight(ph0, W0, float(case["beta"]), float(case["kappa"]), 1.0)
        g = [arb(t1)]
        if case["flights"] == 2:
            g.append(arb(f_flight(ph0 + t1, W1, float(case["beta"]), float(case["kappa"]), -1.0)[0]))
        c = refine(F, c, om, case["N"], case["kmax"], g, 8)
        save(name, c, g)
    c, g = load(name)
    validate(name, case, F, c, om, gamma, g)
