"""Interpolating Hamiltonian of the reduced map near an odd resonance, exact.

The reduced map in the canonical variables (phi, P) with
E = kappa^2/(2 L^2) - kappa^(3/2) P/L, L = k pi, h = kappa^(-1/2), is
    phi' = phi + Theta,
    P'   = P - h r w - (L h^3/2) w^2,   r = sqrt(1 - 2 L h P),
    w    = sin(phi + Theta) + sin(phi) - b (L + Theta),
where Theta solves the flight equation
    r (L + Theta)/L + h^2 [(L + Theta) sin phi - cos(phi + Theta) - cos phi
                           - (b/2)(L + Theta)^2] = 1 .
The program expands the map in powers of h and finds polynomials H_0, ..., H_4
in P, sin phi, cos phi, b, L (and phi in H_0) such that the time-h map of the
Hamiltonian H_0 + h H_1 + ... + h^4 H_4 agrees with the map up to O(h^6).
All computations are in the polynomial ring Q[P, s, c, b, L, f] modulo
s^2 + c^2 = 1, where s = sin phi, c = cos phi, f = phi.  It then checks
  - the formulas for H_1, H_2 in the paper,
  - {K, H_0} = H_1 and the normal form of H_2 + {H_1, K}/2,
  - the parity H_j(phi, -P) = (-1)^j H_j(phi, P).
"""

from sympy import QQ, ring

R, P, s, c, b, L, f = ring("P,s,c,b,L,f", QQ)
N = 6  # powers of h that are kept: h^0, ..., h^(N-1)
REL = s**2 + c**2 - 1


def red(p):
    return p.rem([REL]) if p else p


class Ser:
    """power series in h with coefficients in the ring (or in the fraction ring in L, kept polynomial)"""

    def __init__(self, a):
        self.a = (list(a) + [R(0)] * N)[:N]

    def __add__(self, o):
        o = o if isinstance(o, Ser) else Ser([R(o)])
        return Ser([x + y for x, y in zip(self.a, o.a)])

    __radd__ = __add__

    def __neg__(self):
        return Ser([-x for x in self.a])

    def __sub__(self, o):
        return self + (-(o if isinstance(o, Ser) else Ser([R(o)])))

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if not isinstance(o, Ser):
            return Ser([red(x * o) for x in self.a])
        out = [R(0)] * N
        for i, x in enumerate(self.a):
            if x:
                for j, y in enumerate(o.a[: N - i]):
                    if y:
                        out[i + j] += x * y
        return Ser([red(x) for x in out])

    __rmul__ = __mul__

    def shift(self, n):
        return Ser([R(0)] * n + self.a)


def trig(T):
    """sin and cos of a series without constant term"""
    sn, cs, term = Ser([]), Ser([R(1)]), Ser([R(1)])
    for n in range(1, N):
        term = term * T * R(QQ(1, n))
        if n % 2:
            sn = sn + term * R((-1) ** (n // 2))
        else:
            cs = cs + term * R((-1) ** (n // 2))
    return sn, cs


def binomial(power):
    """(1 - 2 L h P)^power"""
    a, x = [R(1)], QQ(1)
    for n in range(1, N):
        x = x * (power - n + 1) / n
        a.append(R(x) * (-2 * L * P) ** n)
    return Ser(a)


def the_map():
    r, rinv = binomial(QQ(1, 2)), binomial(QQ(-1, 2))
    T = Ser([])
    for _ in range(N + 1):
        sn, cs = trig(T)
        cos1 = cs * c - sn * s
        A = T + L
        br = A * s - cos1 - c - A * A * (b / 2)
        A2 = rinv * L * (Ser([R(1)]) - br.shift(2))
        T = A2 - L
    sn, cs = trig(T)
    w = sn * c + cs * s + s - (T + L) * b
    P1 = Ser([P]) - (r * w).shift(1) - (w * w * (L / 2)).shift(3)
    return T, P1


def d_phi(p):
    return red(p.diff(s) * c - p.diff(c) * s + p.diff(f))


def bracket(A, B):
    return red(d_phi(A) * B.diff(P) - A.diff(P) * d_phi(B))


def lie(A, H):
    """time-h map of H = sum h^j H_j applied to the function A"""
    out = Ser([A])
    term = Ser([A])
    for n in range(1, N):
        new = [R(0)] * N
        for i, x in enumerate(term.a):
            for j, y in enumerate(H):
                if x and y and i + j + 1 < N:
                    new[i + j + 1] += bracket(x, y)
        term = Ser([red(x) * QQ(1, n) for x in new])
        out = out + term
    return out


def integrate_P(p):
    out = R(0)
    for m, q in p.terms():
        m2 = (m[0] + 1,) + m[1:]
        out[m2] = out.get(m2, 0) + q / (m[0] + 1)
    return out


def integrate_phi(p):
    """integral over phi of a polynomial in s, c without P"""
    p, out = red(p), R(0)
    cache = {0: f, 1: s}

    def cosn(n):
        if n not in cache:
            cache[n] = c ** (n - 1) * s * QQ(1, n) + cosn(n - 2) * QQ(n - 1, n)
        return cache[n]

    # after the reduction the powers of s or of c are at most one; bring them to the form p(c) + s q(c)
    q = R(0)
    for m, x in p.terms():
        i, j = m[1], m[2]
        rest = R({(m[0], 0, 0, m[3], m[4], m[5]): x})
        q += rest * (1 - c**2) ** (i // 2) * s ** (i % 2) * c**j
    for m, x in q.terms():
        i, j = m[1], m[2]
        assert m[0] == 0 and m[5] == 0 and i <= 1
        rest = R({(0, 0, 0, m[3], m[4], 0): x})
        out += rest * (-(c ** (j + 1)) * QQ(1, j + 1) if i else cosn(j))
    return red(out)


def show(name, p):
    print("%s = %s" % (name, str(p.as_expr()).replace("**", "^")))


def main():
    T, P1 = the_map()
    H = [L**2 * P**2 / 2 - 2 * c - b * L * f]
    for j in range(1, N - 1):
        zf = red(T.a[j + 1] - lie(f, H).a[j + 1])
        zp = red(P1.a[j + 1] - lie(P, H).a[j + 1])
        part = integrate_P(zf)
        rest = red(-zp - d_phi(part))
        Hj = red(part + integrate_phi(rest))
        assert red(Hj.diff(P) - zf) == 0 and red(d_phi(Hj) + zp) == 0
        H.append(Hj)
    A, B = lie(f, H), lie(P, H)
    for j in range(N):
        assert red(A.a[j] - (f if j == 0 else 0) - T.a[j]) == 0 and red(B.a[j] - P1.a[j]) == 0
    print("map and flow agree up to the order h^%d" % (N - 1))
    H1 = L**3 * P**3 / 2 + 2 * L * P * c
    H2 = QQ(5, 8) * L**4 * P**4 + (L**4 / 6 + L**2) * P**2 * c + b * (L**3 / 6 - 2 * L) * s + L**2 * c**2 / 6
    d2 = red(H[2] - H2)
    assert red(H[1] - H1) == 0 and d_phi(d2) == 0 and d2.diff(P) == 0
    print("H_1 and H_2 agree with the formulas of the paper, up to constants")
    # K and G contain the factor 1/L; the identities are multiplied by L
    LK = H[0] * f + 4 * s + L * b * f**2 / 2
    assert red(bracket(LK, H[0]) - L * H[1]) == 0
    G = L**2 * P**3 * f / 4 + P * ((L**2 / 6 - 2) * s + f * c - L**3 * b / 12 + L * b)
    V1 = 2 * s - L * b
    lhs = L * H[2] + bracket(H[1], LK) / 2
    rhs = L * ((L**2 - 12) * V1**2 / 24 + bracket(G, H[0]))
    diff = red(lhs - rhs)
    assert d_phi(diff) == 0 and diff.diff(P) == 0
    print("{K, H_0} = H_1 and the normal form of H_2 + {H_1, K}/2 are identities")
    const = red(diff - (L**3 * b**2 * (L**2 - 12) / 24 + L * (L**2 - 12) / 6) - L * d2)
    print("constant as in the paper up to the constant of H_2:", const.diff(P) == 0 and d_phi(const) == 0)
    for j, h in enumerate(H):
        flipped = R({m: (x if m[0] % 2 == 0 else -x) for m, x in h.terms()})
        assert red(flipped - (-1) ** j * h) == 0
    print("parity: H_j(phi, -P) = (-1)^j H_j(phi, P), j = 0, ..., %d" % (N - 2))
    for j, h in enumerate(H):
        show("H_%d" % j, h)


if __name__ == "__main__":
    main()
