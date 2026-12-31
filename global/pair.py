"""Two particles of different masses between the walls.

Scaled units: amplitude and frequency of the drive one, walls at +-kappa/2,
masses proportional to 1 + mu (left particle) and 1 - mu (right particle).
Friction laws:
  "mass"  : friction forces proportional to the masses, so that both particles
            have the friction deceleration beta;
  "equal" : equal friction forces, decelerations beta/(1 + mu), beta/(1 - mu).

The program follows two zero-free particles over one period with the exact
formulas for the flights, finds the events by Newton's method and multiplies
the saltation matrices.  It returns the image, the derivative of the
stroboscopic map and the list of events.  Working precision: mpmath.
"""

import sys

import mpmath as mp


def flight(z, t0, t, be):
    """State (x1, v1, x2, v2) at the time t, free motion from z at t0."""
    out = []
    tau = t - t0
    for i in (0, 2):
        x, v = z[i], z[i + 1]
        b = be[i // 2] * mp.sign(v)
        out += [
            x + (v - mp.sin(t0)) * tau + mp.cos(t0) - mp.cos(t) - b * tau**2 / 2,
            v + mp.sin(t) - mp.sin(t0) - b * tau,
        ]
    return out


def field(z, t, be):
    return mp.matrix([z[1], mp.cos(t) - be[0] * mp.sign(z[1]), z[3], mp.cos(t) - be[1] * mp.sign(z[3])])


def period(z, mu, beta, kappa, law, t0=mp.mpf(0), n_scan=2000):
    """Stroboscopic map of the pair with its derivative and events."""
    T = 2 * mp.pi
    be = (beta, beta) if law == "mass" else (beta / (1 + mu), beta / (1 - mu))
    D = mp.eye(4)
    t, z = t0, list(z)
    end = t0 + T
    events = []
    half = kappa / 2
    gaps = (lambda y: y[0] + half, lambda y: half - y[2], lambda y: y[2] - y[0])
    rates = (lambda y: y[1], lambda y: -y[3], lambda y: y[3] - y[1])
    last = None
    step = T / n_scan
    while True:
        # first event after t
        s, found = t, None
        while s < end and found is None:
            s2 = min(s + step, end)
            y = flight(z, t, s2, be)
            hits = [k for k in range(3) if gaps[k](y) < 0]
            if hits:
                best = None
                for k in hits:
                    r = s2
                    for _ in range(60):
                        w = flight(z, t, r, be)
                        d = gaps[k](w) / rates[k](w)
                        r -= d
                        if abs(d) < mp.mpf(10) ** (-mp.mp.dps + 4):
                            break
                    if (best is None or r < best[0]) and r > t + step / 100:
                        best = (r, k)
                found = best
            s = s2
        tn = end if found is None else found[0]
        tau = tn - t
        F = mp.eye(4)
        F[0, 1] = tau
        F[2, 3] = tau
        y = flight(z, t, tn, be)
        if mp.sign(y[1]) != mp.sign(z[1]) or mp.sign(y[3]) != mp.sign(z[3]):
            return None
        D = F * D
        if found is None:
            return y, D, events
        k = found[1]
        gm = field(y, tn, be)
        rho = mp.eye(4)
        if k == 0:
            rho[1, 1] = -1
            nu = mp.matrix([[1, 0, 0, 0]])
        elif k == 1:
            rho[3, 3] = -1
            nu = mp.matrix([[0, 0, -1, 0]])
        else:
            rho[1, 1], rho[1, 3], rho[3, 1], rho[3, 3] = mu, 1 - mu, 1 + mu, -mu
            nu = mp.matrix([[-1, 0, 1, 0]])
        yp = rho * mp.matrix(y)
        gp = field(list(yp), tn, be)
        # block of the positions is not moved by rho
        S = rho + (gp - rho * gm) * nu / (nu * gm)[0]
        D = S * D
        events.append((tn, "LRC"[k], y[0], y[1], y[2], y[3]))
        z, t = list(yp), tn


def fixed_point(z, mu, beta, kappa, law):
    z = mp.matrix(z)
    for _ in range(40):
        y, D, ev = period(list(z), mu, beta, kappa, law)
        r = mp.matrix(y) - z
        d = mp.lu_solve(D - mp.eye(4), -r)
        z = z + d
        if mp.norm(d, mp.inf) < mp.mpf(10) ** (-mp.mp.dps + 8):
            break
    y, D, ev = period(list(z), mu, beta, kappa, law)
    return z, D, ev


def single(beta, kappa, x, v):
    """Refine a zero-free motion of period T of one particle: it is followed
    as the left particle of a pair with mu = 0 whose partner is the same
    motion seen in the mirror; only used to polish the start values."""
    raise NotImplementedError


if __name__ == "__main__":
    mp.mp.dps = 40
    beta, kappa = mp.mpf("0.4"), mp.mpf(2)
    A = (mp.mpf("0.1002798898"), mp.mpf("0.5419433068"))
    B = (mp.mpf("0.5591632550"), mp.mpf("1.0669700269"))
    start = [A[0], A[1], B[0], B[1]]
    for law in ("mass", "equal"):
        z = start
        for mu in ("0", "0.001", "0.002", "0.004", "0.01", "0.02", "-0.01"):
            z0, D, ev = fixed_point(start if mu.startswith("-") else z, mp.mpf(mu), beta, kappa, law)
            if not mu.startswith("-"):
                z = list(z0)
            E = mp.eig(D, left=False, right=False)
            print(law, "mu", mu, "state", [mp.nstr(q, 12) for q in z0], "det-1", mp.nstr(mp.det(D) - 1, 3))
            print("   multipliers", [(mp.nstr(abs(e), 14), mp.nstr(mp.arg(e) / (2 * mp.pi), 10)) for e in E])
            if mu == "0":
                for e in ev:
                    print("   event", e[1], [mp.nstr(q, 10) for q in e[:1] + e[2:]])
