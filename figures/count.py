"""Motions of period T of the oscillator at f = 0.4, R = 2, omega = 1 for a given amplitude F.  The displacement Phi(z) - z is computed on
a grid of the state space.  Newton's method starts from every cell in which both components of the displacement change their sign, from
every local minimum of the size of the displacement on the grid, from the ends of long orbits (to find the attracting motions), and from the
closed forms of the locked motions.  The image of every motion under the symmetry is added, and the sliding family, whose members do not hit
the walls or only touch them, is left out.  At the end every motion is followed to the neighboring amplitudes, and where a motion ends the
partner that meets it there is added, so that a motion found at one amplitude is not missed at the next."""

from common import *
from scipy.ndimage import minimum_filter
import theory as th

GRIDS = ((600, 1300),)


def largest_impact(ev):
    """largest speed at an impact, zero if there is none"""
    w = np.abs(ev[(ev[:, 0] == 1) | (ev[:, 0] == 2)][:, 3])
    return w.max() if len(w) else 0.0


def data(b, k, z):
    """events and multipliers of the periodic motion with the state z; None for the sliding family, whose last members touch a wall with speed zero"""
    g, ev, J = vio.flow(b, k, z, jac=True, maxev=600)
    return None if largest_impact(ev) < 1e-6 else (z, counts(ev), np.linalg.eigvals(J))


def starts(b, k, F, nx, nv):
    vm = (2 * F + 1) / F
    X = np.linspace(-k / 2, k / 2, nx)
    V = np.linspace(-vm, vm, nv)
    XX, VV = np.meshgrid(X, V)
    fin = vio.many(b, k, np.column_stack([XX.ravel(), VV.ravel()]), 1, Nfate=1)[3].reshape(nv, nx, 2)
    D = [fin[..., 0] - XX, fin[..., 1] - VV]
    ch = np.ones((nv - 1, nx - 1), bool)
    for d in D:
        q = np.stack([d[:-1, :-1], d[1:, :-1], d[:-1, 1:], d[1:, 1:]])
        ch &= (q.min(axis=0) <= 0) & (q.max(axis=0) >= 0)
    j, i = np.where(ch)
    q = np.maximum(np.abs(D[0]), np.abs(D[1]))
    j2, i2 = np.where((q == minimum_filter(q, size=3, mode="nearest")) & (q * F < 0.6))
    return np.vstack(
        [np.column_stack([(X[i] + X[i + 1]) / 2, (V[j] + V[j + 1]) / 2]), np.column_stack([X[i2], V[j2]])]
    )


def find(F, f=0.4, R=2.0, grids=GRIDS):
    b, k = f / F, R / F
    vm = (2 * F + 1) / F
    S = [starts(b, k, F, nx, nv) for nx, nv in grids]
    rng = np.random.default_rng(1)
    s = np.column_stack([rng.uniform(-k / 2, k / 2, 300), rng.uniform(-vm, vm, 300)])
    S.append(vio.many(b, k, s, 1, Nfate=300)[3])
    if b < 2 / np.pi:
        S.append(
            np.array([th.zS1(b, k), th.zS2(b, k)])
        )  # the locked motions in closed form: S2 is too unstable for the grids
    if b < 2 / np.pi and k < th.kpf(b):
        S.append(np.array([th.zA(b, k), th.zAp(b, k)]))
    S = np.vstack(S)
    o, ok = vio.newton(b, k, S)
    o = o[ok]
    o = o[np.unique(np.round(o, 7), axis=0, return_index=True)[1]]
    out = []

    def add(z):
        if any(np.abs(z - q[0]).max() * F < 1e-6 for q in out):
            return
        r = data(b, k, z)
        if r is not None:
            out.append(r)

    for z in o:
        add(z)
    for z, _, _ in list(out):
        w, _ = vio.flow(b, k, z, t0=0.0, t1=np.pi)
        y, ok = vio.newton(b, k, -w[None])
        if ok[0]:
            add(y[0])
    return [(q[0] * F, q[1], q[2]) for q in out], len(S)


def index(mu):
    """index of a periodic motion as a fixed point of the map: the sign of det(DPhi - I)"""
    return int(np.sign(np.real((mu[0] - 1) * (mu[1] - 1))))


def image(z, F, f=0.4, R=2.0):
    """the motion that belongs to z under the symmetry"""
    b, k = f / F, R / F
    u, _ = vio.flow(b, k, z / F, t0=0.0, t1=np.pi)
    y, ok = vio.newton(b, k, -u[None])
    return y[0] * F if ok[0] else None


def follow(z, F0, F1, f=0.4, R=2.0, h=2.5e-3):
    """follows the motion with the state z from F0 to F1 in small steps of F with Newton's method and returns its states on the way as a
    list of (F, z).  A step is repeated with half its length if Newton's method fails or arrives at a motion of the other index, which is
    the partner in a fold; only symmetric motions may change the index, at a pitchfork.  If the last F is not F1, the motion ends before it
    """
    r = data(f / F0, R / F0, z / F0)
    e = index(r[2])
    y = image(z, F0)
    sym = y is not None and np.abs(y - z).max() < 1e-7
    path, d, s = [(F0, z)], h / 10, np.sign(F1 - F0)
    while (F1 - path[-1][0]) * s > 1e-12:
        F, z = path[-1]
        G = F + s * min(d, abs(F1 - F))
        y = z if len(path) < 2 else z + (z - path[-2][1]) * (G - F) / (F - path[-2][0])
        w, ok = vio.newton(f / G, R / G, y[None] / G)
        w = w[0] * G
        good = ok[0] and np.abs(w - y).max() < 0.02
        if good:
            r = data(f / G, R / G, w / G)
            good = r is not None and (index(r[2]) == e or (sym and np.abs(w - y).max() < 1e-6 + 20 * d * d))
        if good:
            e = index(r[2])
            path.append((G, w))
            d = min(1.5 * d, h)
        else:
            d /= 2
            if d < 1e-8:
                break
    return path


def partner(path, f=0.4, R=2.0):
    """the motion of the other index that meets a followed motion at its end: (F, state) for an F shortly before the end, or None"""
    E = path[-1]
    rng = np.random.default_rng(3)
    for F, z in path[-2:-40:-1]:
        c = E[1] - z
        m = np.abs(c).max()
        if m < 1e-9:
            continue
        e = index(data(f / F, R / F, z / F)[2])
        S = np.vstack(
            [E[1] + t * c for t in (0, 0.2, 0.5, 1, 1.5, 2, 3, 5)]
            + [z + m * rng.uniform(-4, 4, (60, 2)), E[1] + m * rng.uniform(-4, 4, (60, 2))]
        )
        S[:, 0] = np.clip(S[:, 0], -R / 2, R / 2)
        w, ok = vio.newton(f / F, R / F, S / F)
        w = w[ok] * F
        for y in w[np.argsort(np.abs(w - z).max(axis=1))]:
            if 1e-8 < np.abs(y - z).max() < min(0.1, 30 * m):
                r = data(f / F, R / F, y / F)
                if r is not None and index(r[2]) == -e:
                    return F, y
    return None


def close(FF, sets, f=0.4, R=2.0):
    """adds to the motions found at every amplitude those that are reached from the neighboring amplitudes, the partners that meet them where
    they end, and all images under the symmetry, until nothing is new; returns the numbers of motions added by following and as partners
    """
    todo = [(i, q[0]) for i, S in enumerate(sets) for q in S]
    new = [0, 0]

    def add(j, w, how):
        for v in (w, image(w, FF[j])):
            if v is None or any(np.abs(v - q[0]).max() < 1e-7 for q in sets[j]):
                continue
            r = data(f / FF[j], R / FF[j], v / FF[j])
            if r is not None:
                sets[j].append((v, r[1], r[2]))
                todo.append((j, v))
                new[how] += 1

    while todo:
        i, z = todo.pop()
        for j in (i - 1, i + 1):
            if not 0 <= j < len(FF):
                continue
            path = follow(z, FF[i], FF[j])
            if path[-1][0] == FF[j]:
                add(j, path[-1][1], 0)
                continue
            q = partner(path)
            if q is not None:
                p2 = follow(q[1], q[0], FF[i])
                if p2[-1][0] == FF[i]:
                    add(i, p2[-1][1], 1)
    return new


def kind(q):
    z, c, mu = q
    m = np.abs(mu).max()
    if c[2] == 0 and c[3] == 0:
        return "zero-free elliptic" if abs(np.imag(mu[0])) > 0 else "zero-free saddle"
    return ("attracting" if m < 1 else "unstable") + (", rest" if c[3] else ", reversals")
