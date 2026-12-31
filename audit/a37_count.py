"""Figure 43: motions of period T with impacts at f = 0.4, R = 2, omega = 1, counted again at every amplitude by a search of its own:
Newton's method in C (derivative from differences) from every local minimum of |Phi(z)-z| on a grid, from the cells with a change of
sign, and from the ends of orbits.  Then every motion is followed to the neighboring amplitudes.  Part 1 searches and stores the states,
part 2 follows them, part 3 compares them with the data and the marks of the figure."""

import numpy as np, aud as A, orb as O, readfig as R, time, pickle, os

T = 2 * np.pi
pi = np.pi
FF = np.round(np.arange(0.65, 5.01, 0.05), 2)
GR = globals().get("GRIDS", ((600, 1300),))
rng = np.random.default_rng(11)
t0 = time.time()
STORE = "tmp/aud_count.pkl"


def closed(F):
    b, k = 0.4 / F, 2 / F
    s = []
    if b < 2 / pi:
        for i in (1, 2):
            y = O.sym(b, k, i)
            if y[1] > 0:
                s.append(O.state(b, k, y) * F)
    return s


def starts(p, F, nx, nv):
    vm = 2 * F + 1.2
    X = np.linspace(-1, 1, nx)
    V = np.linspace(-vm, vm, nv)
    z = np.stack(np.meshgrid(X, V), -1).reshape(-1, 2)
    g = A.strobe_many(p, z, 1)[0]
    d = (g - z).reshape(nv, nx, 2)
    n = np.abs(d).max(2)
    q = np.pad(n, 1, constant_values=9e9)
    m = np.ones_like(n, bool)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i or j:
                m &= n <= q[1 + i : nv + 1 + i, 1 + j : nx + 1 + j]
    m &= n < 0.6
    c = np.ones((nv - 1, nx - 1), bool)
    for a in (d[..., 0], d[..., 1]):
        e = np.stack([a[:-1, :-1], a[1:, :-1], a[:-1, 1:], a[1:, 1:]])
        c &= (e.min(0) <= 0) & (e.max(0) >= 0)
    j, i = np.where(c)
    return np.vstack([z.reshape(nv, nx, 2)[m], np.c_[(X[i] + X[i + 1]) / 2, (V[j] + V[j + 1]) / 2]])


def search(F):
    p = A.par(F=F, f=0.4, R=2.0)
    vm = 2 * F + 1.2
    S = [starts(p, F, *g) for g in GR]
    w = np.c_[rng.uniform(-1, 1, 400), rng.uniform(-vm, vm, 400)]
    S = np.vstack(S + [A.strobe_many(p, w, 300)[0], np.array(closed(F)).reshape(-1, 2)])
    o, ok = A.newton_many(p, S)
    o = o[ok == 1]
    r = []

    def add(y):
        if not any(np.abs(y - u).max() < 1e-6 for u in r):
            r.append(y)

    for y in o[np.unique(np.round(o, 7), axis=0, return_index=True)[1]]:
        add(y)
    for y in list(r):
        h = A.trace(p, y, np.array([pi]))[0]
        h, k = A.newton_many(p, -h[None])
        if k[0]:
            add(h[0])
    return [q for q in (describe(p, y) for y in r) if q]


def describe(p, y):
    """state, kind and largest multiplier; None for the sliding family"""
    if 1:
        E = A.events(p, y, T)
        im = E[(E[:, 1] == 1) | (E[:, 1] == 2)]
        if len(im) == 0 or np.abs(im[:, 3]).max() < 1e-6:
            return None
        J = A.jac(p, y, 1, 2e-7)
        mu = np.linalg.eigvals(J)
        mm = np.abs(mu).max()
        rest = ((E[:, 1] == 4) | (E[:, 1] == 5)).any()
        rev = (E[:, 1] == 3).any()
        return (
            float(y[0]),
            float(y[1]),
            (
                (0 if abs(np.imag(mu[0])) > 0 else 1)
                if not rest and not rev
                else ((3 if rest else 2) if mm < 1 else (5 if rest else 4))
            ),
            float(mm),
        )


def follow(y, F0, F1):
    """the motion with the state y at F0, followed to F1 in steps that are halved when Newton's method fails"""
    sg = 1 if F1 > F0 else -1
    F = F0
    h = 2e-4
    old = None
    y = np.array(y, float)
    while (F1 - F) * sg > 1e-12:
        d = min(h, abs(F1 - F))
        G = F + sg * d
        g = y if old is None else y + (y - old[1]) * (G - F) / (F - old[0])
        w, k = A.newton_many(A.par(F=G, f=0.4, R=2.0), g[None])
        if k[0] and np.abs(w[0] - g).max() < 0.02:
            old = (F, y)
            F, y = G, w[0]
            h = min(2 * h, 2e-3)
        else:
            h = d / 2
            if h < 1e-7:
                return None
    return y


if "search" in globals().get("DO", "search follow compare").split():
    allk = {}
    for F in FF:
        allk[float(F)] = search(F)
    pickle.dump(allk, open(STORE, "wb"))
    print(
        "search finished: %d motions at %d amplitudes, %.0f s"
        % (sum(map(len, allk.values())), len(allk), time.time() - t0),
        flush=True,
    )
if "follow" in globals().get("DO", "search follow compare").split():
    allk = pickle.load(open(STORE, "rb"))
    allk = {round(float(F), 2): [tuple(map(float, q)) for q in v] for F, v in allk.items()}
    n0 = {F: len(v) for F, v in allk.items()}
    todo = [(i, np.array(q[:2])) for i, F in enumerate(FF) for q in allk[float(F)]]
    while todo:
        i, y = todo.pop()
        for j in (i - 1, i + 1):
            if not 0 <= j < len(FF):
                continue
            w = follow(y, FF[i], FF[j])
            if w is None:
                continue
            p = A.par(F=FF[j], f=0.4, R=2.0)
            h = A.trace(p, w, np.array([pi]))[0]
            h, k = A.newton_many(p, -h[None])
            for v in [w] + ([h[0]] if k[0] else []):
                L = allk[float(FF[j])]
                if any(max(abs(v[0] - q[0]), abs(v[1] - q[1])) < 1e-6 for q in L):
                    continue
                q = describe(p, v)
                if q:
                    L.append(q)
                    todo.append((j, np.array(v)))
    pickle.dump(allk, open("tmp/aud_count_f.pkl", "wb"))
    print(
        "followed: %d motions became %d; added at" % (sum(n0.values()), sum(map(len, allk.values()))),
        {F: len(v) - n0[F] for F, v in allk.items() if len(v) != n0[F]},
        "%.0f s" % (time.time() - t0),
        flush=True,
    )
if "compare" in globals().get("DO", "search follow compare").split():
    allk = pickle.load(open("tmp/aud_count_f.pkl", "rb"))
    D = np.load("../figures/data/count.npz")
    Z = D["Z"]
    FA = D["FA"]
    M0 = D["M"]
    worst = 0
    bad = []
    sums = {}
    cnt = {}
    for F in FA:  # every motion of the figure's data, by the integrator of the audit
        p = A.par(F=F, f=0.4, R=2.0)
        s = 0
        c = np.zeros(6, int)
        for q in Z[np.abs(Z[:, 0] - F) < 1e-6][:, 1:]:
            y = q[:2]
            J = A.tangent_all(p, y)
            h = np.abs(np.linalg.solve(J - np.eye(2), A.Phi(p, y) - y)).max()
            E = A.events(p, y, T)
            mu = np.linalg.eigvals(J)
            m = np.abs(mu).max()
            rest = (E[:, 1] == 4).any()
            rev = (E[:, 1] == 3).any()
            hit = np.isin(E[:, 1], (1, 2)).any()
            kd = (
                (0 if abs(np.imag(mu[0])) > 0 else 1)
                if not rest and not rev
                else ((3 if rest else 2) if m < 1 else (5 if rest else 4))
            )
            worst = max(worst, h)
            c[int(q[2])] += 1
            s += int(np.sign(np.real((mu[0] - 1) * (mu[1] - 1))))
            if h > 1e-9 or not hit or kd != int(q[2]) or abs(m / q[3] - 1) > 1e-3:
                bad.append((float(F), q.round(6).tolist(), float(h), kd, float(m)))
        sums[float(F)] = s
        cnt[float(F)] = c
    print(
        "%d motions at %d amplitudes, each checked by one Newton step: largest correction %.1e, %d with another kind or another multiplier"
        % (len(Z), len(FA), worst, len(bad)),
        bad[:12],
        "%.0f s" % (time.time() - t0),
        flush=True,
    )
    v = {}
    for F, s in sums.items():
        v.setdefault(s, []).append(F)
    print(
        "sum of the indices:",
        {s: (len(a), min(a), max(a)) for s, a in v.items()},
        "even numbers of motions at",
        [F for F, c in cnt.items() if c.sum() % 2 == 0 and F > 1.181],
    )
    miss = [
        (
            float(F),
            [
                tuple(np.round(q, 5))
                for q in allk[float(F)]
                if np.abs(Z[np.abs(Z[:, 0] - F) < 1e-6][:, 1:3] - np.array(q[:2])).max(1).min() > 1e-5
            ],
        )
        for F in FF
    ]
    miss = [q for q in miss if q[1]]
    print(
        "motions of the second search at the 88 amplitudes: %d; not in the data of the figure: %d"
        % (sum(len(allk[float(F)]) for F in FF), sum(len(q[1]) for q in miss)),
        miss,
    )
    less = {
        float(F): int(cnt[float(F)].sum() - len(allk[float(F)]))
        for F in FF
        if cnt[float(F)].sum() != len(allk[float(F)])
    }
    print("more motions in the figure than in the second search at", less)
    print(
        "table of the numbers agrees with the list of the states:",
        all((D["MA"][i] == cnt[float(F)]).all() for i, F in enumerate(FA)),
        "and the plotted ones are every fifth:",
        bool((D["MA"][::5] == M0).all() and (FA[::5] == D["FF"]).all()),
    )
    f = R.Fig("count.pdf")
    sx, sy = R.scale(f, 0, "x"), R.scale(f, 0, "y")
    for st, fi, v, nm in (
        ("black", "white", M0.sum(1), "all"),
        ("red", "red", M0[:, 2:4].sum(1), "attracting"),
        ("blue", "blue", M0[:, :2].sum(1), "zero-free"),
    ):
        q = np.array([[float(sx(R.center(a)[0])), float(sy(R.center(a)[1]))] for a in R.marks(f, 0, st, fi)])
        q = q[np.argsort(q[:, 0])]
        print(
            "   %s: %d marks, largest difference from the data: F %.4f, count %.3f"
            % (
                nm,
                len(q),
                np.abs(q[:, 0] - FF).max() if len(q) == 88 else -1,
                np.abs(q[:, 1] - v).max() if len(q) == 88 else -1,
            )
        )
