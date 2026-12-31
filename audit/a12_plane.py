"""Figure 12 and Table 2: the plane of the parameters, from the flight equations (trace and smallest speed of each motion)."""

import numpy as np, readfig as R, orb as O, pickle, os
from scipy.optimize import brentq

pi = np.pi
f = R.Fig("plane.pdf")


def ms(b, k, i):
    return O.minspeed(b, k, O.sym(b, k, i))


def kpf(b):
    return brentq(lambda k: O.trace(b, k, O.sym(b, k, 1)) - 2, 1e-3, 3.6, xtol=1e-13) if b < 2 / pi else 0.0


# S1: trace of D Phi = (trace D sigma)^2 - 2 touches 2 at trace D sigma = -2: use the half map
def halftr(b, k, i):
    a, w, c, _ = O.sym(b, k, i)
    J = O.step(-1, b, k, a, w, a + pi)
    return np.trace(np.array([[1, 0], [0, 1.0]]) @ J)


def kpf(b):
    return brentq(lambda k: halftr(b, k, 1) + 2, 1e-4, 4.0, xtol=1e-14)


def k1(b):
    return brentq(lambda k: ms(b, k, 1), 0.05, 3.6, xtol=1e-12)


def k2(b):
    return brentq(lambda k: min(ms(b, k, 2), O.sym(b, k, 2)[1]), 0.05, 3.6, xtol=1e-12)


print(
    "intersection of the pitchfork and k1: b = %.4f" % brentq(lambda b: kpf(b) - k1(b), 0.55, 0.63),
    "k = %.4f" % kpf(brentq(lambda b: kpf(b) - k1(b), 0.55, 0.63)),
    " 2/pi: k1 %.6f" % k1(2 / pi - 1e-9),
)
# ---- the pair A: continuation in k from the reference point, then in b
import aud as A

p = A.par(0.4, 2.0)
E = A.events(p, A.fixed(p, (0.10028, 0.541943))[0], 2 * pi)
y0, _ = O.solve(0.4, 2.0, [E[0, 0], abs(E[0, 3]), E[1, 0], abs(E[1, 3])])


def go(y, b0, k0, b1, k1_, h=2e-3):
    n = max(2, int(np.ceil(max(abs(b1 - b0), abs(k1_ - k0)) / h)))
    for q in np.linspace(0, 1, n + 1)[1:]:
        y, e = O.solve(b0 + q * (b1 - b0), k0 + q * (k1_ - k0), y)
    return y


def bpf(k):
    # the pitchfork as a function of k; without friction the pitchfork lies at the largest gap
    top = kpf(1e-6)
    return brentq(lambda b: kpf(b) - k, 1e-6, 0.633, xtol=1e-14) if k < top else None


def scan(k, y, b):
    """from A at (b,k): end of the branch and period doubling as b falls"""
    h = 2e-4 if k > 0.9 else 1e-5
    bs = [b]
    ys = [y]
    ms_ = [O.minspeed(b, k, y)]
    tr = [O.trace(b, k, y)]
    while ms_[-1] > 0 and bs[-1] - h > 1e-4:
        y1, _ = O.solve(bs[-1] - h, k, ys[-1])
        bs.append(bs[-1] - h)
        ys.append(y1)
        ms_.append(O.minspeed(bs[-1], k, y1))
        tr.append(O.trace(bs[-1], k, y1))
    be = None
    if ms_[-1] <= 0:
        be = brentq(lambda q: O.minspeed(q, k, O.solve(q, k, ys[-1])[0]), bs[-1], bs[-2], xtol=1e-13)
    bpd = None
    for i in range(1, len(tr)):
        if (tr[i] + 2) * (tr[i - 1] + 2) < 0 and (be is None or bs[i - 1] >= be):
            bpd = brentq(lambda q: O.trace(q, k, O.solve(q, k, ys[i])[0]) + 2, bs[i], bs[i - 1], xtol=1e-13)
            bpd = bpd if be is None or bpd > be else None
            break
    return be, bpd, bs[-1]


res = {}
y, b, k = y0, 0.4, 2.0
order = [2.0, 2.05, 2.1, 2.15, 2.2, 2.25, 2.3, 2.35, 2.4, 2.44]
down = [
    1.95,
    1.9,
    1.85,
    1.83,
    1.8,
    1.75,
    1.7,
    1.65,
    1.6,
    1.55,
    1.5,
    1.45,
    1.4,
    1.35,
    1.3,
    1.25,
    1.2,
    1.15,
    1.1,
    1.05,
    1.0,
    0.98,
    0.95,
    0.9,
    0.85,
    0.8,
    0.75,
]
for seq in (order, down):
    y, b, k = y0, 0.4, 2.0
    for q in seq:
        # a start between the pitchfork and the end
        t = bpf(q) - (
            0.00015 if q < 0.79 else 0.0008 if q < 0.9 else 0.004 if q < 1.02 else 0.012 if q < 1.3 else 0.03
        )
        y = go(y, b, k, min(b, t) if q >= k else b, k)
        bb = min(b, t) if q >= k else b
        y = go(y, bb, k, t, q)
        b, k = t, q
        assert O.minspeed(b, q, y) > 0 and abs(y[2] - y[0] - pi) > 1e-4, (q, b, y, O.minspeed(b, q, y))
        be, bpd, last = scan(q, y, b)
        res[q] = (bpf(q), bpd, be)
print("Table 2 again, k: pitchfork, period doubling, end")
for q in (1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4):
    print("   %.1f" % q, *["none" if v is None else "%.6f" % v for v in res[q]])
# range of k with a period doubling before the end
ks = np.array(sorted(res))
has = np.array([res[q][1] is not None for q in ks])
print("period doubling found for k from", ks[has].min(), "to", ks[has].max())
for k_ in (0, 1):
    sx = R.scale(f, k_, "x")
    sy = R.scale(f, k_, "y")
    a = f.axes[k_]
    print("--- frame", k_)
    X = R.inv(sx, a[0], a[1])
    Y = R.inv(sy, a[3], a[2])
    kk = np.array([q for q in ks if res[q][2] is not None])
    ke = np.array([res[q][2] for q in kk])
    kp = np.array([q for q in ks if res[q][1] is not None])
    kb = np.array([res[q][1] for q in kp])
    for q in f.paths:
        if q["stroke"] is None or q["fill"] in ("white", "red"):
            continue
        s = np.vstack(q["sub"])
        m = (s[:, 0] > a[0] - 1) & (s[:, 0] < a[1] + 1) & (s[:, 1] > a[2] - 1) & (s[:, 1] < a[3] + 1)
        if m.sum() < 2 or R.is_tick(f, k_, q):
            continue
        b_, v = sx(s[m, 0]), sy(s[m, 1])
        c = q["stroke"]
        d = q["dash"] not in ("[] 0", "", None)
        if len(s) == 2:
            print(
                "   straight line",
                c,
                q["dash"],
                "b =",
                np.round(b_, 4)[:1],
                "k from %.2f to %.2f" % (v.min(), v.max()),
            )
            continue
        if len(s) == 5 and c == "black":
            print("   rectangle b %.3f..%.3f k %.3f..%.3f" % (b_.min(), b_.max(), v.min(), v.max()))
            continue
        fn = {"black": kpf, "green": k1, "red": k2}.get(c)
        if fn:
            g = np.array([fn(min(max(t, 1e-7), 2 / pi - 1e-12)) for t in b_])
            err = np.abs(v - g)
            print(
                "   %s: b from %.3f to %.3f, k from %.3f to %.3f, largest error in k %.4f, that is %.2f pt"
                % (c, b_.min(), b_.max(), v.min(), v.max(), err.max(), err.max() / sy.per_pt)
            )
        elif c == "blue":
            m2 = (v >= kk.min()) & (v <= kk.max())
            err = np.abs(b_ - np.interp(v, kk, ke))[m2]
            print(
                "   blue: k from %.3f to %.3f, b from %.3f to %.3f; off the end of the pair by %.2f pt (range checked k = %.2f to %.2f)"
                % (v.min(), v.max(), b_.min(), b_.max(), err.max() / sx.per_pt, kk.min(), kk.max())
            )
        else:
            m2 = (v >= kp.min()) & (v <= kp.max())
            err = np.abs(b_ - np.interp(v, kp, kb))[m2]
            print(
                "   %s: k from %.4f to %.4f, b from %.3f to %.3f; off the period doubling by %.2f pt"
                % (c, v.min(), v.max(), b_.min(), b_.max(), err.max() / sx.per_pt)
            )
    for m in R.marks(f, k_) + [q for q in f.paths if q["fill"] == "red" and R.inside(f, k_, q)]:
        print("   mark", m["stroke"], m["fill"], "at (%.4f, %.4f)" % (sx(R.center(m)[0]), sy(R.center(m)[1])))
    for w in f.words:
        if a[0] < w[1] < a[1] and a[2] < w[2] < a[3]:
            b_, v = float(sx(w[1])), float(sy(w[2]))
            s1 = b_ < 2 / pi and O.minspeed(b_, v, O.sym(b_, v, 1)) > 0 and v > k1(b_)
            s2 = b_ < 2 / pi and v > k2(b_)
            pr = b_ < 2 / pi and v < kpf(b_) and s1
            e = np.interp(v, kk, ke) if kk.min() <= v <= kk.max() else (0 if v > kk.max() else 9)
            pd = np.interp(v, kp, kb) if kp.min() <= v <= kp.max() else e
            print(
                "   label",
                w[0],
                "at (%.3f, %.3f):" % (b_, v),
                "S1",
                ("elliptic" if v > kpf(b_) else "saddle") if s1 else "absent",
                "| S2",
                "saddle" if s2 else "absent",
                "| pair",
                "absent" if not (pr and b_ > e) else "elliptic" if b_ > pd else "unstable",
            )
pickle.dump(res, open("tmp/aud_pair.pkl", "wb"))
