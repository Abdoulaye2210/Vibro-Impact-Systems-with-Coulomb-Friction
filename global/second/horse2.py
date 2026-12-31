"""Second proof of the covering relations of the horseshoe with loops of 1, 7 and 9 flights at (beta, kappa) = (0.4, 2).

The first program (horse.cpp) covers the strips by boxes.  This one looks only at the boundary of every strip.  That is enough:
g^n is continuous and injective, so the image of a strip is the disc bounded by the image of its boundary; a flight that starts in a point
of a disc of pairs (phase, energy) is free of velocity zeros if this holds for the points of the boundary, because for a fixed phase the
speed increases with the energy; and the phase, the speed and the smallest speed of a flight take their extreme values on the boundary.
(Lemma on the boundary test in the paper.)

For each strip S of the node Q with the target Q' and n flights the program proves, with s the parameter of the sides u = l(s), u = r(s):
  1. l < r, the strips of one node are disjoint and lie strictly between the sides of the node;
  2. the n flights that start on the boundary of S have no velocity zero;
  3. g^n maps one side of S into {u' > R'(s')} and the other one into {u' < L'(s')};
  4. the points of the image of the upper and of the lower edge of S with L'(s') <= u' <= R'(s') satisfy s0' < s' < s1'.
The polygons are read from horse_polygons.txt (7 decimals, taken as exact numbers).  The sides of the strips are moved outward by SHIFT.
Ball arithmetic of python-flint; mean value form along each piece of the boundary.     Run: python3 horse2.py [file] > ../../logs/horse2.log
"""

import os, sys, time
from flint import arb, fmpq, ctx

ctx.prec = 80
HERE = os.path.dirname(os.path.abspath(__file__))
PI = arb.pi()
BE, KA = arb(fmpq(2, 5)), arb(2)
A_ = PI - BE.acos()
SA = A_.sin()
SHIFT = fmpq(3, 10**6)


def q(s):
    a, b = s.split(".")
    return fmpq(int(a + b), 10 ** len(b))


lines = (
    open(
        sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "figures", "data", "horse_polygons.txt")
    )
    .read()
    .split("\n")
)
P1, E1, U1, U2, S1, S2 = (arb(q(x)) for x in lines[0].split()[1:])
nodes, strips = {}, []
for l in lines[1:]:
    w = l.split()
    if not w:
        continue
    if w[0] == "node":
        cur = nodes.setdefault(w[1], {})
    elif w[0] == "strip":
        cur = {"from": w[1], "n": int(w[2]), "to": w[3]}
        strips.append(cur)
    elif w[0] in ("s", "L", "R", "l", "r"):
        cur[w[0]] = [q(x) for x in w[1:]]
DET = U1 * S2 - U2 * S1
det = float(DET)
lo, hi = (lambda x: float(x.lower())), (lambda x: float(x.upper()))


def step(c, X, d, h, info):
    """one flight: center c = (phase, speed) as balls, ranges X, derivatives d along the piece (|t| <= h).  Returns the same for the arrival"""
    (pc, wc), (px, wx), (dp, dw) = c, X, d
    th = info["th"].get(info["k"], None)
    pf, wf = float(pc.mid()), float(wc.mid())
    import math

    if th is None:
        th = 3.0
    for _ in range(60):  # floating point value of the time of the flight
        f = wf * th + math.cos(pf + th) - math.cos(pf) + th * math.sin(pf) - 0.2 * th * th - 2
        g = wf - math.sin(pf + th) + math.sin(pf) - 0.4 * th
        e = f / g if g else 1
        th -= max(-0.3, min(0.3, e))
        if abs(e) < 1e-15:
            break

    def newton(p, w, r):
        """encloses the time for all (phase, speed) in the balls p, w, with a trial radius r"""
        for _ in range(12):
            T = arb(th, r)
            m = arb(th)
            sp = p.sin()
            F = w * m + (p + m).cos() - p.cos() + m * sp - BE * m * m / 2 - KA
            u = w - (p + T).sin() + sp - BE * T
            if u.contains(0):
                return None
            N = m - F / u
            if T.contains_interior(N):
                return N
            r *= 2.5
        return None

    tc = newton(pc, wc, 1e-14 + 4 * float(pc.rad()) + 8 * float(wc.rad()))
    if tc is None:
        return None
    est = (abs(float(dp.abs_upper())) + 3 * float(dw.abs_upper())) * float(h) * 1.5 + 1e-14
    tx = newton(px, wx, est)
    if tx is None:
        return None
    s0, c0 = px.sin(), px.cos()
    s1, c1 = (px + tx).sin(), (px + tx).cos()
    u = wx - s1 + s0 - BE * tx
    Fp = -s1 + s0 + tx * c0
    dt = -(Fp * dp + tx * dw) / u
    tx2 = tc + dt * arb(0, h)
    tx = tx.intersection(tx2) if tx.overlaps(tx2) else tx
    s0, c0 = px.sin(), px.cos()
    s1, c1 = (px + tx).sin(), (px + tx).cos()
    u = wx - s1 + s0 - BE * tx
    Fp = -s1 + s0 + tx * c0
    dt = -(Fp * dp + tx * dw) / u
    # smallest speed of the flight: at its ends and at the phase pi - a, where the acceleration changes from negative to positive
    m = wx - SA + s0 - BE * (A_ - px)
    low = min(lo(wx), lo(u), lo(m))
    if low <= 0:
        return None
    info["speed"] = min(info["speed"], low)
    np_, nw = pc + tc - PI, wc - (pc + tc).sin() + pc.sin() - BE * tc
    ndp = dp + dt
    ndw = dw - c1 * (dp + dt) + c0 * dp - BE * dt
    H = arb(0, h)
    X1 = np_ + ndp * H
    Y1 = px + tx - PI
    Xp = X1.intersection(Y1) if X1.overlaps(Y1) else X1
    X2 = nw + ndw * H
    Xw = X2.intersection(u) if X2.overlaps(u) else X2
    info["ph"] = [min(info["ph"][0], lo(Xp)), max(info["ph"][1], hi(Xp))]
    info["th"][info["k"]] = th
    return (np_, nw), (Xp, Xw), (ndp, ndw)


def image(p0, p1, t0, t1, n, info):
    """enclosure of (u', s') for the piece t0 <= t <= t1 of the segment from p0 to p1 (exact points (u, s))"""
    tm, h = (t0 + t1) / 2, (t1 - t0) / 2
    u, s = p0[0] + (p1[0] - p0[0]) * tm, p0[1] + (p1[1] - p0[1]) * tm
    du, ds = arb(p1[0] - p0[0]), arb(p1[1] - p0[1])
    h = float(arb(h).upper()) * (1 + 1e-15)
    H = arb(0, h)
    u, s = arb(u), arb(s)
    pc, ec = P1 + u * U1 + s * S1, E1 + u * U2 + s * S2
    dp, de = du * U1 + ds * S1, du * U2 + ds * S2
    px, ex = pc + dp * H, ec + de * H
    wc, wx = (2 * ec).sqrt(), (2 * ex).sqrt()
    c, X, d = (pc, wc), (px, wx), (dp, de / wx)
    info["ph"] = [min(info["ph"][0], lo(px)), max(info["ph"][1], hi(px))]
    for k in range(n):
        info["k"] = k
        r = step(c, X, d, h, info)
        if r is None:
            return None
        c, X, d = r
    x, y = c[0] - P1, c[1] * c[1] / 2 - E1
    dx, dy = d[0], X[1] * d[1]
    uc, sc = (S2 * x - S1 * y) / DET, (U1 * y - U2 * x) / DET
    dU, dS = (S2 * dx - S1 * dy) / DET, (U1 * dy - U2 * dx) / DET
    return uc + dU * H, sc + dS * H


def side(N, key, sl, sh):
    """smallest and largest value of the polygon u = N[key](s) for sl <= s <= sh (extended by constants)"""
    S, V = N["fs"], N["f" + key]
    import bisect

    i, j = bisect.bisect_right(S, sl) - 1, bisect.bisect_left(S, sh)
    i, j = max(i, 0), min(max(j, 0), len(S) - 1)
    v = V[i : j + 1] if j >= i else [V[i]]
    return min(v) - 1e-12, max(v) + 1e-12


for N in nodes.values():
    N["fs"], N["fL"], N["fR"] = [float(x) for x in N["s"]], [float(x) for x in N["L"]], [float(x) for x in N["R"]]


def segment(p0, p1, n, test, info):
    """the piece [0, 1] of a segment, divided until every part passes the test"""
    st = [(fmpq(0), fmpq(1), 0)]
    cnt = 0
    while st:
        a, b, k = st.pop()
        own = dict(speed=9.0, ph=[9.0, -9.0], th=info["th"], k=0)
        I = image(p0, p1, a, b, n, own)
        cnt += 1
        if I is not None and test(*I):
            info["speed"] = min(info["speed"], own["speed"])
            info["ph"] = [min(info["ph"][0], own["ph"][0]), max(info["ph"][1], own["ph"][1])]
            continue
        if k > 22:
            print(
                "   not decided near (u, s) =",
                float(p0[0] + (p1[0] - p0[0]) * (a + b) / 2),
                float(p0[1] + (p1[1] - p0[1]) * (a + b) / 2),
                "image",
                I,
            )
            return None
        m = (a + b) / 2
        st += [(m, b, k + 1), (a, m, k + 1)]
    return cnt


t00 = time.time()
ok = True
total = 0
ph, sp = [9.0, -9.0], 9.0
for name, N in nodes.items():  # order of the sides at every corner of the polygons
    own = sorted((x for x in strips if x["from"] == name), key=lambda x: x["l"][0])
    for x in own:
        x["l"], x["r"] = [v - SHIFT for v in x["l"]], [v + SHIFT for v in x["r"]]
        assert x["s"] == N["s"]
    chain = [N["L"]] + [v for x in own for v in (x["l"], x["r"])] + [N["R"]]
    good = all(a < b for p, r in zip(chain, chain[1:]) for a, b in zip(p, r))
    ok &= good
    print(
        "node %s: s in [%s, %s], sides of the node and of its %d strips in the right order: %s"
        % (name, float(N["s"][0]), float(N["s"][-1]), len(own), good)
    )
for x in strips:
    T = nodes[x["to"]]
    n = x["n"]
    info = dict(speed=9.0, ph=[9.0, -9.0], th={}, k=0)
    S = x["s"]
    s0, s1 = arb(T["s"][0]), arb(T["s"][-1])
    cnt = 0
    right = lambda u, s: lo(u) > side(T, "R", lo(s), hi(s))[1]
    left = lambda u, s: hi(u) < side(T, "L", lo(s), hi(s))[0]
    inside = lambda u, s: right(u, s) or left(u, s) or (s > s0 and s < s1)
    m = len(S) // 2
    I = image((x["l"][m], S[m]), (x["l"][m], S[m]), fmpq(0), fmpq(0), n, info)
    lr = (left, right) if left(*I) else (right, left)
    fine = True
    for key, test in zip("lr", lr):
        for i in range(len(S) - 1):
            info["th"] = {}
            c = segment((x[key][i], S[i]), (x[key][i + 1], S[i + 1]), n, test, info)
            fine &= c is not None
            cnt += c or 0
    for i in (0, -1):
        info["th"] = {}
        c = segment((x["l"][i], S[i]), (x["r"][i], S[i]), n, inside, info)
        fine &= c is not None
        cnt += c or 0
    ok &= fine
    total += cnt
    ph = [min(ph[0], info["ph"][0]), max(ph[1], info["ph"][1])]
    sp = min(sp, info["speed"])
    print(
        "  %s -> %s, %d flights: %s, %d pieces of the boundary, smallest speed >= %.4f, phases in [%.4f, %.4f], %.0f s"
        % (
            x["from"],
            x["to"],
            n,
            "carried across" if fine else "NOT DECIDED",
            cnt,
            info["speed"],
            *info["ph"],
            time.time() - t00,
        ),
        flush=True,
    )
print(
    "all %d strips are carried across their targets: %s (%d pieces, smallest speed >= %.4f, phases of all impacts in [%.4f, %.4f], %.0f s)"
    % (len(strips), ok, total, sp, *ph, time.time() - t00)
)
