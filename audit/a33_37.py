"""Figures 39 to 43."""

import numpy as np, aud as A, readfig as R, orb as O, time
from scipy.spatial import cKDTree
import pymupdf

src = open("a19_22.py").read()
exec(src[src.index("pi=np.pi; T=2*pi") : src.index("p=A.par(.4,2.); print('--- Figure 23')")])
p = A.par(0.4, 2.0)
parts = globals().get("PARTS", "33 34 35 36").split()
S1 = A.fixed(p, (0.343526, 0.77532))[0]
S2 = A.fixed(p, O.state(0.4, 2.0, O.sym(0.4, 2.0, 2)))[0]
zA = A.fixed(p, (0.10028, 0.541943))[0]
zB = A.fixed(p, (0.559163, 1.06697))[0]
if "33" in parts:
    print("--- Figure 39")
    f = R.Fig("regimemap.pdf")
    print(
        "frames",
        [tuple(round(float(v), 1) for v in a) for a in f.axes],
        "pictures",
        [(i["width"], i["height"], [round(v) for v in i["bbox"]]) for i in f.images],
    )
    g, D = A.regime_many(p, grid(-1, 1, 1000, -2.2, 2.2, 1100))
    print(
        "shares a, b, c, d: %s %%, largest factor %.4f, smallest %.1e"
        % (np.round(100 * np.bincount(g, minlength=4) / len(g), 3), D[g == 1].max(), D[g == 1].min())
    )
    G = g.reshape(1100, 1000)
    D = D.reshape(1100, 1000)
    sx = R.scale(f, 0, "x")
    sy = R.scale(f, 0, "y")
    im, ix, iy = look(f, 0, sx, sy, -1, 1, 1000, -2.2, 2.2, 1100)
    c = im[:, :, :3].astype(int)
    w = (im[:, :, 3] < 128) | (c.min(2) > 240)
    K = np.where(
        w,
        2,
        np.where(
            (c[:, :, 2] > 200) & (c[:, :, 0] < 60),
            0,
            np.where((c[:, :, 0] > 200) & (c[:, :, 2] < 60), 1, np.where(c.max(2) < 60, 3, -1)),
        ),
    )
    print("(a) colors agree on %.4f%% of %s pixels" % (100 * (K == G[np.ix_(iy, ix)]).mean(), K.shape))
    j = 1
    sX = R.scale(f, 1, "x")
    R.MAP = False
    im, ix, iy = look(f, 1, sX, sy, -1, 1, 1000, -2.2, 2.2, 1100)
    R.MAP = True
    cls, lab = R.color_bar(f)
    wh = (im[:, :, 3] < 128) | (im[:, :, :3].min(2) > 250)
    g_ = G[np.ix_(iy, ix)]
    d_ = np.log10(np.maximum(D[np.ix_(iy, ix)], 1e-4))
    m = (~wh) & (g_ == 1)
    e, far = R.in_class(im[:, :, :3][m], cls, d_[m])
    print(
        "(b) color bar",
        lab,
        "classes",
        [(round(l, 3), round(h, 3)) for _, l, h in cls],
        "; white where the regime is not (b): %.4f%%" % (100 * (wh == (g_ != 1)).mean()),
        "recomputed value in the class of the color on %.3f%% of the pixels, distance from the class 99.9%% %.3f; colors off those of the bar by at most %.1f"
        % (100 * (e < 0.004).mean(), np.quantile(e, 0.999), far),
    )
if "34" in parts:
    print("--- Figure 40")
    f = R.Fig("firstzero.pdf")
    q = np.load("tmp/aud_zero.npz")
    print(
        "frames",
        [tuple(round(float(v), 1) for v in a) for a in f.axes],
        "pictures",
        [(i["width"], i["height"], [round(v) for v in i["bbox"]]) for i in f.images],
    )
    cls, lab = R.color_bar(f, log=True)
    print("color bar", lab, "classes", [(round(10**l, 3), round(10**h, 3)) for _, l, h in cls])
    for i, (tz, box, n, nm) in enumerate(
        (
            (q["tb"], (-1, 1, 1000, -2.2, 2.2, 1100), 400, "a"),
            (q["tw"], (-0.95, 0.95, 1120, 0.25, 1.40, 840), 1200, "b"),
        )
    ):
        sx = R.scale(f, i, "x")
        sy = R.scale(f, i, "y")
        R.MAP = False
        im, ix, iy = look(f, i, sx, sy, *box)
        R.MAP = True
        wh = (im[:, :, 3] < 128) | (im[:, :, :3].min(2) > 250)
        t = tz.reshape(box[5], box[2])[np.ix_(iy, ix)]
        m = (~wh) & (t < n)
        r = np.clip(np.log10(np.maximum(t, 1e-9)), -1, 3)
        print(
            "(%s) white where no zero within %d periods: agrees on %.4f%%; recomputed time in the class of the color on %.4f%% of the pixels, distance from the class 99.9%% %.3f; share within one period %.2f%%, median %.4f"
            % (
                nm,
                n,
                100 * (wh == (t >= n)).mean(),
                *(lambda e: (100 * (e < 0.004).mean(), np.quantile(e, 0.999)))(
                    R.in_class(im[:, :, :3][m], cls, r[m])[0]
                ),
                100 * (tz < 1).mean(),
                np.median(tz),
            )
        )
        print(
            "    marks",
            [
                (q_["stroke"], q_["fill"], round(float(sx(R.center(q_)[0])), 3), round(float(sy(R.center(q_)[1])), 3))
                for q_ in R.marks(f, i, maxsize=12)
            ],
        )
if "36" in parts:
    print("--- Figure 42")
    f = R.Fig("nearA.pdf")
    fr = sorted(range(len(f.axes)), key=lambda i: (round(f.axes[i][2]), f.axes[i][0]))
    att = A.strobe(p, (1.0, 0.0), 61000)[0][1000:]
    for r, (d, c) in enumerate(((0, "blue"), (0.005, "green"), (0.012, "#bf00bf"), (0.019, "red"))):
        z = zA + np.array([0, d])
        i, j = fr[2 * r], fr[2 * r + 1]
        ib = fr[4] if r < 3 else fr[6]
        jb = fr[5] if r < 3 else fr[7]
        tz = A.first_zero(p, z, 20000)
        sx = R.scale(f, ib, "x")
        sy = R.scale(f, i, "y")
        X = R.inv(sx, f.axes[ib][0], f.axes[ib][1])
        Y = R.inv(sy, f.axes[i][3], f.axes[i][2])
        t0, t1 = float(sx(f.axes[ib][0])), float(sx(f.axes[ib][1]))
        t0 = round(t0)
        t1 = round(t1)
        E = A.events(p, z, t1 * T)
        tt = np.unique(np.r_[np.linspace(t0 * T, t1 * T, 40001), E[E[:, 0] > t0 * T, 0]])
        w = A.trace(p, z, np.r_[0, tt])[1:]
        ln = [
            s
            for l in f.paths
            if l["stroke"] in (c, "black")
            and l["width"]
            and abs(l["width"] - 1.1) < 0.05
            and l["rect"].y0 > f.axes[i][2] - 4
            and l["rect"].y1 < f.axes[i][3] + 4
            and l["rect"].x1 < f.axes[i][1] + 60
            and l["rect"].x0 < f.axes[i][1]
            and l["dash"] in ("[] 0", "", None)
            for s in l["sub"]
        ]
        V = np.vstack(ln)
        V = V[(V[:, 0] >= f.axes[i][0] - 0.1) & (V[:, 0] <= f.axes[i][1] + 0.1)]
        print(
            "d = %.3f: window %d..%d, first zero %.4f T; curve vertices off by %.2f pt; rests in the window %s"
            % (
                d,
                t0,
                t1,
                tz,
                R.seg_dist(V, np.c_[X(tt / T), Y(w[:, 0])]).max(),
                np.round(E[(E[:, 1] == 4) & (E[:, 0] > t0 * T), 0] / T, 3),
            ),
            " green segments",
            sum(
                1
                for l in f.paths
                if l["stroke"] == "green" and l["width"] and abs(l["width"] - 3) < 0.1 and R.inside(f, i, l, 3)
            ),
            "green line",
            [round(float(sx(l["sub"][0][0, 0])), 3) for l in R.lines(f, i, "green", dash=True)],
        )
        sX = R.scale(f, jb, "x")
        sY = R.scale(f, j, "y")
        pic = [
            m
            for m in range(len(f.images))
            if f.images[m]["bbox"][1] > f.axes[j][2] - 4 and f.images[m]["bbox"][3] < f.axes[j][3] + 4
        ]
        o, fz = A.strobe(p, z, 800)
        for m in pic:
            im, _, _ = R.picture(f, m)
            px, py = R.pixel_xy(f, m, sX, sY, im.shape)
            iy, ix = np.where(im[:, :, 3] > 128)
            D = np.c_[px[ix], py[iy]]
            sc = np.array([px[1] - px[0], abs(py[1] - py[0])])
            S = o if r < 3 else att
            print(
                "     dots: farthest pixel from the recomputed set %.1f, farthest point of the set from a pixel %.1f"
                % (cKDTree(S / sc).query(D / sc)[0].max(), cKDTree(D / sc).query(S / sc)[0].max())
            )
        if r == 3:
            R1 = [q_ for q_ in f.paths if q_["fill"] == "red" and R.inside(f, j, q_, 3)]
            pts = np.array([[float(sX(R.center(q_)[0])), float(sY(R.center(q_)[1]))] for q_ in R1])
            n = int(tz)
            print(
                "     red dots %d, off the first %d states by %.4f"
                % (len(pts), n + 1, cKDTree(np.vstack([z, o[:n]])).query(pts)[0].max() if len(pts) else -1)
            )
        print(
            "     circle",
            [
                (q_["fill"], round(float(sX(R.center(q_)[0])), 4), round(float(sY(R.center(q_)[1])), 4))
                for q_ in R.marks(f, j, "black")
            ][:3],
        )
if "35" in parts:
    print("--- Figure 41")
    f = R.Fig("manifolds.pdf")
    print(
        "frames",
        [tuple(round(float(v), 1) for v in a) for a in f.axes],
        "pictures",
        [(i["width"], i["height"], [round(v) for v in i["bbox"]]) for i in f.images],
    )

    def eig(z):
        l, V = [q.real for q in np.linalg.eig(A.tangent(p, z))]
        i = int(np.argmax(np.abs(l)))
        return l[i], V[:, i] * np.sign(V[0, i]), l[1 - i], V[:, 1 - i] * np.sign(V[0, 1 - i])

    lu, eu, ls, es = eig(S1)
    l2, e2, m2, f2 = eig(S2)
    print("multipliers S1 %.4f %.4f, S2 %.2f %.6f" % (lu, ls, l2, m2))

    def dist_back(z, S, fwd, K):
        """smallest distance to the saddle S along the orbit backward (unstable manifold) or forward (stable manifold)"""
        q = np.array(z, float)
        best = np.hypot(*(q - S).T)
        al = np.ones(len(q), bool)
        for _ in range(K):
            o, g = (A.lock_many if fwd else A.back_many)(p, q, 1)
            al &= g == 0
            q = np.where(al[:, None], o, q)
            d = np.hypot(*(q - S).T)
            best = np.where(al, np.minimum(best, d), best)
        return best

    # which pictures belong to which frame
    for k, nm in enumerate("abcd"):
        a = f.axes[k]
        sx = R.scale(f, k, "x")
        sy = R.scale(f, k, "y")
        P = [
            i
            for i in range(len(f.images))
            if a[0] - 4 < (f.images[i]["bbox"][0] + f.images[i]["bbox"][2]) / 2 < a[1] + 4
            and a[2] - 4 < (f.images[i]["bbox"][1] + f.images[i]["bbox"][3]) / 2 < a[3] + 4
        ]
        print("(%s) x %.3f..%.3f v %.3f..%.3f, pictures %s" % (nm, sx(a[0]), sx(a[1]), sy(a[3]), sy(a[2]), P))
        rng = np.random.default_rng(k)
        for i in P:
            im, _, _ = R.picture(f, i)
            px, py = R.pixel_xy(f, i, sx, sy, im.shape)
            on = im[:, :, 3] > 200
            c = im[:, :, :3].astype(int)
            for cn, cv in (("red", (255, 0, 0)), ("blue", (0, 0, 255)), ("green", (0, 128, 0))):
                m = on & (np.abs(c - np.array(cv)).max(2) < 20)
                if m.sum() < 50:
                    continue
                iy, ix = np.where(m)
                s = rng.choice(len(ix), min(3000, len(ix)), replace=False)
                Z = np.c_[px[ix[s]], py[iy[s]]]
                ok = np.abs(Z[:, 0]) < 1
                Z = Z[ok]
                fw = cn != "red"
                S = S2 if (nm == "d" and cn != "green") else S1
                K = 6 if S is S2 else 20
                d = dist_back(Z, S, fw, K)
                r = np.c_[rng.uniform(px.min(), px.max(), 3000), rng.uniform(py.min(), py.max(), 3000)]
                r = r[np.abs(r[:, 0]) < 1]
                dr = dist_back(r, S, fw, K)
                w = abs(px[1] - px[0])
                print(
                    "     picture %d %s: %d pixels (pixel %.5f); smallest distance to the saddle along the orbit: median %.4f, 90%% %.4f; random states of the frame: median %.4f, 10%% %.4f"
                    % (i, cn, m.sum(), w, np.median(d), np.quantile(d, 0.9), np.median(dr), np.quantile(dr, 0.1))
                )
        print(
            "     marks",
            [
                (q_["stroke"], q_["fill"], round(float(sx(R.center(q_)[0])), 4), round(float(sy(R.center(q_)[1])), 4))
                for q_ in R.marks(f, k, maxsize=12)
            ][:60],
        )
