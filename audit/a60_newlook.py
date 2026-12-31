"""The graphs of the first set, which the other programs of this folder check, and those of the second set, which show the same
data in another look: reads both sets of files and compares them, panel by panel, in the coordinates of the data.

1. Curves and marks.  Every vertex of every curve and the center of every mark of an old graph has to lie on a curve or on a
   mark of the new graph, and the other way round, the words, their arrows, the walls and the lines of reference left out.
2. Clouds of points that are stored as pictures: every colored pixel of one graph lies next to a colored pixel of the other.
3. Maps: every color of the old map has to go over into one color of the new one; counted are the pixels for which it does.

Usage: python3 a60_newlook.py [name ...]      the names are those of the files, without .pdf"""

import sys, os, re, collections, numpy as np, pymupdf
import readfig as rf

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.environ.get("OLD_FIGS", os.path.join(HERE, "figs_1")) + "/"
NEW = os.environ.get("NEW_FIGS") or next(
    (
        q
        for q in (os.path.join(HERE, "..", "..", "figs"), os.path.join(HERE, "..", "figures", "figs"))
        if os.path.isdir(q)
    ),
    ".",
)
NEW += "/"
rf.MAP = False
FRAME = (90, 90, 90)  # frames and ticks of the new graphs


class Graph:
    """frames of the panels with their letters and scales, paths and pictures of a graph"""

    def __init__(s, path, new):
        s.doc = pymupdf.open(path)
        s.p = s.doc[0]
        s.new = new
        s.paths = []
        s.words = []
        for d in s.p.get_drawings():
            sub, cur = [], None
            for q in d["items"]:
                if q[0] == "l":
                    a, b = q[1], q[2]
                    if cur is None or abs(cur[-1][0] - a.x) + abs(cur[-1][1] - a.y) > 1e-3:
                        cur = [(a.x, a.y)]
                        sub.append(cur)
                    cur.append((b.x, b.y))
                elif q[0] == "c":
                    a = q[1]
                    if cur is None or abs(cur[-1][0] - a.x) + abs(cur[-1][1] - a.y) > 1e-3:
                        cur = [(a.x, a.y)]
                        sub.append(cur)
                    B = np.array([[z.x, z.y] for z in q[1:5]])
                    w = np.linspace(0, 1, 5)[1:, None]
                    cur += [
                        tuple(z)
                        for z in (1 - w) ** 3 * B[0]
                        + 3 * w * (1 - w) ** 2 * B[1]
                        + 3 * w * w * (1 - w) * B[2]
                        + w**3 * B[3]
                    ]
                elif q[0] == "re":
                    r = q[1]
                    sub.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)])
                    cur = None
                elif q[0] == "qu":
                    u = q[1]
                    sub.append([(z.x, z.y) for z in (u.ul, u.ur, u.lr, u.ll, u.ul)])
                    cur = None
            if sub:
                s.paths.append(
                    dict(
                        sub=[np.array(x) for x in sub],
                        stroke=rf.col(d.get("color")),
                        fill=rf.col(d.get("fill")),
                        width=d.get("width") or 0,
                        dash=d.get("dashes") not in ("[] 0", "", None),
                        rect=d["rect"],
                        seq=d["seqno"],
                    )
                )
        W = [
            [
                q["text"].strip().replace("\u2212", "-").replace("\u00a1", "-").replace("\u00bc", "\u03c0"),
                list(q["bbox"]),
                q["size"],
                l["dir"],
            ]
            for b in s.p.get_text("dict")["blocks"]
            for l in b.get("lines", [])
            for q in l["spans"]
            if q["text"].strip()
        ]
        for w in sorted(
            W, key=lambda w: w[1][0]
        ):  # a printed number can consist of several pieces, such as a minus sign and digits
            for v in s.words:
                if (
                    abs(v[2] - w[2]) < 0.3
                    and w[3] == v[3] == (1.0, 0.0)
                    and abs(v[1][1] + v[1][3] - w[1][1] - w[1][3]) < 9
                    and -1.5 < w[1][0] - v[1][2] < 1.7
                ):
                    v[0] += w[0]
                    v[1] = [v[1][0], min(v[1][1], w[1][1]), max(v[1][2], w[1][2]), max(v[1][3], w[1][3])]
                    break
            else:
                s.words.append(w)
        for w in s.words:
            w[0] = re.sub(r"(?<=\d):(?=\d)", ".", w[0])  # the letters of the formulas have a point of their own
        s.axes = s.frames()
        s.scales = [[s.scale(k, i) for i in (0, 1)] for k in range(len(s.axes))]
        s.share()
        s.letters = s.names()

    def frame_color(s, c):
        return c is not None and (max(abs(c[i] - FRAME[i]) for i in range(3)) < 4 if s.new else c == (0, 0, 0))

    def frames(s):
        """a frame has two horizontal and two vertical lines that meet in its corners"""
        h, v = [], []
        for q in s.paths:
            if not s.frame_color(q["stroke"]) or q["dash"] or len(q["sub"]) != 1 or len(q["sub"][0]) != 2:
                continue
            (a, b), (c, d) = q["sub"][0]
            if abs(b - d) < 1e-3 and abs(a - c) > 12:
                h.append((min(a, c), max(a, c), b))
            if abs(a - c) < 1e-3 and abs(b - d) > 12:
                v.append((min(b, d), max(b, d), a))
        A = []
        for y0, y1, x in v:
            for Y0, Y1, X in v:
                if X - x < 12 or abs(Y0 - y0) > 0.6 or abs(Y1 - y1) > 0.6:
                    continue
                if all(
                    any(abs(a - x) < 0.6 and abs(b - X) < 0.6 and abs(y - z) < 0.6 for a, b, y in h) for z in (y0, y1)
                ) and not any(abs(x - q[0]) + abs(X - q[1]) + abs(y0 - q[2]) + abs(y1 - q[3]) < 1 for q in A):
                    A.append((x, X, y0, y1))
        return sorted(A, key=lambda q: (round(q[2] / 8), q[0]))

    def numbers(s):
        """the printed numbers with their centers; powers of ten are put together from the ten and its exponent"""
        out = []
        for t, b, size, _ in s.words:
            x, y = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            if t == "10":
                e = [
                    w
                    for w in s.words
                    if w[2] < 0.85 * size
                    and -1.5 < w[1][0] - b[2] < 3
                    and 0 < b[3] - w[1][3] < 8
                    and re.fullmatch("-?\\d+", w[0])
                ]
                if e:
                    out.append((10.0 ** int(e[0][0]), 0.5 * (b[0] + e[0][1][2]), y, True))
                    continue
            if size < 7.5:
                continue  # an exponent
            if re.fullmatch(r"-?\d*\.?\d+", t):
                out.append((float(t), x, y, False))
            m = re.fullmatch(r"(-?)(\d*)\u03c0(/2)?", t)
            if m:
                out.append((float(m[1] + (m[2] or "1")) * np.pi / (2 if m[3] else 1), x, y, False))
        return out

    def scale(s, k, axis):
        """data value = (or log10 of it) c0*position + c1, from the tick marks and the printed numbers; None without two numbers"""
        x0, x1, y0, y1 = s.axes[k]
        T = []
        for q in s.paths:
            if not s.frame_color(q["stroke"]) or len(q["sub"]) != 1 or len(q["sub"][0]) != 2:
                continue
            (a, b), (c, d) = q["sub"][0]
            L = np.hypot(a - c, b - d)
            if not 0.8 < L < 8:
                continue
            if axis == 0 and abs(a - c) < 1e-3 and min(abs(b - y1), abs(d - y1)) < 0.4 and x0 - 0.3 < a < x1 + 0.3:
                T.append((a, L))
            if axis == 1 and abs(b - d) < 1e-3 and min(abs(a - x0), abs(c - x0)) < 0.4 and y0 - 0.3 < b < y1 + 0.3:
                T.append((b, L))
        P, T = [], sorted(
            set(round(z, 3) for z, L in T if L > 0.85 * max(q[1] for q in T))
        )  # only the long tick marks carry numbers
        for v, x, y, lg in s.numbers():  # every number belongs to the tick mark next to it
            z = x if axis == 0 else y
            if T and (
                (0 < y - y1 < 16 and x0 - 8 < x < x1 + 8) if axis == 0 else (0 < x0 - x < 28 and y0 - 6 < y < y1 + 6)
            ):
                t = min(T, key=lambda q: abs(q - z))
                if abs(t - z) < 6:
                    P.append((t, v, lg))
        best = None
        for log in (False, True):  # the scale that fits most of the numbers; a linear one if both fit equally well
            Q = [(p, np.log10(v) if log else v) for p, v, lg in P if not log or v > 0]
            for a in range(len(Q)):
                for b in range(a):
                    if Q[a][0] == Q[b][0] or Q[a][1] == Q[b][1]:
                        continue
                    c0 = (Q[a][1] - Q[b][1]) / (Q[a][0] - Q[b][0])
                    I = [q for q in Q if abs((q[1] - Q[a][1]) / c0 - q[0] + Q[a][0]) < 0.6]
                    key = (len(I), any(q[2] for q in P) == log)
                    if best is None or key > best[0]:
                        best = (key, log, I)
        if best is None or 2 * len(best[2]) < len(P):
            return None
        if (
            len(best[2]) == 2
            and not best[1]
            and len(P) == 2
            and min(v for _, v, _ in P) > 0
            and P[0][1] * P[1][1] == 1000
        ):
            best = (0, True, [(p, np.log10(v)) for p, v, _ in P])  # 10 and 100 alone stand on a logarithmic axis
        p, w = np.array(best[2]).T
        c = np.polyfit(p, w, 1)
        return dict(c=c, log=best[1], res=np.abs(np.polyval(c, p) - w).max() / abs(c[0]), n=len(p))

    def share(s):
        """panels without numbers take the scale of the panel below or beside them with the same edges"""
        for k, a in enumerate(s.axes):
            for i in (0, 1):
                if s.scales[k][i] is None:
                    c = [
                        (abs(b[2] - a[2]) + abs(b[0] - a[0]), j)
                        for j, b in enumerate(s.axes)
                        if s.scales[j][i] is not None
                        and abs(a[2 * i] - b[2 * i]) + abs(a[2 * i + 1] - b[2 * i + 1]) < 1
                    ]
                    if c:
                        s.scales[k][i] = dict(s.scales[min(c)[1]][i], shared=True)

    def names(s):
        """the letter of every frame, printed above it; a graph with one panel may have none"""
        out = []
        for x0, x1, y0, y1 in s.axes:
            c = [
                (abs(b[0] - x0) + abs(b[3] - y0), re.match(r"\(([a-h])\)", t)[1])
                for t, b, _, _ in s.words
                if re.match(r"\([a-h]\)", t) and abs(b[0] - x0) < 40 and -12 < y0 - 0.5 * (b[1] + b[3]) < 26
            ]
            out.append(min(c)[1] if c else "-")
        return out

    def value(s, k, P):
        P = np.atleast_2d(P)
        return np.column_stack(
            [
                10 ** np.polyval(q["c"], P[:, i]) if q["log"] else np.polyval(q["c"], P[:, i])
                for i, q in enumerate(s.scales[k])
            ]
        )

    def place(s, k, V):
        V = np.atleast_2d(V)
        with np.errstate(all="ignore"):
            return np.column_stack(
                [
                    ((np.log10(V[:, i]) if q["log"] else V[:, i]) - q["c"][1]) / q["c"][0]
                    for i, q in enumerate(s.scales[k])
                ]
            )


def elements(g, k, pad=6.0):
    """drawn elements of frame k without the frame and its ticks: curves (list of polylines) and marks (their centers), on the paper"""
    x0, x1, y0, y1 = g.axes[k]
    C, M = [], []
    for q in g.paths:
        r = np.concatenate(q["sub"])
        lo, hi = r.min(0), r.max(0)
        w, h = hi - lo
        if lo[0] < x0 - pad or hi[0] > x1 + pad or lo[1] < y0 - pad or hi[1] > y1 + pad:
            continue
        if w < 0.02 and h < 0.02:
            continue
        edge = lambda u, v: min(abs(u - v[0]), abs(u - v[1])) < 0.5
        if (
            g.frame_color(q["stroke"])
            and len(q["sub"]) == 1
            and len(q["sub"][0]) == 2
            and (
                (
                    w < 0.01
                    and (
                        h < 8
                        and (edge(lo[1], (y0, y1)) or edge(hi[1], (y0, y1)))
                        or edge(lo[0], (x0, x1))
                        and h > 0.9 * (y1 - y0)
                    )
                )
                or (
                    h < 0.01
                    and (
                        w < 8
                        and (edge(lo[0], (x0, x1)) or edge(hi[0], (x0, x1)))
                        or edge(lo[1], (y0, y1))
                        and w > 0.9 * (x1 - x0)
                    )
                )
            )
        ):
            continue
        full = (w < 0.01 and h > 0.98 * (y1 - y0)) or (
            h < 0.01 and w > 0.98 * (x1 - x0)
        )  # a line of reference through the whole panel
        area = (
            q["fill"] is not None and q["stroke"] is None and (w > 9 or h > 9)
        )  # a filled region: its edge is not a curve
        d = dict(
            sub=q["sub"],
            stroke=q["stroke"],
            fill=q["fill"],
            width=round(q["width"], 2),
            dash=q["dash"],
            w=w,
            h=h,
            full=full,
            area=area,
            seq=q["seq"],
            n=len(r),
            c=0.5 * (lo + hi),
        )
        if (
            g.new
            and q["stroke"] is not None
            and abs(q["width"] - 2.0) < 0.02
            and sum(q["stroke"]) > 480
            and len(r) > 60
        ):
            continue  # light edge around the letters of a word
        if (q["stroke"] == (255, 255, 255) and q["fill"] in (None, (255, 255, 255)) and q["width"] > 2) or (
            q["stroke"] is None and q["fill"] == (255, 255, 255)
        ):
            continue  # white ground under a mark or a word
        closed = len(q["sub"]) == 1 and len(r) > 3 and np.hypot(*(r[0] - r[-1])) < 0.01
        (
            M
            if (
                w < 9
                and h < 9
                and (
                    q["fill"] is not None
                    or len(r) > 2
                    or q["stroke"] is not None
                    and w < 7
                    and h < 7
                    and len(q["sub"]) > 1
                )
            )
            or (closed and w < 14 and h < 14 and not q["dash"])
            else C
        ).append(d)
    if g.new:  # the arrows that belong to words: a thin line and a small filled head at its end
        ink = lambda c: c is not None and max(abs(z - 77) for z in c) < 3
        L = [
            q
            for q in C + M
            if ink(q["stroke"]) and abs(q["width"] - 0.7) < 0.06 and not ink(q["fill"]) and len(q["sub"]) == 1
        ]
        P = np.vstack([q["sub"][0] for q in L]) if L else np.full((1, 2), 1e9)
        H = [q for q in M if ink(q["fill"]) and q["n"] <= 5 and np.hypot(*(P - q["c"]).T).min() < 3.2]
        ids = {id(q) for q in L + H}
        C, M = [q for q in C if id(q) not in ids], [q for q in M if id(q) not in ids]
    return C, M


def dense(L, step=0.1):
    """points on a polyline at distances of at most step"""
    L = np.asarray(L)
    d = np.hypot(*np.diff(L, axis=0).T)
    n = np.maximum(1, np.ceil(d / step).astype(int))
    return np.vstack(
        [L[:1]] + [L[i] + (L[i + 1] - L[i]) * np.linspace(0, 1, m + 1)[1:, None] for i, m in enumerate(n)]
    )


def pictures(g, k):
    """pictures that lie in frame k: colors, box on the paper, and whether it is a map (every pixel visible or not) or a cloud of points (soft edges)"""
    f = type("F", (), {})()
    f.doc = g.doc
    f.images = g.p.get_image_info(xrefs=True)
    out = []
    x0, x1, y0, y1 = g.axes[k]
    for i, im in enumerate(f.images):
        b = im["bbox"]
        if b[0] < x0 - 3 or b[2] > x1 + 3 or b[1] < y0 - 3 or b[3] > y1 + 3:
            continue
        A, bb, _ = rf.picture(f, i)
        out.append((A, bb, bool(((A[:, :, 3] == 0) | (A[:, :, 3] == 255)).all())))
    return out


def centers(A, b, mask=None):
    h, w = A.shape[:2]
    r, c = np.nonzero(np.ones((h, w), bool) if mask is None else mask)
    return np.column_stack([b[0] + (c + 0.5) * (b[2] - b[0]) / w, b[1] + (r + 0.5) * (b[3] - b[1]) / h])


TOTAL = collections.defaultdict(list)  # numbers of all graphs for the summary at the end


def compare(name, tol=0.6):
    """old graph against new graph; distances in points on the new page"""
    from scipy.spatial import cKDTree

    A, B = Graph(OLD + name + ".pdf", False), Graph(NEW + name + ".pdf", True)
    res = []
    if len(A.axes) != len(B.axes):
        print("  different numbers of panels")
        return
    for k in range(len(A.axes)):
        j = (
            [i for i, l in enumerate(B.letters) if l == A.letters[k]]
            if A.letters[k] != "-" and B.letters.count(A.letters[k]) == 1
            else [k]
        )
        j = j[0]
        x0, x1, y0, y1 = B.axes[j]
        Ca, Ma = elements(A, k)
        Cb, Mb = elements(B, j)
        move = lambda P: B.place(j, A.value(k, P))
        Pa, Pb = pictures(A, k), pictures(B, j)
        ax0, ax1, ay0, ay1 = A.axes[k]
        c = move([(ax0, ay0), (ax1, ay1)])
        c = np.where(np.isfinite(c), c, [[x0, y0], [x1, y1]])
        x0, x1, y0, y1 = (
            max(x0, c[0, 0]),
            min(x1, c[1, 0]),
            max(y0, c[0, 1]),
            min(y1, c[1, 1]),
        )  # the part of the plane that both panels show
        inn = (
            lambda P, e=0.2: np.isfinite(P).all(1)
            & (P[:, 0] > x0 - e)
            & (P[:, 0] < x1 + e)
            & (P[:, 1] > y0 - e)
            & (P[:, 1] < y1 + e)
        )
        cloud = lambda Z: [centers(q[0], q[1], q[0][:, :, 3] > 127) for q in Z if not q[2]]
        # everything drawn in the new and in the old panel, as points on the new page
        nil = [np.full((1, 2), 1e6)]
        Tb = (
            nil + [dense(L) for q in Cb + Mb for L in q["sub"] if len(L) > 1] + [q["c"][None] for q in Mb] + cloud(Pb)
        )
        Ta = (
            nil
            + [dense(move(L)) for q in Ca + Ma for L in q["sub"] if len(L) > 1 and np.isfinite(move(L)).all()]
            + [move(q["c"][None]) for q in Ma]
            + [move(P) for P in cloud(Pa)]
        )
        tb, ta = cKDTree(np.vstack(Tb)), cKDTree(np.vstack(Ta))
        line = "  (%s)" % A.letters[k]
        bad = []
        for tag, C, M, f, t in (("old", Ca, Ma, move, tb), ("new", Cb, Mb, lambda P: np.atleast_2d(P), ta)):
            cur, nv, mk, far = [], 0, [], 0
            for q in C:
                if q["area"]:
                    continue
                V = np.vstack([f(L) for L in q["sub"]])
                V = V[inn(V)]
                if not len(V):
                    continue
                d = t.query(V)[0]
                if d.max() <= tol:
                    cur.append(d.max())
                    nv += len(V)
                    TOTAL[tag + " curve"].append(d.max())
                elif q["full"]:
                    far += 1
                else:
                    bad.append(
                        (
                            tag,
                            "curve with %d vertices, color %s, width %s%s:"
                            % (q["n"], q["stroke"], q["width"], ", dashed" if q["dash"] else ""),
                            "%d of %d vertices off, largest distance %.2f pt" % ((d > tol).sum(), len(d), d.max()),
                            "x %.4g to %.4g, y %.4g to %.4g"
                            % (lambda Z: (Z[:, 0].min(), Z[:, 0].max(), Z[:, 1].min(), Z[:, 1].max()))(
                                np.vstack([(A.value(k, L) if tag == "old" else B.value(j, L)) for L in q["sub"]])
                            ),
                        )
                    )
            for q in M:
                V = f(q["c"][None])
                V = V[inn(V, 4)]
                if len(V):
                    d = t.query(V)[0].max()
                    mk.append(d)
                    TOTAL[tag + " mark" + (" missing" if d > 2.5 else "")].append(d)
                    if d > 2.5:
                        bad.append(
                            (
                                tag,
                                "mark with %d vertices, colors %s %s:" % (q["n"], q["stroke"], q["fill"]),
                                "%.2f pt" % d,
                                "at (%.4g, %.4g)"
                                % tuple((A.value(k, q["c"]) if tag == "old" else B.value(j, q["c"]))[0]),
                            )
                        )
            line += "  %s: %d curves, %d vertices, off by at most %.2f pt; %d marks%s" % (
                tag,
                len(cur),
                nv,
                max(cur, default=0),
                len(mk),
                (", %.2f pt" % max(mk) if mk else "") + ("; %d lines of reference only here" % far if far else ""),
            )
        for P, Q, w in ((Pa, Pb, "old"), (Pb, Pa, "new")):
            U = [q for q in P if not q[2]]
            Z = [q for q in Q if not q[2]]
            if U:
                X = np.vstack(cloud(U))
                X = move(X) if w == "old" else X
                X = X[inn(X, 0)]
                d = (tb if w == "old" else ta).query(X)[0]
                TOTAL["cloud"].append((len(d), (d > tol).sum(), d.max()))
                line += (
                    "\n       points stored as a picture, %s: %d pixels, %.3f%% of them farther than %.1f pt from the other graph, largest distance %.2f pt"
                    % (w, len(d), 100 * (d > tol).mean(), tol, d.max())
                )
        for a, b in zip([q for q in Pa if q[2]], [q for q in Pb if q[2]]):
            X = centers(b[0], b[1])
            Y = A.place(k, B.value(j, X))
            h, w = a[0].shape[:2]
            c = np.floor((Y[:, 0] - a[1][0]) / (a[1][2] - a[1][0]) * w).astype(int)
            r = np.floor((Y[:, 1] - a[1][1]) / (a[1][3] - a[1][1]) * h).astype(int)
            ok = (c > 1) & (c < w - 2) & (r > 1) & (r < h - 2)
            code = lambda Z: np.where(
                Z[..., 3] > 0, Z[..., 0].astype(int) * 65536 + Z[..., 1].astype(int) * 256 + Z[..., 2], -1
            )
            ca, cb = code(a[0]), code(b[0]).ravel()[ok]
            r, c = r[ok], c[ok]
            o = ca[r, c]
            good = np.zeros(len(o), bool)
            near = np.zeros(len(o), bool)
            pair = []
            for u in np.unique(cb):
                m = cb == u
                v, n = np.unique(o[m], return_counts=True)
                z = v[n.argmax()]
                good[m] = o[m] == z
                near[m] = np.any([ca[r[m] + dr, c[m] + dc] == z for dr in (-1, 0, 1) for dc in (-1, 0, 1)], 0)
                pair.append("%s from %s" % tuple("none" if q < 0 else "#%06x" % q for q in (u, z)))
            TOTAL["map"].append((len(o), (~good).sum(), (~near).sum()))
            line += (
                "\n       map: %d pixels, the color goes with the old color in %.3f%%, with that of the pixel or of a neighbor in %.4f%%   (%s)"
                % (
                    len(o),
                    100 * good.mean(),
                    100 * near.mean(),
                    ", ".join(pair) if len(pair) < 13 else "%d colors of a color scale" % len(pair),
                )
            )
        print(line)
        for q in bad:
            print("         ", *q)


if __name__ == "__main__":
    for n in sys.argv[1:] or sorted(f[:-4] for f in os.listdir(OLD) if f.endswith(".pdf")):
        print("=====", n)
        compare(n)
        sys.stdout.flush()
    T = TOTAL
    c, m = np.array(T["cloud"] or [(0, 0, 0)]), np.array(T["map"] or [(0, 0, 0)])
    print("\nSummary, distances in points on the page (1 pt = 0.35 mm)")
    print(
        "  curves: %d of the old graphs, off by at most %.2f; %d of the new graphs, off by at most %.2f"
        % (len(T["old curve"]), max(T["old curve"], default=0), len(T["new curve"]), max(T["new curve"], default=0))
    )
    print(
        "  marks: %d of the old graphs, off by at most %.2f, and %d without a counterpart; %d of the new graphs, off by at most %.2f, and %d without a counterpart"
        % (
            len(T["old mark"]),
            max(T["old mark"], default=0),
            len(T["old mark missing"]),
            len(T["new mark"]),
            max(T["new mark"], default=0),
            len(T["new mark missing"]),
        )
    )
    print(
        "  clouds of points: %d pixels, %d of them farther than 0.6 from the other graph, largest distance %.2f"
        % (c[:, 0].sum(), c[:, 1].sum(), c[:, 2].max())
    )
    print(
        "  maps: %d pixels, %.2f%% in the region of the same color, %.4f%% in it or next to its edge"
        % (
            m[:, 0].sum(),
            100 - 100 * m[:, 1].sum() / max(1, m[:, 0].sum()),
            100 - 100 * m[:, 2].sum() / max(1, m[:, 0].sum()),
        )
    )
