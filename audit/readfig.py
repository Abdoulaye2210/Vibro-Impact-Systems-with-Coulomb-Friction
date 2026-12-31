"""Reads the plotted data back out of a figure file (PDF): frames of the panels, tick marks with their numbers, curves, markers, pictures.
Coordinates are turned into data values with the tick marks and the printed tick labels only, as a reader would do it.
"""

import pymupdf, numpy as np, re, os

FIGS = os.environ.get(
    "AUDIT_FIGS", "figs_1/"
)  # the first set of graphs; a60_newlook.py compares them with the later ones


def col(c):
    return None if c is None else tuple(int(round(255 * x)) for x in c)


NAME = {
    (0, 0, 0): "black",
    (0, 0, 255): "blue",
    (255, 0, 0): "red",
    (0, 128, 0): "green",
    (0, 127, 0): "green",
    (255, 0, 255): "magenta",
    (0, 191, 191): "teal",
    (191, 191, 0): "olive",
    (255, 255, 255): "white",
}
# the colors of the graphs, with the names that the checks use for them
INK = {
    "#1f77b4": (0, 0, 255),
    "#d62728": (255, 0, 0),
    "#2ca02c": (0, 128, 0),
    "#9467bd": (191, 0, 191),
    "#17becf": (0, 191, 191),
    "#ff7f0e": (191, 191, 0),
    "#edb120": (191, 191, 0),
    "#7f7f7f": (140, 140, 140),
    "#5ba3d9": (0, 0, 255),
    "#e66a5c": (255, 0, 0),
}
INK = {tuple(int(k[i : i + 2], 16) for i in (1, 3, 5)): v for k, v in INK.items()}
MAP = True  # set to False to read the pixels of a picture with a color scale


def cname(c):
    c = col(c) if c is not None else None
    if c is None:
        return None
    c = INK.get(c, c)
    if c in NAME:
        return NAME[c]
    if max(c) - min(c) < 6:
        return "gray%d" % c[0]
    return "#%02x%02x%02x" % c


class Fig:
    def __init__(s, name):
        s.doc = pymupdf.open(FIGS + name if "/" not in name else name)
        s.p = s.doc[0]
        s.H = s.p.rect.height
        s.W = s.p.rect.width
        s.paths = []
        for d in s.p.get_drawings():
            it = d["items"]
            P = []
            closed = d.get("closePath")
            sub = []
            cur = None
            for q in it:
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
                    for w in np.linspace(0, 1, 5)[1:]:
                        z = (
                            (1 - w) ** 3 * np.array([q[1].x, q[1].y])
                            + 3 * w * (1 - w) ** 2 * np.array([q[2].x, q[2].y])
                            + 3 * w * w * (1 - w) * np.array([q[3].x, q[3].y])
                            + w**3 * np.array([q[4].x, q[4].y])
                        )
                        cur.append(tuple(z))
                elif q[0] == "re":
                    r = q[1]
                    sub.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)])
                    cur = None
                elif q[0] == "qu":
                    u = q[1]
                    sub.append(
                        [(u.ul.x, u.ul.y), (u.ur.x, u.ur.y), (u.lr.x, u.lr.y), (u.ll.x, u.ll.y), (u.ul.x, u.ul.y)]
                    )
                    cur = None
            s.paths.append(
                dict(
                    sub=[np.array(x) for x in sub],
                    rgb=col(d.get("fill")),
                    stroke=cname(d.get("color")),
                    fill=cname(d.get("fill")),
                    width=d.get("width"),
                    dash=d.get("dashes"),
                    type=d["type"],
                    seq=d["seqno"],
                    rect=d["rect"],
                )
            )
        s.words = []
        for b in s.p.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                for sp in l["spans"]:
                    t = sp["text"].strip()
                    if t:
                        x0, y0, x1, y1 = sp["bbox"]
                        s.words.append((t, (x0 + x1) / 2, (y0 + y1) / 2, sp["size"], sp["font"], x0, y0, x1, y1))
        s.images = []
        for im in s.p.get_image_info(xrefs=True):
            s.images.append(im)
        s.axes = s._axes()
        if s.axes:  # the legend below the panels is not data
            y = max(a[3] for a in s.axes)
            s.paths = [q for q in s.paths if q["rect"].y0 < y + 8]
            s.words = [w for w in s.words if w[2] < y + 31]

    def _axes(s):
        # a frame is made of two horizontal and two vertical long black lines that meet in the corners
        h = []
        v = []
        for q in s.paths:
            if (
                q["stroke"] != "black"
                or q["dash"] not in ("[] 0", "", None)
                or len(q["sub"]) != 1
                or len(q["sub"][0]) != 2
            ):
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
                t = any(abs(a - x) < 0.6 and abs(b - X) < 0.6 and abs(y - y0) < 0.6 for a, b, y in h)
                u = any(abs(a - x) < 0.6 and abs(b - X) < 0.6 and abs(y - y1) < 0.6 for a, b, y in h)
                if (
                    t
                    and u
                    and not any(abs(x - q[0]) + abs(X - q[1]) + abs(y0 - q[2]) + abs(y1 - q[3]) < 1 for q in A)
                ):
                    A.append((x, X, y0, y1))
        A.sort(key=lambda q: (round(q[2] / 8), q[0]))
        return A

    def ticks(s, k):
        """tick marks on the bottom and the left side of frame k, with labels"""
        x0, x1, y0, y1 = s.axes[k]
        X = []
        Y = []
        for q in s.paths:
            if q["stroke"] != "black" or len(q["sub"]) != 1 or len(q["sub"][0]) != 2:
                continue
            (a, b), (c, d) = q["sub"][0]
            L = np.hypot(a - c, b - d)
            if L > 8 or L < 0.8:
                continue
            if abs(a - c) < 1e-3 and min(abs(b - y1), abs(d - y1)) < 0.3 and x0 - 0.3 < a < x1 + 0.3:
                X.append((a, L))
            if abs(b - d) < 1e-3 and min(abs(a - x0), abs(c - x0)) < 0.3 and y0 - 0.3 < b < y1 + 0.3:
                Y.append((b, L))
        return sorted(set((round(a, 3), round(l, 2)) for a, l in X)), sorted(
            set((round(a, 3), round(l, 2)) for a, l in Y)
        )


def num(t):
    t = t.replace("\u2212", "-").replace("−", "-")
    try:
        return float(t)
    except ValueError:
        return None


def _labels(f, k, axis):
    """printed numbers next to the tick marks of frame k: list of (tick position, value)"""
    x0, x1, y0, y1 = f.axes[k]
    X, Y = f.ticks(k)
    out = []
    for pos, _ in (X if axis == "x" else Y):
        best = None
        for w in f.words:
            v = num(w[0])
            if v is None:
                continue
            if axis == "x" and abs(w[1] - pos) < 3.2 and 0 < w[2] - y1 < 15:
                d = abs(w[1] - pos)
            elif axis == "y" and abs(w[2] - pos) < 3.2 and 0 < x0 - w[1] < 22:
                d = abs(w[2] - pos)
            else:
                continue
            if best is None or d < best[0]:
                best = (d, v)
        if best:
            out.append((pos, best[1]))
    return out


def scale(f, k, axis, labels=None, log=False):
    """function from paper coordinates to data values, from the tick marks and their numbers"""
    L = labels or _labels(f, k, axis)
    p = np.array([a for a, _ in L])
    v = np.array([b for _, b in L], float)
    if len(p) < 2:
        return None
    if log:
        v = np.log10(v)
    c = np.polyfit(p, v, 1)
    res = np.abs(np.polyval(c, p) - v).max()
    g = (lambda q: 10 ** np.polyval(c, q)) if log else (lambda q: np.polyval(c, q))
    g.res = res
    g.n = len(p)
    g.per_pt = abs(c[0])
    return g


def inside(f, k, q, pad=1.0):
    x0, x1, y0, y1 = f.axes[k]
    r = np.concatenate(q["sub"])
    return (
        (r[:, 0] > x0 - pad).all()
        and (r[:, 0] < x1 + pad).all()
        and (r[:, 1] > y0 - pad).all()
        and (r[:, 1] < y1 + pad).all()
    )


def is_tick(f, k, q):
    if q["stroke"] != "black" or len(q["sub"]) != 1 or len(q["sub"][0]) != 2:
        return False
    x0, x1, y0, y1 = f.axes[k]
    (a, b), (c, d) = q["sub"][0]
    L = np.hypot(a - c, b - d)
    on = lambda u, v: min(abs(u - v[0]), abs(u - v[1])) < 0.4
    if L < 8 and abs(a - c) < 1e-3 and (on(b, (y0, y1)) or on(d, (y0, y1))):
        return True
    if L < 8 and abs(b - d) < 1e-3 and (on(a, (x0, x1)) or on(c, (x0, x1))):
        return True
    if L > 12 and ((abs(b - d) < 1e-3 and on(b, (y0, y1))) or (abs(a - c) < 1e-3 and on(a, (x0, x1)))):
        return True
    return False


def content(f, k, pad=1.0):
    """drawn elements of frame k without the frame and its ticks"""
    return [q for q in f.paths if q["type"] != "clip" and inside(f, k, q, pad) and not is_tick(f, k, q)]


def describe(q):
    r = np.concatenate(q["sub"])
    w = r[:, 0].max() - r[:, 0].min()
    h = r[:, 1].max() - r[:, 1].min()
    return dict(
        n=len(r),
        parts=len(q["sub"]),
        w=round(w, 1),
        h=round(h, 1),
        stroke=q["stroke"],
        fill=q["fill"],
        width=None if q["width"] is None else round(q["width"], 2),
        dash=q["dash"],
        x=round((r[:, 0].max() + r[:, 0].min()) / 2, 2),
        y=round((r[:, 1].max() + r[:, 1].min()) / 2, 2),
    )


def summary(name):
    f = Fig(name)
    print("=====", name, "%.0f x %.0f pt" % (f.W, f.H), len(f.axes), "frames,", len(f.images), "pictures")
    for k, a in enumerate(f.axes):
        X = _labels(f, k, "x")
        Y = _labels(f, k, "y")
        sx = scale(f, k, "x") if len(X) > 1 else None
        sy = scale(f, k, "y") if len(Y) > 1 else None
        print(
            " frame",
            k,
            [round(float(z), 1) for z in a],
            "x labels",
            [v for _, v in X],
            "res",
            None if sx is None else "%.1e" % sx.res,
            "y labels",
            [v for _, v in Y],
            "res",
            None if sy is None else "%.1e" % sy.res,
        )
        if sx and sy:
            print("    range x %.4g .. %.4g   y %.4g .. %.4g" % (sx(a[0]), sx(a[1]), sy(a[3]), sy(a[2])))
        C = {}
        for q in content(f, k):
            d = describe(q)
            small = d["w"] < 9 and d["h"] < 9
            key = (
                ("mark" if small else "line"),
                d["stroke"],
                d["fill"],
                d["width"],
                str(d["dash"]),
                (d["w"], d["h"], d["n"]) if small else "",
            )
            C.setdefault(key, []).append(d)
        for key, v in C.items():
            print("    ", key, "x", len(v), "" if key[0] == "mark" else "points " + str([d["n"] for d in v][:8]))
    return f


def picture(f, i):
    """pixels of the i-th picture as RGBA array, and its box on the paper"""
    im = f.images[i]
    x = pymupdf.Pixmap(f.doc, im["xref"])
    if x.colorspace is None or x.colorspace.n != 3:
        x = pymupdf.Pixmap(pymupdf.csRGB, x)
    a = np.frombuffer(x.samples, np.uint8).reshape(x.h, x.w, x.n)[:, :, :3].copy()
    s = f.doc.xref_get_key(im["xref"], "SMask")
    al = np.full((x.h, x.w), 255, np.uint8)
    if s[0] == "xref":
        m = pymupdf.Pixmap(f.doc, int(s[1].split()[0]))
        al = np.frombuffer(m.samples, np.uint8).reshape(m.h, m.w, m.n)[:, :, 0].copy()
    b = a.astype(np.int16)
    if MAP:
        for c, v in INK.items():
            a[np.abs(b - np.array(c)).max(2) <= 6] = v  # muted colors under the values that the checks know
    return np.dstack([a, al]), im["bbox"], im.get("transform")


def pixel_xy(f, i, sx, sy, shape):
    """data coordinates of the centers of the pixel columns and rows"""
    b = f.images[i]["bbox"]
    h, w = shape[:2]
    return sx(b[0] + (np.arange(w) + 0.5) * (b[2] - b[0]) / w), sy(b[1] + (np.arange(h) + 0.5) * (b[3] - b[1]) / h)


def seg_dist(P, L):
    """distance of the points P from the polyline L"""
    P = np.atleast_2d(P)
    a = L[:-1]
    d = L[1:] - a
    n = (d**2).sum(1)
    n[n == 0] = 1
    out = np.empty(len(P))
    for i in range(0, len(P), 2000):
        q = P[i : i + 2000, None, :] - a[None]
        t = np.clip((q * d[None]).sum(2) / n[None], 0, 1)
        out[i : i + 2000] = np.sqrt(((q - t[:, :, None] * d[None]) ** 2).sum(2).min(1))
    return out


def gap(drawn, true):
    """largest distance on the paper between two lines, both ways, in points; lines are lists of arrays (n,2)"""
    D = [np.asarray(d) for d in drawn if len(d) > 1]
    Tt = [np.asarray(d) for d in true if len(d) > 1]
    a = max(np.min([seg_dist(d, t) for t in Tt], 0).max() for d in D)
    b = max(np.min([seg_dist(t, d) for d in D], 0).max() for t in Tt)
    return a, b


def inv(g, p0, p1):
    """inverse of a linear scale"""
    v0, v1 = g(p0), g(p1)
    return lambda v: p0 + (np.asarray(v) - v0) * (p1 - p0) / (v1 - v0)


def center(q):
    r = np.concatenate(q["sub"])
    return np.array([(r[:, 0].max() + r[:, 0].min()) / 2, (r[:, 1].max() + r[:, 1].min()) / 2])


def marks(f, k, stroke=None, fill=None, maxsize=9, width=None):
    out = []
    for q in content(f, k, pad=6.0):
        d = describe(q)
        if d["w"] >= maxsize or d["h"] >= maxsize or (d["w"] == 0 and d["h"] == 0):
            continue
        if stroke is not None and q["stroke"] != stroke:
            continue
        if fill is not None and q["fill"] != fill:
            continue
        if width is not None and (q["width"] is None or abs(q["width"] - width) > 0.06):
            continue
        out.append(q)
    return out


def lines(f, k, stroke=None, dash=None, width=None, minsize=9, pad=1.0):
    out = []
    for q in content(f, k, pad=pad):
        d = describe(q)
        if q["stroke"] is None or (d["w"] < minsize and d["h"] < minsize):
            continue
        if stroke is not None and q["stroke"] != stroke:
            continue
        if dash is not None and (q["dash"] in ("[] 0", "", None)) == dash:
            continue
        if width is not None and abs(q["width"] - width) > 0.06:
            continue
        out.append(q)
    return out


def color_bar(f, log=False):
    """classes of the color bar right of the panels, from its printed numbers: list of (color, lower value, upper value)"""
    x = max(a[1] for a in f.axes if a[1] - a[0] > 30)
    q = [
        p
        for p in f.paths
        if p["rgb"] and p["rect"].x0 > x + 2 and 6 < p["rect"].width < 16 and p["rgb"] != (255, 255, 255)
    ]
    r = max(p["rect"].x1 for p in q)
    lab = sorted((w[2], num(w[0])) for w in f.words if num(w[0]) is not None and 0 < w[1] - r < 24)
    v = np.array([l[1] for l in lab], float)
    g = np.polyfit([l[0] for l in lab], np.log10(v) if log else v, 1)
    return sorted(
        [(p["rgb"],) + tuple(sorted(float(np.polyval(g, y)) for y in (p["rect"].y0, p["rect"].y1))) for p in q],
        key=lambda t: t[1],
    ), [l[1] for l in lab]


def in_class(im, cls, ref):
    """is the value ref of every pixel in the class of its color?  distance from the class, and largest distance of a color from those of the bar;
    the first and the last class also hold all smaller and all larger values"""
    from scipy.spatial import cKDTree

    d, j = cKDTree([c[0] for c in cls]).query(im.reshape(-1, 3).astype(int))
    lo = np.array([-np.inf] + [c[1] for c in cls[1:]])[j]
    hi = np.array([c[2] for c in cls[:-1]] + [np.inf])[j]
    r = np.asarray(ref).ravel()
    return np.maximum(0, np.maximum(lo - r, r - hi)).reshape(np.shape(ref)), float(d.max())
