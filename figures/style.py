"""One look for all graphs, in the manner of a plot made for a mathematics journal: white background, boxed axes with ticks inside, and Computer
Modern letters, as in the text of the paper.  Blue is the color of the main curve: the motion A, the orbits that conserve area and the islands.  Red
marks what the reader should look at: the motion S1, the stick attractor, a proved curve.  The mirror image A' is light blue, the saddle S2 and the
sliding family are orange.  The orbits of an island run from blue at its center over green to yellow green at its edge, one color for each orbit.
All colors are light and bright, frames, arrows, walls and curves of reference are gray.  Computed points are drawn beside the curve of a formula.  Words with thin arrows
say on the panels what the curves are; save() measures for every arrow the distance from its tip to the curve that it names.  The legend stands below
the panels, outside the frames, so that it lies on no curve.  Every axis has a name and a unit."""

import logging, os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.patheffects import Stroke
from matplotlib.text import Annotation
from matplotlib.transforms import IdentityTransform

for m in ("fontTools", "matplotlib.font_manager"):
    logging.getLogger(m).setLevel(logging.ERROR)  # no messages about dates and weights in the font files
for f in (
    "cmunrm.ttf",
    "cmunti.ttf",
    "cmunbx.ttf",
):  # CMU Serif (package fonts-cmu); without it Matplotlib takes its own cmr10
    p = os.path.join("/usr/share/fonts/truetype/cmu", f)
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)

# ---- colors.  Where two kinds of curves or marks have to be told apart, they also differ in the line style, in the shape of the marks or by words beside them
TEXT, REST = "#3C3C3C", "#8A8A8A"  # words and small marks; the thick segments of the rests
BLUE, RED = "#3D9AE4", "#F0675A"  # the main curve and the highlight
SKY, ORANGE, YELLOW, GREEN = "#7CCBF2", "#F8A440", "#F9CF55", "#56C083"  # further objects
INK, REF, GRAY, LIGHT, FAINT = (
    "#707070",
    "#9C9C9C",
    "#ABABAB",
    "#C9C9C9",
    "#DEDEDE",
)  # second curves and marks, lines of reference, background
PALE_BLUE, PALE_RED, PALE_ORANGE, PALE_GRAY, GRID = (
    "#E8F4FD",
    "#FEEFEC",
    "#FFF5E8",
    "#F4F4F4",
    "#EDEDED",
)  # large areas; the walls; the grid
AREA_BLUE, AREA_SKY, AREA_RED, AREA_ORANGE, AREA_GREEN, AREA_GRAY = (
    "#C2E1F8",
    "#DCF2FC",
    "#F9C8C1",
    "#FDDDB3",
    "#CFEDD6",
    "#E6E6E6",
)  # areas that stand out, wide bands under a thin curve
BASIN = "#8CC9F6"  # a set with a fine structure beside pale areas
EDGE = "#7C7C7C"  # frames of the panels
WHITE = "#FFFFFF"
COL = {"S1": RED, "S2": ORANGE, "A": BLUE, "A'": SKY}  # curves of the four locked motions, the same in every figure
MARK = {
    "S1": "x",
    "S2": "+",
    "A": "o",
    "A'": "s",
}  # their marks in the plane of the states: a cross for a saddle, an open circle or square for an elliptic motion
NAME = {"S1": "$S_1$", "S2": "$S_2$", "A": "$A$", "A'": r"$A^{\prime}$"}
COOL = LinearSegmentedColormap.from_list(
    "cool", ["#5F90F0", "#43A8EE", "#3CC1DE", "#4CCDB0", "#84D68A", "#BFDD68"]
)  # orbits of an island, from the center to the edge
AMBER = LinearSegmentedColormap.from_list(
    "amber", ["#F28540", "#F8A440", "#FBC66C"]
)  # orbits in a chain of islands around it
HOT = LinearSegmentedColormap.from_list(
    "hot", ["#F0675A", "#F58C55", "#F9B052", "#FBD166"]
)  # the same around the symmetric motion S1
HEAT = LinearSegmentedColormap.from_list(
    "heat", ["#FFFCE6", "#FFEFB3", "#FED98A", "#FDBD6E", "#FA9A5C", "#F0675A"]
)  # times, on a logarithmic scale
TWOWAY = LinearSegmentedColormap.from_list(
    "twoway", ["#F27D6E", "#F9B086", "#FDDFA6", "#FFFBD6", "#D3EDF5", "#9CD0F0", "#62AFEA"]
)  # from small values (red) to values near one (blue)


def shades(n, ramp=COOL):
    return [to_hex(ramp(q)) for q in np.linspace(0, 1, n)]


# ---- names and units of the axes.  Scaled variables: length F/omega^2, speed F/omega; where the amplitude F varies the gap gives the unit of length
POS, VEL, TIME = r"position $x$  [$F/\omega^2$]", r"velocity $\dot{x}$  [$F/\omega$]", r"time $t/T$  [periods]"
POSR, VELR = r"position $x$  [$R/2$]", r"velocity $\dot{x}$  [$\omega R/2$]"
PX, PV, PXR, PVR = (
    r"$x$  [$F/\omega^2$]",
    r"$\dot{x}$  [$F/\omega$]",
    r"$x$  [$R/2$]",
    r"$\dot{x}$  [$\omega R/2$]",
)  # short forms for small panels
W = 5.0  # width of the text of the paper in inches
HERE = os.path.dirname(os.path.abspath(__file__))
FIGS, DATA = os.environ.get("VIBRO_FIGS", os.path.join(HERE, "figs")), os.path.join(HERE, "data")
CACHE = os.environ.get("VIBRO_PNG") or os.path.join(HERE, ".cache")
for d in (FIGS, DATA, CACHE):
    if d:
        os.makedirs(d, exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["CMU Serif", "cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 9,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.7,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.8,
        "lines.solid_joinstyle": "round",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "xtick.minor.size": 2.4,
        "ytick.minor.size": 2.4,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "axes.edgecolor": EDGE,
        "xtick.color": EDGE,
        "ytick.color": EDGE,
        "xtick.labelcolor": TEXT,
        "ytick.labelcolor": TEXT,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.labelpad": 2.5,
        "axes.grid": False,
        "pdf.fonttype": 42,
        "savefig.dpi": 600,
        "figure.dpi": 100,
        "hatch.linewidth": 0.45,
        "figure.facecolor": "white",
    }
)
XD = r"$\dot{x}$"
DASH, DOT, DASHED = (0, (5, 3)), (0, (1.3, 1.6)), (0, (4, 2))  # lines of reference; dotted lines; dashed curves
SIZE, KEY = 8.8, 8.7  # size of the words on the panels and in the legend
HEAD = "-|>,head_length=0.55,head_width=0.24"  # head of an arrow on a curve: direction of the motion
LEAD = "-|>,head_length=0.50,head_width=0.20"  # head of the arrow that belongs to words
_low = [0.0]


# ---- the panels
def figure(h, key=None, w=W):
    """a figure whose panels take the height h (inches); below them comes the legend, whose entries are listed in key"""
    lay, _low[0] = place(key, w) if key else (None, 0.0)
    fig = plt.figure(figsize=(w, h + _low[0]))
    fig.lay = lay
    return fig


def box(fig, x, y, w, h):
    """axes at the position x, y (inches from the left and from the bottom of the panels) with the size w x h (inches)"""
    W_, H_ = fig.get_size_inches()
    return fig.add_axes([x / W_, (y + _low[0]) / H_, w / W_, h / H_])


def letter(ax, s, title="", dy=0.045):
    """letter and short title of the panel, above its upper left corner; dy in inches"""
    f = ax.figure
    H_ = f.get_size_inches()[1]
    p = ax.get_position()
    f.text(
        p.x0,
        p.y1 + (dy + 0.031) / H_,
        "(" + s + ")" + ("  " + title if title else ""),
        ha="left",
        va="baseline",
        fontsize=9.4,
    )


def walls(ax, lo, hi, vertical=False, words=None):
    """the walls: gray bands outside the gap, with a thin line at the place of the wall; call it after the limits of the axes are set"""
    a, b = ax.get_xlim() if vertical else ax.get_ylim()
    span, edge = (ax.axvspan, ax.axvline) if vertical else (ax.axhspan, ax.axhline)
    for p, q, w in ((a, lo, 0), (hi, b, 1)):
        if (q if w == 0 else p) in (None,):
            continue
        span(p, q, fc=PALE_GRAY, ec="none", lw=0, zorder=0.4)
        edge(q if w == 0 else p, color=REF, lw=0.9, zorder=1.4, gid="wall")
        if words:
            m = 0.5 * (p + q)
            t = words[w]
            if t and vertical:
                ax.text(
                    m,
                    0.5,
                    t,
                    transform=ax.get_xaxis_transform(),
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=INK,
                    zorder=3,
                )
            elif t:
                ax.text(
                    0.5,
                    m,
                    t,
                    transform=ax.get_yaxis_transform(),
                    ha="center",
                    va="center_baseline",
                    fontsize=8,
                    color=INK,
                    zorder=3,
                )


def grid(ax, minor=False):
    """light lines at the ticks, for panels from which values are read"""
    ax.grid(True, which="major", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    if minor:
        ax.grid(True, which="minor", color="#F6F6F6", lw=0.5, zorder=0)


def dots(ax, xy, color, ms=1.2, **k):
    """points of an orbit, drawn as an image so that the file stays small"""
    ax.plot(xy[:, 0], xy[:, 1], ".", ms=ms, mew=0, color=color, rasterized=True, **k)


def fixed(ax, name, z, ms=None, halo=0.0, **k):
    """mark of one of the four locked motions; halo: width of a white edge around a cross, for a colored background"""
    m = MARK[name]
    k = {**dict(gid=name), **k}
    if m in "x+":
        s = ms or 7.0
        if halo:
            ax.plot(*z, m, color=WHITE, ms=s + 1.4 * halo, mew=1.6 + 2 * halo, zorder=8.9, gid="halo")
        ax.plot(*z, m, color=TEXT, ms=s, mew=1.5, zorder=9, **k)
    else:
        ax.plot(*z, m, mfc=WHITE, mec=TEXT, ms=ms or 5.2, mew=1.0, zorder=9, **k)


# ---- words and arrows on the panels
PLATE = dict(
    boxstyle="round,pad=0.18", fc=WHITE, ec="none", alpha=0.88
)  # white plate behind words that lie on a picture


def tag(
    ax, x, y, text, size=SIZE, ha="center", va="center", z=20, halo=2.0, back=WHITE, color=TEXT, plate=False, **kw
):
    """words at the point (x, y); an edge in the color of the background keeps the letters readable over a curve"""
    kw = dict(dict(ha=ha, va=va, fontsize=size), **kw)
    halo = 0 if plate else halo
    kw.update(dict(bbox=PLATE) if plate else {})
    if halo:
        ax.text(
            x,
            y,
            text,
            color=back,
            zorder=z - 0.2,
            path_effects=[Stroke(linewidth=halo, foreground=back)],
            gid="halo",
            **kw
        )
    return ax.text(x, y, text, color=color, zorder=z, **kw)


class Lead(Annotation):
    """a further arrow of a label: drawn from the edge of its words, without repeating the words"""

    def draw(self, renderer):
        self.update_positions(renderer)
        self.arrow_patch.draw(renderer)


def label(
    ax,
    text,
    name,
    tip,
    at,
    size=SIZE,
    ha="center",
    va="center",
    rad=0.0,
    z=20,
    halo=2.0,
    back=WHITE,
    gap=0.4,
    plate=False,
):
    """words at the point `at` with a thin arrow that ends at the point `tip` of the curve or mark with the gid `name`; tip may be a list of
    points, for the same words with several arrows"""
    kw = dict(ha=ha, va=va, fontsize=size)
    tips = tip if np.ndim(tip) > 1 else [tip]
    rads = rad if np.ndim(rad) else [rad] * len(tips)
    halo = 0 if plate else halo
    kw.update(dict(bbox=PLATE) if plate else {})
    if halo:
        ax.text(
            *at,
            text,
            color=back,
            zorder=z - 0.2,
            path_effects=[Stroke(linewidth=halo, foreground=back)],
            gid="halo",
            **kw
        )
    for i, (t, r) in enumerate(zip(tips, rads)):
        style = dict(
            arrowstyle=LEAD,
            mutation_scale=8.5,
            lw=0.75,
            color=INK,
            shrinkA=1.0,
            shrinkB=gap,
            connectionstyle="arc3,rad=%g" % r,
        )
        a = (Annotation if i == 0 else Lead)(
            text,
            xy=t,
            xytext=at,
            xycoords="data",
            textcoords="data",
            arrowprops=style,
            zorder=z,
            color=TEXT,
            gid="label:" + name,
            **kw
        )
        a.set_transform(IdentityTransform())
        ax.add_artist(a)
        a.set_clip_path(None)


def near(ax, x, y, p):
    """the point of the curve (x, y) that is nearest to p on the panel"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    g = np.isfinite(x) & np.isfinite(y)
    x, y = x[g], y[g]
    q = ax.transData.transform
    i = int(np.argmin(np.hypot(*(q(np.column_stack([x, y])) - q(p)).T)))
    return float(x[i]), float(y[i])


def arrow(ax, x, y, f, color=SKY, size=11, z=8):
    """arrowhead on a curve at the fraction f of its length on the paper, or at its point nearest to f, if f is a point of the panel; call it
    after the limits of the axes are set"""
    P = ax.transData.transform(np.column_stack([x, y]))
    L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    i = np.argmin(np.hypot(*(P - ax.transData.transform(f)).T)) if np.ndim(f) else np.searchsorted(L, f * L[-1])
    i = int(np.clip(i, 3, len(L) - 4))
    inv = ax.transData.inverted().transform
    d = P[i + 2] - P[i - 2]
    d = d / np.hypot(*d) * 0.275 * size * ax.figure.dpi / 72
    ax.annotate(
        "",
        xy=inv(P[i] + d),
        xytext=inv(P[i] - d),
        zorder=z,
        arrowprops=dict(arrowstyle=HEAD, color=color, lw=0, mutation_scale=size, shrinkA=0, shrinkB=0),
    )


# ---- the legend: every entry is (width of the sample in inches, function that draws the sample at x, y, words)
def _put(fig, X, Y, **k):
    if k.get("lw", 0) > 1.25:
        k["lw"] *= THIN
    fig.add_artist(Line2D(X, Y, transform=fig.dpi_scale_trans, **k))


def line(color, label, ls="-", lw=1.6, m=None, **k):
    """a line, with one mark m in its middle if m is given"""

    def draw(fig, x, y):
        _put(fig, [x, x + 0.27], [y, y], color=color, ls=ls, lw=lw, solid_capstyle="butt")
        if m is not None:
            _put(fig, [x + 0.135], [y], ls="none", marker=m, **{**dict(mfc=color, mec=color, ms=4.0), **k})

    return 0.27, draw, label


def twin(label, *lines):
    """two or three lines above each other with one label"""

    def draw(fig, x, y):
        for i, (c, ls, lw) in enumerate(lines):
            q = y + 0.032 * (len(lines) - 1 - 2 * i)
            _put(fig, [x, x + 0.27], [q, q], color=c, ls=ls, lw=lw, solid_capstyle="butt")

    return 0.27, draw, label


def mark(m, label="", fc=WHITE, ec=TEXT, ms=5.0, mew=1.0):
    if isinstance(m, str) and m in "x+":
        ec = fc
    return (
        0.10,
        (lambda fig, x, y: _put(fig, [x + 0.05], [y], ls="none", marker=m, mfc=fc, mec=ec, ms=ms, mew=mew)),
        label,
    )


def several(label, *h):
    """a few samples side by side with one label"""

    def draw(fig, x, y):
        for w, d, _ in h:
            d(fig, x, y)
            x += w + 0.015

    return sum(q[0] for q in h) + 0.015 * (len(h) - 1), draw, label


def locked(name, label=None):
    """one of the four locked motions, with the mark that it has in every figure"""
    m = MARK[name]
    return mark(
        m,
        label or NAME[name],
        TEXT if m in "x+" else WHITE,
        ms=6.4 if m in "x+" else 5.0,
        mew=1.5 if m in "x+" else 1.0,
    )


def points(label, *colors, ms=5.0):
    return several(
        label,
        *[
            (
                0.055,
                (lambda fig, x, y, c=c: _put(fig, [x + 0.027], [y], ls="none", marker=".", color=c, ms=ms, mew=0)),
                "",
            )
            for c in colors
        ]
    )


def tile(color, label, edge=GRAY, lw=0.6):
    return (
        0.17,
        (
            lambda fig, x, y: fig.add_artist(
                Rectangle((x, y - 0.045), 0.17, 0.09, transform=fig.dpi_scale_trans, fc=color, ec=edge, lw=lw)
            )
        ),
        label,
    )


def _wall(fig, x, y):
    fig.add_artist(
        Rectangle((x, y - 0.045), 0.20, 0.09, transform=fig.dpi_scale_trans, fc=PALE_GRAY, ec="none", lw=0)
    )
    _put(fig, [x, x + 0.20], [y - 0.045] * 2, color=REF, lw=1.1)


def wall_line(label="walls"):
    return 0.20, _wall, label


IMPACTS = several("impacts", mark(7, fc=INK, ec=INK, ms=4.2, mew=0), mark(6, fc=INK, ec=INK, ms=4.2, mew=0))
REVERSALS, RESTS, FORCE = (
    mark("o", "reversals", TEXT, TEXT, ms=4.6, mew=0),
    line(REST, "rests", lw=3.6),
    line(GRAY, "force, rescaled", ls=DASHED, lw=1.1),
)
ROW, LEFT = 0.172, 0.0  # height of a row, left edge of the rows (they are centered)
_scratch = Figure(figsize=(8, 1), dpi=300)
FigureCanvasAgg(_scratch)
_sizes = {}


def width(s):
    """width of the words s in inches"""
    if s not in _sizes:
        t = _scratch.text(0, 0, s, fontsize=KEY)
        _sizes[s] = t.get_window_extent(_scratch.canvas.get_renderer()).width / 300
        t.remove()
    return _sizes[s]


def place(key, w):
    """places of all entries and the height of the legend: as few rows as possible, in columns where this needs no more rows"""
    x0 = LEFT + max(width(p) if p else 0 for p, _ in key) + (0.13 if any(p for p, _ in key) else 0)
    room = w - 0.08 - x0
    size = lambda e: e[0] + 0.07 + width(e[2])
    flow, col = [], []
    for g in (0.24, 0.19, 0.15):
        R = []
        for p, E in key:  # one entry after the other
            r = [[]]
            for e in E:
                if r[-1] and sum(size(q) + g for q in r[-1]) + size(e) > room:
                    r.append([])
                r[-1].append(e)
            R.append((p, r))
        flow.append((sum(len(r) for _, r in R), -g, R))
        for c in range(1, 8):  # c columns
            C = [(p, [E[i : i + c] for i in range(0, len(E), c)]) for p, E in key]
            m = max(len(r) for _, q in C for r in q)
            W_ = [max([size(r[j]) for _, q in C for r in q if len(r) > j] or [0]) for j in range(m)]
            if sum(W_) + g * (m - 1) <= room:
                col.append((sum(len(q) for _, q in C), c, -g, C, W_))
    n, g, R = min(flow, key=lambda q: q[:2])
    X = None
    col = [q for q in col if q[0] <= n]
    if col:
        n, c, g, R, W_ = min(col, key=lambda q: q[:3])
        X = [sum(W_[:j]) - g * j for j in range(len(W_))]
    out, y = [], 0
    for p, q in R:
        for i, r in enumerate(q):
            x = x0
            for j, e in enumerate(r):
                if X:
                    x = x0 + X[j]
                if x + size(e) > w - 0.03:
                    print("   LEGEND TOO WIDE by %.2f inches: %s" % (x + size(e) - w + 0.03, e[2]))
                out.append((p if i == j == 0 else None, x, n - 1 - y, e))
                x += size(e) - g
            y += 1
    s = 0.5 * (w - max(x + size(e) for _, x, _, e in out))
    return [(p, x + s, r, e, s) for p, x, r, e in out], n * ROW - 0.02  # the block of all rows is centered


def draw_legend(fig):
    for p, x, row, (w, d, words), s in fig.lay:
        y = 0.095 + row * ROW
        W_, H_ = fig.get_size_inches()
        if p:
            fig.text((LEFT + s) / W_, y / H_, p, ha="left", va="center", fontsize=KEY)
        d(fig, x, y)
        fig.text((x + w + 0.07) / W_, y / H_, words, ha="left", va="center", fontsize=KEY)


def _gap(ax, tip, name):
    """distance in points from the tip of an arrow to the nearest curve, mark or edge of an area with the gid name; None if there is no such object"""
    p, q, best = ax.transData.transform(tip), 72 / ax.figure.dpi, None

    def seg(P):
        P = np.asarray(P, float)
        P = P[np.isfinite(P).all(axis=1)]
        if len(P) == 0:
            return np.inf
        if len(P) == 1:
            return np.hypot(*(P[0] - p))
        a, d = P[:-1], np.diff(P, axis=0)
        L = (d * d).sum(1)
        u = np.clip(((p - a) * d).sum(1) / np.where(L > 0, L, 1), 0, 1)
        return np.hypot(*(a + u[:, None] * d - p).T).min()

    for o in [*ax.lines, *ax.collections, *ax.patches]:
        if o.get_gid() != name:
            continue
        if isinstance(o, Line2D):
            P = o.get_transform().transform(np.column_stack([o.get_xdata(orig=False), o.get_ydata(orig=False)]))
            r = seg(P) if o.get_linestyle() not in ("None", "none", "", " ") else np.hypot(*(P - p).T).min()
        else:
            T_ = o.get_transform()
            r = np.inf
            for q_ in (o.get_paths() if hasattr(o, "get_paths") else [o.get_path()]):
                P = T_.transform_path(q_)
                if len(P.vertices) and P.contains_point(p):
                    r = 0.0
                    break
                for S in P.to_polygons(closed_only=False):
                    r = min(r, seg(S))
        best = r if best is None else min(best, r)
    return None if best is None else best * q


def arrows(fig, name):
    """prints the largest distance between the tip of an arrow and the object that its words name, and every arrow that misses it"""
    n, worst = 0, 0.0
    for ax in fig.axes:
        for t in [*ax.artists, *ax.texts]:
            g = t.get_gid() or ""
            if not g.startswith("label:"):
                continue
            d = _gap(ax, t.xy, g[6:])
            n += 1
            words = t.get_text().replace("\n", " ")
            if d is None:
                print("   ARROW WITHOUT OBJECT: %s, '%s' -> %s" % (name, words, g[6:]))
            else:
                worst = max(worst, d)
                if d > 2.0:
                    print("   ARROW MISSES BY %.1f pt: %s, '%s' -> %s" % (d, name, words, g[6:]))
            e = ax.transAxes.inverted().transform(ax.transData.transform(t.xy))
            if e.min() < -0.001 or e.max() > 1.001:
                print("   ARROW LEAVES THE PANEL: %s, '%s'" % (name, words))
    if n:
        print("arrows of %s: %d, largest distance from the tip to the object %.2f pt" % (name, n, worst))


THIN = 0.84  # all curves are drawn with this fraction of the width that the programs give


def save(fig, name, png=True):
    for ax in fig.axes:
        for o in ax.lines:
            if (
                o.get_linestyle() not in ("None", "none", "", " ")
                and o.get_linewidth() > 1.25
                and o.get_gid() != "halo"
            ):
                o.set_linewidth(THIN * o.get_linewidth())
    if getattr(fig, "lay", None):
        draw_legend(fig)
    arrows(fig, name)
    fig.savefig(os.path.join(FIGS, name + ".pdf"))
    if png:
        fig.savefig(os.path.join(CACHE, name + ".png"), dpi=200)
    plt.close(fig)
    return os.path.join(CACHE, name + ".png")
