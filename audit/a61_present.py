"""The graphs of this version against those of the version before it, whose data were checked with the programs of this folder: the comparison
of a60_newlook.py (curves, marks, clouds of points and maps, panel by panel in the coordinates of the data) with the frames and arrows of
the two looks.

Usage: OLD_FIGS=folder NEW_FIGS=folder python3 a61_present.py [name ...]      the names are those of the files, without .pdf
"""

import os
import sys

import numpy as np

import a60_newlook as base

LOOK = {
    "old": dict(frame=(90, 90, 90), lead=(77, 77, 77), width=0.7),
    "new": dict(frame=(124, 124, 124), lead=(112, 112, 112), width=0.75),
}


class Graph(base.Graph):
    def __init__(self, path, new):
        self.look = LOOK["new" if new else "old"]
        super().__init__(path, True)

    def frame_color(self, c):
        return c is not None and max(abs(a - b) for a, b in zip(c, self.look["frame"])) < 4


first = base.elements


def elements(g, k, pad=6.0):
    """curves and marks of a panel without the arrows that belong to words"""
    look = g.look
    C, M = first(g, k, pad)
    lead = lambda c: c is not None and max(abs(a - b) for a, b in zip(c, look["lead"])) < 3
    L = [
        q
        for q in C + M
        if lead(q["stroke"]) and abs(q["width"] - look["width"]) < 0.06 and not lead(q["fill"]) and len(q["sub"]) == 1
    ]
    P = np.vstack([q["sub"][0] for q in L]) if L else np.full((1, 2), 1e9)
    H = [q for q in M if lead(q["fill"]) and q["n"] <= 5 and np.hypot(*(P - q["c"]).T).min() < 4.5]
    ids = {id(q) for q in L + H}
    return [q for q in C if id(q) not in ids], [q for q in M if id(q) not in ids]


base.Graph, base.elements = Graph, elements

if __name__ == "__main__":
    names = sys.argv[1:] or sorted(f[:-4] for f in os.listdir(base.OLD) if f.endswith(".pdf"))
    for n in names:
        print("=====", n)
        base.compare(n)
        sys.stdout.flush()
    T, high = base.TOTAL, lambda q: max(q, default=0)
    print("\nSummary, distances in points on the page (1 pt = 0.35 mm)")
    for w in ("old", "new"):
        print(
            "  %s graphs: %d curves on a curve of the other graph, off by at most %.2f; %d marks, off by at most %.2f, %d without a counterpart"
            % (
                w,
                len(T[w + " curve"]),
                high(T[w + " curve"]),
                len(T[w + " mark"]),
                high(T[w + " mark"]),
                len(T[w + " mark missing"]),
            )
        )
    c, m = np.array(T["cloud"] or [(0, 0, 0)]), np.array(T["map"] or [(0, 0, 0)])
    print(
        "  clouds of points: %d pixels, %d of them farther than 0.6 from the other graph"
        % (c[:, 0].sum(), c[:, 1].sum())
    )
    print(
        "  maps: %d pixels, %.4f%% in the region of the same color or next to its edge"
        % (m[:, 0].sum(), 100 - 100 * m[:, 2].sum() / max(1, m[:, 0].sum()))
    )
