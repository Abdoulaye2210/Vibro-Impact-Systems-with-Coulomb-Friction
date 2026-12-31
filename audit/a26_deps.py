"""Which sections the proofs really use, for the table of the dependencies.  Reads the LaTeX source: the order of the sections from main.tex,
the labels of every file, and the references inside the proofs, also of the proofs that stand in the appendices.

Run: python3 a26_deps.py [folder of main.tex]
"""

import collections
import os
import re
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def read(name):
    t = re.sub(r"(?<!\\)%.*", "", open(os.path.join(ROOT, name + ".tex")).read())
    return re.sub(r"\\input\{(src/[^}]*)\}", lambda m: read(m.group(1)) if name.startswith("src/") else m.group(0), t)


top = re.findall(r"\\input\{(src/[^}]*)\}|(\\appendix)", open(os.path.join(ROOT, "main.tex")).read())
files, number, app, n = [], {}, False, 0
for f, a in top:
    if a:
        app, n = True, 0
    elif not f.endswith(("preamble", "data", "biblio_main", "biblio_app")):
        n += 1
        number[f] = chr(64 + n) if app else str(n)
        files.append(f)
text = {f: read(f) for f in files}
home = {m.group(1): f for f in files for m in re.finditer(r"\\label\{([^}]*)\}", text[f])}
use, which = collections.defaultdict(collections.Counter), collections.defaultdict(set)
for f, t in text.items():
    for m in re.finditer(r"\\begin\{proof\}(\[[^\]]*\])?(.*?)\\end\{proof\}", t, re.S):
        h = re.findall(r"\\(?:eq)?ref\{([^}]*)\}", m.group(1) or "")
        own = home.get(h[0], f) if h else f
        for r in re.findall(r"\\(?:eq)?ref\{([^}]*)\}", m.group(2)):
            if r in home and home[r] != own and r.split(":")[0] in ("thm", "lem", "prop", "cor", "eq"):
                use[own][home[r]] += 1
                which[own, home[r]].add(r)
for f in files:
    s = [(number[g], k) for g, k in sorted(use[f].items(), key=lambda q: files.index(q[0]))]
    print("%-3s %-16s uses  %s" % (number[f], os.path.basename(f), ", ".join("%s (%d)" % q for q in s) or "nothing"))
    back = [number[g] for g in files if f in use[g]]
    print("    %-16s used in  %s" % ("", ", ".join(back) or "nothing"))
