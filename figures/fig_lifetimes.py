"""Area of the states without velocity zero during n periods, at the reference point and at the display point."""

import json
from common import *

q = json.load(open(os.path.join(HERE, "..", "global", "lifetimes.json")))
LEGEND = [
    (
        "",
        [
            mark("o", "computed area $a_n$", WHITE, BLUE, ms=4.8, mew=1.2),
            line(RED, "lower bound, proved", lw=1.7),
            line(RED, "upper bound, proved", ls=DASHED, lw=1.7),
        ],
    )
]
UP = float(os.environ.get("MEASURE_UP", "0.0831"))
fig = figure(2.86, LEGEND)
for j, (key, ttl, low, up, yl) in enumerate(
    (
        ("0.4 2", r"$(\beta,\kappa)=(0.4,2)$", 0.00848, UP, (4e-3, 100)),
        ("0.3 10", r"$(\beta,\kappa)=(0.3,10)$", 3.079, None, (2, 2500)),
    )
):
    if key not in q:
        print("no data for", key)
        continue
    d = q[key]
    n = np.r_[np.arange(1, 21), [m for m in d["n"] if m > 20]]
    a = np.array([d["first"][m] if m <= 200 else d["a"][d["n"].index(m)] for m in n])
    ax = box(fig, 0.60 + 2.46 * j, 0.46, 1.86, 2.18)
    grid(ax)
    ax.loglog(n, a, "-", color=BLUE, lw=1.0, zorder=3)
    ax.loglog(n, a, "o", mfc=WHITE, mec=BLUE, ms=4.4, mew=1.2, zorder=4, gid="area")
    ax.set_xlabel("number $n$ of periods", labelpad=1)
    letter(ax, "ab"[j], ttl)
    print(key, "a_0 %.3f" % d["a"][0], dict(zip(n.tolist(), np.round(a, 5).tolist())))
    if low:
        ax.axhline(low, color=RED, lw=1.7, zorder=2, gid="low")
    if up:
        ax.axhline(up, color=RED, ls=DASHED, lw=1.7, zorder=2, gid="up")
    ax.set_xlim(0.8, 4e4)
    ax.set_xticks([1, 1e2, 1e4])
    if yl:
        ax.set_ylim(*yl)
    if j == 0:
        ax.set_ylabel(r"area $a_n$  [$F^2/\omega^3$]", labelpad=1)
print(save(fig, "lifetimes"))
