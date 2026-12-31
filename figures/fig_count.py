"""Number of motions of period T against the amplitude F of the forcing (f = 0.4, R = 2).  The search is made at the 436
amplitudes 0.65, 0.66, ..., 5.00, and every motion is followed from amplitude to amplitude; the graph shows all of them.
"""

from count import *

fn = DATA + "/count.npz"
FA = np.round(np.arange(0.65, 5.005, 0.01), 2)
K = [
    "zero-free elliptic",
    "zero-free saddle",
    "attracting, reversals",
    "attracting, rest",
    "unstable, reversals",
    "unstable, rest",
]
if not os.path.exists(fn):
    fg = DATA + "/count_grids.npz"
    if not os.path.exists(fg):  # the search on the grids
        Z = []
        for F in FA:
            q, n = find(F)
            Z += [(F, *r[0]) for r in q]
            print("F = %.2f: %d motions from %d starts" % (F, len(q), n), flush=True)
        np.savez(fg, Z=np.array(Z))
    Z = np.load(fg)["Z"]
    sets = []
    for F in FA:
        q = [data(0.4 / F, 2.0 / F, z[1:3] / F) for z in Z[np.abs(Z[:, 0] - F) < 1e-6]]
        sets.append([(r[0] * F, r[1], r[2]) for r in q if r is not None])
    n0 = np.array([len(S) for S in sets])
    new = close(FA, sets)
    n1 = np.array([len(S) for S in sets])
    print(
        "found on the grids: %d motions; added by following %d, as partners %d, at F =" % (n0.sum(), *new),
        [(float(F), int(b_ - a_)) for F, a_, b_ in zip(FA, n0, n1) if a_ != b_],
    )
    ind = np.array([sum(index(q[2]) for q in S) for S in sets])
    print(
        "sum of the indices:",
        {int(v): (int((ind == v).sum()), [float(F) for F in FA[ind == v]][:12]) for v in np.unique(ind)},
        flush=True,
    )
    M = np.zeros((len(FA), 6), int)
    Z = []
    for i, (F, S) in enumerate(zip(FA, sets)):
        for r in S:
            M[i, K.index(kind(r))] += 1
            Z.append((F, *r[0], K.index(kind(r)), np.abs(r[2]).max()))
        if i % 5 == 0:
            print("F = %.2f" % F, " ".join("%s: %d;" % (a_, m_) for a_, m_ in zip(K, M[i]) if m_), flush=True)
    np.savez(
        fn, FA=FA, MA=M, FF=FA[::5], M=M[::5], Z=np.array(Z)
    )  # Z: amplitude, state at t = 0, kind and largest modulus of the multipliers of every motion
LEGEND = [
    (
        "",
        [
            line(GRAY, "all motions of period $T$", lw=1.6),
            line(RED, "attracting", lw=1.9),
            line(BLUE, "without velocity zero", lw=2.1),
        ],
    )
]
D = np.load(fn)
FF, M = D["FA"], D["MA"]
n = M.sum(axis=1), M[:, 2] + M[:, 3], M[:, 0] + M[:, 1]
fig = figure(2.72, LEGEND)
ax = box(fig, 0.50, 0.44, 4.43, 2.20)
grid(ax)
st = dict(drawstyle="steps-mid", solid_joinstyle="miter")
print(
    "amplitudes:",
    len(FF),
    " largest number %d at F = %.2f" % (n[0].max(), FF[n[0].argmax()]),
    " values at every fifth amplitude:",
    n[0][::5].tolist(),
)
ax.plot(FF, n[0], color=GRAY, lw=1.6, gid="all", **st)
ax.plot(FF, n[1], color=RED, lw=1.9, zorder=4, gid="attracting", **st)
ax.plot(FF, n[2], color=BLUE, lw=2.1, zorder=3, gid="free", **st)
ax.set_xlim(0.5, 5.1)
ax.set_ylim(-1.5, n[0].max() + 3)
ax.set_xlabel(r"amplitude $F$  [$\omega^2R/2$]", labelpad=1)
ax.set_ylabel("number of motions $n(F)$", labelpad=1)
i = int(n[0].argmax())
label(ax, "all motions\nof period $T$", "all", (2.10, 11), (1.70, 23))
label(ax, "attracting", "attracting", (4.30, 2), (4.05, 7.0))
label(ax, "without velocity zero:\n$S_1$, $S_2$, $A$, $A^{\\prime}$", "free", (1.00, 4), (1.21, 13.2))
label(ax, "%d motions at $F=%.2f$" % (n[0][i], FF[i]), "all", (FF[i], n[0][i] - 0.5), (3.98, 34))
print(save(fig, "count"))
