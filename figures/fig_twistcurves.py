"""Where the first Birkhoff coefficient vanishes: the curves in the elliptic domains of S1 and of A, the rotation numbers and the second coefficient on them."""

import sys
from common import *
import theory as th

sys.path.insert(0, os.path.join(HERE, "..", "global"))
import gtools as gt

fn = DATA + "/twistcurves.npz"
if not os.path.exists(fn):
    q = {}
    for l in gt.program("twist", "curves", 300).splitlines():
        w = l.split()
        q.setdefault({"C0": "C0", "C-0.5": "C3", "C-1": "C1"}.get(w[0], w[0]), []).append([float(x) for x in w[1:]])
    np.savez_compressed(fn, **{k: np.array(v) for k, v in q.items()})
Q = np.load(fn)
S, A, C4, C3, C2 = Q["S1"], Q["A"], Q["C0"], Q["C3"], Q["C1"]
for nm, M in (("S1", S), ("A", A)):
    print(
        "%s: kappa from %.4f to %.4f, rotation number from %.5f to %.5f, b2 from %.4g to %.4g"
        % (nm, M[0, 1], M[-1, 1], *(np.arccos(M[[0, -1], 2]) / T), M[0, 3], M[-1, 3])
    )
LEGEND = [
    (
        "(a), (b)",
        [
            line(RED, "$b_1=0$", lw=2.4),
            line(GRAY, r"$\lambda^4=1$", ls=DASHED, lw=1.5),
            line(GRAY, r"$\lambda^3=1$", ls=DOT, lw=1.6),
            line(BLUE, "pitchfork, end of the branch", lw=1.8),
            line(GREEN, "period doubling", lw=1.4),
        ],
    ),
    ("(c), (d)", [line(RED, "symmetric motion $S_1$", lw=2.2), line(BLUE, "asymmetric motion $A$", lw=2.2)]),
]
fig = figure(4.72, LEGEND)
B = np.linspace(0, 2 / np.pi, 900)
bt = lambda M: M[:, 0]
ax = box(fig, 0.48, 2.76, 1.92, 1.76)
ax.set_xlim(0, 0.66)
ax.set_ylim(0.4, 8.4)
ax.fill_between(B, th.kpf(B), 8.4, fc=PALE_RED, ec="none", lw=0, zorder=0.5)
ax.plot(B, th.kpf(B), color=BLUE, lw=1.8, gid="pitchfork")
ax.plot(B, (np.pi**2 - 2) * th.C(B), color=GRAY, ls=DASHED, lw=1.5, gid="four")
ax.plot(B, (2 * np.pi**2 / 3 - 2) * th.C(B), color=GRAY, ls=DOT, lw=1.6, gid="three")
ax.plot(bt(S), S[:, 1], color=RED, lw=2.4, gid="zero")
ax.set_xticks([0, 0.2, 0.4, 0.6])
ax.set_yticks([2, 4, 6, 8])
ax.set_xlabel(r"friction $\beta=f/F$", labelpad=1)
ax.set_ylabel(r"gap $\kappa=R\omega^2/F$", labelpad=1)
letter(ax, "a", "elliptic domain of $S_1$")
label(ax, "$b_1=0$", "zero", near(ax, bt(S), S[:, 1], (0.36, 4.75)), (0.50, 6.6), back=PALE_RED)
label(ax, "pitchfork", "pitchfork", near(ax, B, th.kpf(B), (0.33, 2.5)), (0.17, 1.25))
tag(ax, 0.115, 7.15, r"$\lambda^4=1$", back=PALE_RED, size=8.4)
tag(ax, 0.10, 4.0, r"$\lambda^3=1$", back=PALE_RED, size=8.4)
ax = box(fig, 3.02, 2.76, 1.90, 1.76)
ax.set_xlim(0, 0.6)
ax.set_ylim(0, 1)
g = np.linspace(1e-4, 0.6, 500)
e_, p_ = np.array([th.kend(b) for b in g]), th.kpf(g)
rel = lambda b, k: (k - np.interp(b, g, e_)) / (np.interp(b, g, p_) - np.interp(b, g, e_))
for M, st, g_ in (
    (A, dict(color=RED, lw=2.4), "zero"),
    (C4, dict(color=GRAY, lw=1.5, ls=DASHED), "four"),
    (C3, dict(color=GRAY, lw=1.6, ls=DOT), "three"),
    (C2, dict(color=GREEN, lw=1.4), "doubling"),
):
    r = rel(bt(M), M[:, 1])
    i = (bt(M) <= 0.6) & (r >= 0)
    ax.plot(bt(M)[i], r[i], gid=g_, **st)
ax.set_xticks([0, 0.2, 0.4, 0.6])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_xlabel(r"friction $\beta=f/F$", labelpad=1)
ax.set_ylabel(r"$(\kappa-\kappa_{\mathrm{end}})/(\kappa_{\mathrm{pf}}-\kappa_{\mathrm{end}})$", labelpad=1)
letter(ax, "b", "elliptic domain of $A$")
label(ax, "$b_1=0$", "zero", near(ax, bt(A), rel(bt(A), A[:, 1]), (0.10, 0.10)), (0.10, 0.62))
tag(ax, 0.36, 0.60, r"$\lambda^4=1$", size=8.4)
tag(ax, 0.335, 0.065, r"$\lambda^3=1$", size=8.4)
tag(ax, 0.503, 0.048, "doubling", size=7.8, halo=0)
ax = box(fig, 0.48, 0.46, 1.92, 1.76)
grid(ax)
ax.set_xlim(0, 0.66)
ax.set_ylim(0.24, 0.345)
ax.axhline(1 / 3, color=GRAY, ls=DOT, lw=1.6)
ax.axhline(1 / 4, color=GRAY, ls=DASHED, lw=1.5)
ax.plot(bt(S), np.arccos(S[:, 2]) / T, color=RED, lw=2.2, gid="S1")
ax.plot(bt(A), np.arccos(A[:, 2]) / T, color=BLUE, lw=2.2, gid="A")
tag(ax, 0.07, 1 / 3 - 0.0045, "$1/3$", size=8.6)
tag(ax, 0.07, 1 / 4 + 0.0045, "$1/4$", size=8.6)
ax.set_xticks([0, 0.2, 0.4, 0.6])
ax.set_yticks([0.24, 0.26, 0.28, 0.30, 0.32, 0.34])
ax.set_xlabel(r"friction $\beta=f/F$", labelpad=1)
ax.set_ylabel(r"$\theta/2\pi$  [turns per step]", labelpad=1)
letter(ax, "c", "rotation number")
label(ax, "$S_1$", "S1", near(ax, bt(S), np.arccos(S[:, 2]) / T, (0.33, 0.294)), (0.40, 0.313))
label(ax, "$A$", "A", near(ax, bt(A), np.arccos(A[:, 2]) / T, (0.36, 0.288)), (0.29, 0.268))
ax = box(fig, 3.02, 0.46, 1.90, 1.76)
grid(ax)
ax.set_xlim(0, 0.66)
ax.semilogy(bt(S), -S[:, 3], color=RED, lw=2.2, gid="S1")
ax.semilogy(bt(A), -A[:, 3], color=BLUE, lw=2.2, gid="A")
ax.set_ylim(0.1, 1e9)
ax.set_yticks([1, 1e2, 1e4, 1e6, 1e8])
ax.set_xticks([0, 0.2, 0.4, 0.6])
ax.set_xlabel(r"friction $\beta=f/F$", labelpad=1)
ax.set_ylabel(r"$-b_2$  [$\omega^6/F^4$]", labelpad=1)
letter(ax, "d", "second Birkhoff coefficient")
label(ax, "$S_1$", "S1", near(ax, bt(S), -S[:, 3], (0.40, 5)), (0.30, 120))
label(ax, "$A$", "A", near(ax, bt(A), -A[:, 3], (0.30, 4e4)), (0.20, 2e6))
print(save(fig, "twistcurves"))
