"""The plane of the two parameters beta = f/F and kappa = R omega^2/F."""

from common import *
import theory as th
from scipy.optimize import brentq

B = np.linspace(0, 2 / np.pi, 1201)
Bx = np.linspace(1e-4, th.BX - 1e-9, 900)
end = np.array([th.kend(b) for b in Bx])
pd = np.array([np.nan if (q := th.kpd(b)) is None else q for b in Bx])
print("beta_x = %.7f, kappa_x = %.7f" % (th.BX, th.kpf(th.BX)))
ok = ~np.isnan(pd)
print(
    "period doubling for beta from %.4f to %.4f, kappa from %.4f to %.4f"
    % (Bx[ok][0], Bx[ok][-1], pd[ok].min(), pd[ok].max()),
    " largest distance in beta to the end of the branch:",
    end="",
)
f_end = lambda k: brentq(lambda b: th.kend(b) - k, 0.05, th.BX - 1e-9)
ks = np.linspace(1.0, 1.83, 60)
w = []
for kk in ks:
    be = f_end(kk)
    bd = brentq(lambda b: (th.kpd(b) or th.kend(b) - 1e-9) - kk, be, min(be + 0.03, th.BX - 1e-6))
    w.append(bd - be)
print(" %.4f at kappa = %.3f" % (max(w), ks[int(np.argmax(w))]))
LEGEND = [
    (
        "",
        [
            line(RED, "pitchfork of $S_1$", lw=2.2),
            line(BLUE, r"end of $A$, $A^{\prime}$", lw=2.2),
            line(BLUE, r"period doubling of $A$, $A^{\prime}$", ls=DASHED, lw=1.5),
            line(ORANGE, r"$\kappa_2$, end of $S_2$", lw=1.8),
            line(INK, r"$\kappa_1$, end of $S_1$", lw=1.8),
            line(REF, r"fold, $\beta=2/\pi$", ls=DASH, lw=1.2),
            tile(PALE_BLUE, r"$A$ and $A^{\prime}$ exist", edge=AREA_BLUE),
            mark("*", "reference point", RED, WHITE, ms=10.5, mew=0.5),
            mark("o", r"$(\beta_{\times},\kappa_1(\beta_{\times}))$", TEXT, TEXT, ms=5.0, mew=0),
        ],
    )
]
fig = figure(5.80, LEGEND)
q_ = np.r_[B[B <= th.BX], th.BX]
Bp, Ep = np.r_[0, Bx], np.r_[4 * np.pi / 3 - 3**0.5, end]


def curves_(ax):
    lo, hi = np.r_[Bp, B[B > th.BX]], np.maximum(th.k1(np.r_[Bp, B[B > th.BX]]), np.r_[th.kpf(Bp), 0 * B[B > th.BX]])
    fill = lambda x, a, b_, c: ax.fill_between(x, a, b_, where=b_ > a, fc=c, ec="none", lw=0, zorder=0.6)
    fill(lo, hi, 4 + 0 * lo, PALE_RED)
    fill(Bp, Ep, th.kpf(Bp), PALE_BLUE)
    fill(Bp, np.maximum(th.k1(Bp), th.k2(Bp)), Ep, PALE_ORANGE)
    fill(Bp, th.k1(Bp), np.minimum(th.k2(Bp), Ep), PALE_GRAY)  # regions I to IV
    ax.plot(q_, th.kpf(q_), color=RED, lw=2.2, gid="pitchfork")
    ax.plot(B, th.k1(B), color=INK, lw=1.8, gid="end S1")
    ax.plot(B, th.k2(B), color=ORANGE, lw=1.8, gid="end S2")
    ax.plot(Bp, Ep, color=BLUE, lw=2.2, gid="end A")
    ax.plot(Bx[ok], pd[ok], color=BLUE, lw=1.5, ls=DASHED, gid="doubling")
    ax.axvline(2 / np.pi, color=REF, ls=DASH, lw=1.2, gid="fold")
    ax.set_ylabel(r"gap $\kappa=R\omega^2/F$", labelpad=2)


ax = box(fig, 0.46, 2.94, 4.36, 2.66)
curves_(ax)
w = (0.38, 0.65, 0.6, 1.95)
ax.set_xlim(0, 0.7)
ax.set_ylim(0, 3.4)
for t, x, y in (
    ("I:  $S_1$ is elliptic", 0.375, 3.13),
    (r"II:  $A$ and $A^{\prime}$ exist", 0.130, 2.62),
    ("III:  saddles $S_1$, $S_2$ only", 0.128, 2.125),
    ("IV:  saddle $S_1$ only", 0.170, 1.52),
    ("V:  no motion with one impact\non each wall per period", 0.20, 0.52),
):
    ax.text(x, y, t, ha="center", va="center", fontsize=9.4)
ax.plot(0.4, 2.0, "*", mfc=RED, mec=WHITE, mew=0.7, ms=13, zorder=8, gid="reference")
ax.plot([w[0], w[1], w[1], w[0], w[0]], [w[2], w[2], w[3], w[3], w[2]], color=REF, lw=1.0, gid="frame")
ax.set_xticks(np.arange(0, 0.71, 0.1))
ax.set_yticks(np.arange(0, 3.4, 0.5))
ax.set_xlabel(r"friction $\beta=f/F$", labelpad=1)
letter(ax, "a", "the plane of friction and gap")
label(ax, "reference\npoint", "reference", (0.4, 2.0), (0.512, 2.42), back=PALE_RED, gap=3.2)
label(ax, "fold", "fold", (2 / np.pi, 2.75), (0.572, 2.95), back=PALE_RED)
tag(ax, 0.6705, 1.28, "(b)", size=9)
ax = box(fig, 0.46, 0.46, 4.36, 1.88)
curves_(ax)
ax.plot(th.BX, th.kpf(th.BX), "o", mfc=TEXT, mec=TEXT, mew=0, ms=5.0, zorder=8, gid="corner")
ax.set_xlim(w[0], w[1])
ax.set_ylim(w[2], w[3])
ax.set_xticks(np.arange(0.40, 0.651, 0.05))
ax.set_yticks([0.6, 0.9, 1.2, 1.5, 1.8])
ax.set_xlabel(r"friction $\beta=f/F$", labelpad=1)
letter(ax, "b", "the framed part of (a)")
label(ax, "pitchfork of $S_1$", "pitchfork", near(ax, q_, th.kpf(q_), (0.535, 1.60)), (0.590, 1.78), back=PALE_RED)
label(ax, "period doubling", "doubling", near(ax, Bx[ok], pd[ok], (0.478, 1.59)), (0.4545, 1.865), back=PALE_BLUE)
label(ax, r"end of $A$, $A^{\prime}$", "end A", near(ax, Bp, Ep, (0.545, 1.14)), (0.607, 1.33), back=PALE_RED)
label(ax, "end of $S_2$", "end S2", near(ax, B, th.k2(B), (0.455, 1.36)), (0.420, 1.24), back=PALE_GRAY)
label(ax, "end of $S_1$", "end S1", near(ax, B, th.k1(B), (0.460, 0.93)), (0.430, 0.74))
label(ax, r"$(\beta_{\times},\kappa_1(\beta_{\times}))$", "corner", (th.BX, th.kpf(th.BX)), (0.560, 0.70), gap=2.6)
print(save(fig, "plane"))
