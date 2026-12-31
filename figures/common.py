"""Small helpers shared by the figure programs: motions with their events, in the original units (omega = 1)."""

import numpy as np, vio
from style import *

T = vio.TP


def motion(f, R, F, z, t1, n=4000, t0=0.0):
    """position and velocity against time and the list of events of the motion from the state z (original units, omega = 1)"""
    b, k = f / F, R / F
    ts = np.linspace(t0, t1, n)
    z0 = (z[0] / F, z[1] / F)
    _, ev = vio.flow(b, k, z0, t0=t0, t1=t1)
    ts = np.unique(np.concatenate([ts, ev[:, 1]]))
    xs, vs = vio.sample(b, k, z0, ts, t0=t0)
    ev = ev.copy()
    ev[:, 2:] *= F
    return ts, xs * F, vs * F, ev


def marks(ax, ev, unit=1.0, ms=5.0, zorder=6):
    """impacts: small gray triangles whose tips touch the points of impact; reversals: dots"""
    for c, m in ((1, 7), (2, 6)):
        e = ev[ev[:, 0] == c]
        ax.plot(
            e[:, 1] / unit,
            e[:, 2],
            ls="none",
            marker=m,
            mfc=INK,
            mec=INK,
            mew=0,
            ms=ms,
            zorder=zorder,
            clip_on=False,
            gid="impacts",
        )
    e = ev[ev[:, 0] == 3]
    ax.plot(
        e[:, 1] / unit,
        e[:, 2],
        "o",
        mfc=TEXT,
        mec=TEXT,
        mew=0,
        ms=ms * 0.94,
        zorder=zorder,
        clip_on=False,
        gid="reversals",
    )


def rests(ev, tend):
    """intervals of rest (start, end, position)"""
    out = []
    s = None
    for e in ev:
        if e[0] in (4, 6):
            s = (e[1], e[2])
        elif e[0] in (5, 7) and s:
            out.append((s[0], e[1], s[1]))
            s = None
    if s:
        out.append((s[0], tend, s[1]))
    return out


def draw_rests(ax, ev, tend, unit=1.0, lw=3.6, color=REST, zorder=5):
    for a, b, x in rests(ev, tend):
        ax.plot(
            [a / unit, b / unit], [x, x], "-", color=color, lw=lw, solid_capstyle="butt", zorder=zorder, gid="rests"
        )


def segments(ts, xs, vs, ev):
    """pieces of the trajectory in the plane (x, v) between the impacts"""
    cut = [ts[0]] + [e[1] for e in ev if e[0] in (1, 2)] + [ts[-1]]
    out = []
    for a, b in zip(cut[:-1], cut[1:]):
        i = (ts > a + 1e-12) & (ts < b - 1e-12)
        x, v = xs[i], vs[i]
        out.append((x, v))
    return out


def newton(b, k, z, e=1.0, it=80, tol=2e-15):
    """fixed point of the stroboscopic map next to z (scaled units): state, closure error, derivative, events"""
    z = np.array(z, float)
    for _ in range(it):
        f, ev, J = vio.flow(b, k, z, e=e, jac=True)
        d = np.linalg.solve(J - np.eye(2), f - z)
        z = z - d
        if np.abs(d).max() < tol * (1 + np.abs(z).max()):
            break
    f, ev, J = vio.flow(b, k, z, e=e, jac=True)
    return z, np.abs(f - z).max(), J, ev


def counts(ev):
    """numbers of impacts on the right and on the left wall, of reversals and of rests"""
    c = ev[:, 0]
    return int((c == 1).sum()), int((c == 2).sum()), int((c == 3).sum()), int(((c == 4) | (c == 6)).sum())


def force(ax, t1, amp, n=600, zorder=1.2):
    """the force F cos(t), rescaled, as a thin gray dashed curve"""
    t = np.linspace(0, t1, n)
    ax.plot(t / T, amp * np.cos(t), color=GRAY, ls=DASHED, lw=1.1, zorder=zorder, gid="force")


def plane(ax, ts, xs, vs, ev, color, lw=1.6, heads=True):
    """trajectory in the plane (x, v), one curve for every flight, with arrowheads in the direction of the motion; call it after the limits are set"""
    side = set()  # one arrowhead for every flight across the gap, and one for the loops at each wall
    for x, v in segments(ts, xs, vs, ev):
        ax.plot(x, v, color=color, lw=lw, zorder=3, gid="motion")
        q = "across" if np.ptp(x) > 1.0 else np.sign(x.mean()) if len(x) else 0
        if heads and len(x) > 40 and (q == "across" or q not in side):
            arrow(ax, x, v, 0.5, color=color)
            side.add(q)


def jumps(ax, ev, ms=5.0, zorder=6):
    """velocities before and after every impact, as small triangles whose tips touch the wall from outside"""
    for c, m in ((1, 4), (2, 5)):
        e = ev[ev[:, 0] == c]
        ax.plot(
            np.r_[e[:, 2], e[:, 2]],
            np.r_[e[:, 3], e[:, 4]],
            ls="none",
            marker=m,
            mfc=INK,
            mec=INK,
            mew=0,
            ms=ms,
            zorder=zorder,
            clip_on=False,
            gid="impacts",
        )
