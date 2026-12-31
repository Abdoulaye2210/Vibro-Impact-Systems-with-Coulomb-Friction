#!/usr/bin/env python3
"""Rotation angles of the invariant curves around A at the reference point by weighted Birkhoff averages, compared with
theta + b1 I + b2 I^2 (b1, b2 enclosed in cap_twist2.py).  Writes ../data/wba_rotation.txt."""

import math
import numpy as np
from cap_circle import f_orbit, f_normal, CASES

c = CASES["A"]
b, k = float(c["beta"]), float(c["kappa"])
ph0, E0, L = f_normal(c)
Li = np.linalg.inv(L)


def curve(r, n=200000):
    out = np.zeros((n, 2))
    X = np.array([ph0, E0]) + L @ np.array([r, 0.0])
    if f_orbit(X[0], X[1], b, k, 2, out) < n:
        return None
    Y = (out - np.array([ph0, E0])) @ Li.T
    d = np.diff(np.unwrap(np.arctan2(Y[:, 1], Y[:, 0])))

    def av(q):
        t = (np.arange(len(q)) + 0.5) / len(q)
        w = np.exp(-1 / (t * (1 - t)))
        return (q * w).sum() / w.sum()

    a = np.arctan2(Y[:, 1], Y[:, 0])
    o = np.argsort(a)
    Z = Y[o]
    # area by the trapezoidal rule in the polar angle on a uniform grid (periodic interpolation)
    rr = np.hypot(Z[:, 0], Z[:, 1])
    g = np.linspace(-math.pi, math.pi, 4096, endpoint=False)
    rg = np.interp(g, np.r_[a[o] - 2 * math.pi, a[o], a[o] + 2 * math.pi], np.r_[rr, rr, rr])
    I = 0.5 * np.mean(rg**2)
    h = len(d) // 2
    return I, av(d), abs(av(d[:h]) - av(d[h:]))


if __name__ == "__main__":
    rows = []
    for r in np.r_[np.linspace(0.0004, 0.004, 19), np.linspace(0.005, 0.040, 36)]:
        q = curve(r)
        if q is None:
            print("lost at r = %.4f" % r)
            break
        rows.append((r,) + q)
    R = np.array(rows)
    # extrapolate to I = 0 with the known b1, b2 (first rows)
    b1, b2 = 0.226955954073, -151503.9
    th0 = np.mean(R[:6, 2] - b1 * R[:6, 1] - b2 * R[:6, 1] ** 2)
    print(
        "rotation number at A: %.14f (from the trace: %.14f)"
        % (abs(th0) / 2 / math.pi, 1.8030213803585 / 2 / math.pi)
    )
    for x in R[:19:2]:
        print(
            "I = %.4e  (angle - theta) %.4e   b1 I + b2 I^2 %.4e   precision %.1e"
            % (x[1], x[2] - th0, b1 * x[1] + b2 * x[1] ** 2, x[3])
        )
    j = np.argmax(R[:, 2])
    print(
        "largest angle at I = %.3e, excess %.3e; prediction I* = %.3e, excess %.3e"
        % (R[j, 1], R[j, 2] - th0, -b1 / 2 / b2, -b1 * b1 / 4 / b2)
    )
    print("last curves:")
    for x in R[-12:]:
        print("r %.4f I = %.4e rotation number %.10f  precision %.1e" % (x[0], x[1], x[2] / 2 / math.pi, x[3]))
    np.savetxt(
        "../data/wba_rotation.txt",
        R,
        header="r, action, rotation angle, difference of the averages over the two halves",
    )
