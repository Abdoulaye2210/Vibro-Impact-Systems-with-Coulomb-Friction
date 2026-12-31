"""The inverse of the stroboscopic map on zero-free states.

Reversing the time in a zero-free motion turns the friction force into a force in the direction of the motion.  The reversed motion
y(t) = x(-t) is therefore a motion of the integrator vio.py with -f in the place of f, as long as its velocity does not vanish.

    z0, D, free = back(p, z, n)     state n periods earlier, derivative of the inverse, and whether the velocity never vanished
"""

import math

import numpy as np
import vio


def flow_back(p, t1, z, t0):
    """state at the time t0 < t1 of the zero-free motion that has the state z at the time t1"""
    q = p.copy()
    q[2] = -p[2]
    x, v = float(z[0]), float(z[1])
    # at a wall the state is the one after the impact: the reversed motion starts with the velocity that it has there
    y = np.array([x, v if x in (p[3], p[4]) else -v])
    e, D, n = vio.flow(q, -t1, y, -t0)
    R = np.diag([1.0, -1.0])
    return np.array([e[0], -e[1]]), R @ D @ R, n[6] > -t0


def back(p, z, n=1):
    T, D, free = vio.period(p), np.eye(2), True
    for _ in range(n):
        z, M, ok = flow_back(p, T, z, 0.0)
        D, free = M @ D, free and ok
        if not free:
            break
    return z, D, free


def main():
    p, rng = vio.par(0.4, 2.0), np.random.default_rng(1)
    worst = [0.0, 0.0]
    count = 0
    while count < 200:
        z = np.array([rng.uniform(-1, 1), rng.uniform(-2.2, 2.2)])
        y, D, free = vio.dstrobe(p, z)
        if not free:
            continue
        w, B, ok = back(p, y)
        assert ok
        worst = [max(worst[0], abs(w - z).max()), max(worst[1], abs(B @ D - np.eye(2)).max() / np.linalg.norm(D))]
        count += 1
    print(
        "200 random zero-free states at the reference point: |Phi^{-1}(Phi(z)) - z| <= %.1e, |D Phi^{-1} D Phi - 1| <= %.1e |D Phi|"
        % tuple(worst)
    )
    print("period 2 pi = %.15f" % (2 * math.pi))


if __name__ == "__main__":
    main()
