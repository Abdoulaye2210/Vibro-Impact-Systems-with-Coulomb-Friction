"""Section 12.4: the chain of five islands around S1 at the display point: the elliptic orbit of period five and the largest invariant
curve found around each of its points, with the area inside in the plane (phi, E) of the impact data."""

from common import *
import theory as th, curves as cv, fast

b, k, m = 0.3, 10.0, 5
y = np.array([0.75, 3.1])  # Newton's method for the orbit of period five of the stroboscopic map
for _ in range(60):
    w = y.copy()
    J = np.eye(2)
    for _ in range(m):
        w, ev, Jk = vio.flow(b, k, w, jac=True)
        J = Jk @ J
    d = np.linalg.solve(J - np.eye(2), w - y)
    y = y - d
    if np.abs(d).max() < 1e-14:
        break
print("state at t = 0: (%.8f, %.8f), trace of D Phi^5: %.8f" % (*y, np.trace(J)), flush=True)
r0 = np.asarray(fast.first_departure(b, k, y[None, :])).ravel()
print("first departure from the right wall:", r0, flush=True)
o, n = vio.gorbit(b, k, float(r0[0]), float(r0[1]), m)
print("five points of the orbit of g:\n", o)
for p, W in o:  # rays from every point; an orbit counts if it traces one closed curve
    c = np.array([p, 0.5 * W * W])
    B, t0 = cv.norm_frame(cv.g_jac(b, k, p, W, m))
    g0 = t0 / (2 * np.pi)
    A = 0
    R = rn = 0
    n = 0
    for r in np.linspace(0.20, 0.60, 161):
        q = c + B @ np.array([r, 0.0])
        P, ok = cv.orbitE(b, k, float(q[0]), float(np.sqrt(2 * q[1])), 40000, m)
        if not ok:
            break
        v = np.linalg.solve(B, (P - c).T)
        a = np.arctan2(v[1], v[0])
        i = np.argsort(a)
        rad = np.hypot(*v)[i]
        a = a[i]
        if rad.max() > 8 * rad.min() or np.diff(a).max() > 0.02 or np.abs(np.diff(rad)).max() > 0.02 * rad.mean():
            continue  # chaotic, or a chain of small islands
        s = abs(cv.poly_area(P[i]))
        n += 1
        if s > A:
            A, R, rn = s, r, cv.rot_number(P, c, B, g0)
    print(
        "point (phi, W) = (%.5f, %.5f): %d invariant curves on the ray, the largest at the radius %.4f, rotation number %.6f, area inside %.4f"
        % (p, W, n, R, rn, A),
        flush=True,
    )
