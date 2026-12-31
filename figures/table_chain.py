"""Table 23: the chain of parallelograms of the homoclinic orbit, recomputed in floating point from the description in Appendix L with the
event-driven integrator of vio.c.  The printed bounds are outward bounds, so every computed value has to lie inside its bound and close to it.
"""

from common import *
import vio

b, k = 0.4, 2.0
rho, kk, ell, sst = 1e-3, 0.02, 6e-4, 3.0422216e-8
S1 = np.array([0.343526059342073371, 0.775319501010618814])
eu = np.array([0.79665101227305635, 0.60443954589711846])
es = np.array([0.42150486203375798, 0.90682614170628251])


def df(z):
    z1, _, J = vio.flow(b, k, z, jac=True)
    return z1, J


# printed values: center, half-thickness, u' on the left and on the right edge, |s'|, slope bound
T = {
    0: (0.3430481, 0.7749568, 2e-5, -1.566, 2.476, 0.800, 0.232),
    1: (0.3418515, 0.7740499, 3.90e-6, -3.016, 3.017, 0.800, 0.270),
    2: (0.3384176, 0.7714524, 1.72e-6, -3.040, 3.041, 0.800, 0.506),
    3: (0.3279097, 0.7635514, 7.80e-7, -3.051, 3.052, 0.800, 0.887),
    4: (0.2955697, 0.7396501, 3.83e-7, -2.943, 2.947, 0.801, 0.979),
    5: (0.1965061, 0.6695078, 2.17e-7, -1.674, 1.684, 0.800, 1.367),
    6: (-0.0466363, 0.5052146, 3.42e-7, -3.715, 3.705, 0.801, 1.517),
    7: (0.2365571, 0.5714195, 1.75e-7, -2.350, 2.340, 0.801, 1.030),
    8: (0.3073065, 0.6974625, 1.19e-7, -2.779, 2.776, 0.800, 2.021),
    9: (0.3313094, 0.7489541, 1.25e-7, -2.999, 2.998, 0.801, 2.247),
    10: (0.3394751, 0.7665942, 1.59e-7, -3.041, 3.041, 0.800, 2.799),
    11: (0.3421885, 0.7724462, 1.41e-7, -3.046, 3.046, 0.801, 3.005),
    12: (0.3430755, 0.7743674, 1.35e-7, 1.779, -1.877, 0.342, 0.0018),
}
z = [S1 - sst * eu]
t = [None] * 9
for n in range(9):
    z.append(df(z[-1])[0])
t.append(eu / np.hypot(*eu))  # the tangent starts as e_u at zeta_9
for n in range(9, 22):
    z1, J = df(z[-1])
    z.append(z1)
    q = J @ t[-1]
    t.append(q / np.hypot(*q))
frame = lambda q: np.linalg.solve(np.column_stack([eu, es]), q - S1)
print("zeta_9: a = %.2e;  zeta_22: (a, b) = (%.2e, %.2e)" % (frame(z[9])[0], *frame(z[22])))
nrm = lambda q: np.array([-q[1], q[0]])
cen = [S1 - 0.6 * rho * eu] + [z[9 + j] for j in range(1, 13)] + [S1]
A = (
    [np.column_stack([0.4 * rho * eu, kk * rho * es])]
    + [np.column_stack([ell * t[9 + j], T[j][2] * nrm(t[9 + j])]) for j in range(1, 13)]
    + [np.column_stack([rho * eu, rho * es])]
)
gam = 0.4
allok = True
print(
    " j  distance of the centers   needed / printed d_(j+1)   u' on N-            u' on N+            |s'|              slope"
)
for j in range(13):
    p = T[j]
    R = []
    for u in np.linspace(-1, 1, 81):
        for s in np.linspace(-1, 1, 5):
            z1, J = df(cen[j] + A[j] @ np.array([u, s]))
            w = np.linalg.solve(A[j + 1], z1 - cen[j + 1])
            M = np.linalg.solve(A[j + 1], J @ A[j])
            R.append((u, *w, max(abs((M @ np.array([1, g]))[1] / (M @ np.array([1, g]))[0]) for g in (-gam, gam))))
    R = np.array(R)
    L, Q = R[R[:, 0] == -1, 1], R[R[:, 0] == 1, 1]
    lo, hi = (L.max(), Q.min()) if L.mean() < 0 else (L.min(), Q.max())
    sm = np.abs(R[np.abs(R[:, 1]) <= 1, 2]).max()
    sl = R[:, 3].max()
    gam = 1.05 * p[6]
    tol = 0.0045 if j < 12 else 0  # the printed half-thicknesses have three digits
    near = (
        0.02 if j == 12 else 0
    )  # the orbit in double precision is off by up to 4e-6 at the end, 0.012 rho in the box B
    ok = (
        abs(lo) >= abs(p[3]) - near
        and abs(hi) >= abs(p[4]) - near
        and sm <= p[5] * (1 + tol)
        and sl <= (p[6] + (5e-5 if j == 12 else 0)) * (1 + tol)
    )
    allok &= bool(ok)
    print(
        "%2d  %.1e                   %.3f                     %.4f [%.3f]   %.4f [%.3f]   %.4f [%.3f]   %.4f [%.4g]   %s"
        % (
            j,
            np.hypot(cen[j][0] - p[0], cen[j][1] - p[1]),
            1.25 * sm if j < 12 else np.nan,
            lo,
            p[3],
            hi,
            p[4],
            sm,
            p[5],
            sl,
            p[6],
            "ok" if ok else "CHECK",
        ),
        flush=True,
    )
print("every row consistent with the printed bounds:", allok)
print("coordinate u of S1 in the frame of N_1: %.3f (text 3.50)" % np.linalg.solve(A[1], S1 - cen[1])[0])
