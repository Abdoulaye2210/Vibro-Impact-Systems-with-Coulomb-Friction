"""Exit times from an island under random kicks, compared with the bound
Leb(D)/(2 pi sigma^2) of the theorem on noise.

Island 1: around A at (beta, kappa) = (0.4, 2), one step = two flights.
Island 2: around S1 at (0.3, 10), one step = one flight.
For each island an outer invariant curve is computed as a polygon (points of a
long orbit, sorted by angle).  Two noise laws: isotropic in (phi, E), and
adapted to the island, where the covariance matrix is proportional to that of
the uniform distribution in the island and has determinant sigma^4.
Output: noise.json.
"""

import ctypes
import json
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
subprocess.run(
    ["cc", "-O2", "-shared", "-fPIC", "-o", os.path.join(HERE, "noise.so"), os.path.join(HERE, "noise.c"), "-lm"],
    check=True,
)
LIB = ctypes.CDLL(os.path.join(HERE, "noise.so"))
D, P = ctypes.c_double, ctypes.POINTER(ctypes.c_double)
LIB.orbit.argtypes = [D, D, D, D, ctypes.c_int, ctypes.c_int, P]
LIB.orbit.restype = ctypes.c_int
LIB.exit_time.argtypes = [
    D,
    D,
    D,
    D,
    ctypes.c_int,
    D,
    P,
    P,
    P,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint64,
    ctypes.c_int,
    P,
]


def orbit(z, b, k, q, n):
    out = np.zeros(2 * n)
    m = LIB.orbit(z[0], z[1], b, k, q, n, out.ctypes.data_as(P))
    return m, out[: 2 * m].reshape(-1, 2)


def curve(center, z, b, k, q, n):
    """polygon of an invariant curve through z, None if the orbit is not on a smooth curve"""
    m, o = orbit(z, b, k, q, n)
    if m < n:
        return None
    d = o - center
    cov = np.cov(d.T)
    L = np.linalg.cholesky(np.linalg.inv(cov))
    w = d @ L
    a = np.arctan2(w[:, 1], w[:, 0])
    i = np.argsort(a)
    r = np.hypot(w[:, 0], w[:, 1])[i]
    if np.max(np.abs(np.diff(r))) > 0.02 * r.mean():
        return None
    return o[i]


def area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def fixed_point(z, b, k, q):
    z = np.array(z, float)
    for _ in range(30):
        F = lambda v: orbit(v, b, k, q, 1)[1][0] - v
        J = np.array([(F(z + e) - F(z - e)) / 2e-6 for e in np.eye(2) * 1e-6]).T
        z = z - np.linalg.solve(J, F(z))
    return z


def main():
    out = {}
    cases = {"A": (0.4, 2.0, 2, None), "S1": (0.3, 10.0, 1, None)}
    for name, (b, k, q, _) in cases.items():
        if name == "S1":
            ph = np.arcsin(np.pi * b / 2)
            z = np.array([ph, 0.5 * ((k + 2 * np.cos(ph)) / np.pi) ** 2])
        else:
            # A from its impact data: departure from the right wall at the time 1.09917291071 with speed 0.99310603
            z = fixed_point([1.09917291071, 0.5 * 0.9931060333**2], b, k, q)
        best = None
        for r in np.linspace(0.002, 0.2 if name == "A" else 2.5, 400):
            p = curve(z, z + np.array([r, 0.0]), b, k, q, 4000)
            if p is not None and (best is None or area(p) > area(best)):
                best = p
        A = area(best)
        d = best - z
        tri = 0.5 * np.abs(d[:, 0] * np.roll(d[:, 1], -1) - d[:, 1] * np.roll(d[:, 0], -1))
        nx = np.roll(d, -1, axis=0)
        S = (
            sum(
                t / 6 * (np.outer(u, u) + np.outer(v, v) + 0.5 * (np.outer(u, v) + np.outer(v, u)))
                for t, u, v in zip(tri, d, nx)
            )
            / tri.sum()
        )
        C = np.linalg.cholesky(S)
        C = C / np.sqrt(np.linalg.det(C))
        poly = best[::4] if len(best) > 1200 else best
        px, py = poly[:, 0].copy(), poly[:, 1].copy()
        R = np.sqrt(A / np.pi)
        rows = []
        for f in (0.2, 0.1, 0.05, 0.025, 0.0125):
            sig = f * R
            for law, Q in (("isotropic", np.eye(2)), ("adapted", C)):
                res = np.zeros(2)
                Qf = np.ascontiguousarray(Q).ravel()
                runs = 4000 if f > 0.02 else 1000
                LIB.exit_time(
                    z[0],
                    z[1],
                    b,
                    k,
                    q,
                    sig,
                    Qf.ctypes.data_as(P),
                    px.ctypes.data_as(P),
                    py.ctypes.data_as(P),
                    len(px),
                    runs,
                    12345,
                    0,
                    res.ctypes.data_as(P),
                )
                bound = A / (2 * np.pi * sig**2)
                err = np.sqrt((res[1] - res[0] ** 2) / runs)
                rows.append({"sigma_over_R": f, "law": law, "mean": res[0], "error": err, "bound": bound})
                print(
                    "%s  sigma/R %.4f  %-9s mean exit time %.1f +- %.1f, bound %.1f, quotient %.3f"
                    % (name, f, law, res[0], err, bound, res[0] / bound),
                    flush=True,
                )
        # the disc with the identity map: the extremal case
        t = np.linspace(0, 2 * np.pi, 721)[:-1]
        cx, cy = R * np.cos(t), R * np.sin(t)
        for f in (0.2, 0.1, 0.05, 0.025):
            res = np.zeros(2)
            Q = np.eye(2).ravel()
            LIB.exit_time(
                0.0,
                0.0,
                b,
                k,
                q,
                f * R,
                Q.ctypes.data_as(P),
                cx.ctypes.data_as(P),
                cy.ctypes.data_as(P),
                len(cx),
                4000,
                777,
                1,
                res.ctypes.data_as(P),
            )
            print("    disc of the same area, map identity: sigma/R %.4f quotient %.3f" % (f, res[0] * 2 * f * f))
            rows.append({"sigma_over_R": f, "law": "disc", "mean": res[0], "error": 0.0, "bound": 1 / (2 * f * f)})
        out[name] = {
            "beta": b,
            "kappa": k,
            "center": z.tolist(),
            "area": A,
            "Q": C.tolist(),
            "curve": best.tolist(),
            "rows": rows,
        }
        print(
            "%s: area inside the curve %.6f, radius of the disc %.5f, Q %s" % (name, A, R, np.round(C, 4).tolist()),
            flush=True,
        )
    json.dump(out, open(os.path.join(HERE, "noise.json"), "w"))


if __name__ == "__main__":
    main()
