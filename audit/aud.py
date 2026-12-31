"""Python side of the audit integrator."""

import ctypes as C, numpy as np, os, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
so = os.path.join(tempfile.gettempdir(), "aud_%d.so" % int(os.path.getmtime(HERE + "/aud.c")))
if not os.path.exists(so):
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-march=native",
            "-ffp-contract=off",
            "-fopenmp",
            "-shared",
            "-fPIC",
            "-o",
            so,
            HERE + "/aud.c",
            "-lm",
        ],
        check=True,
    )
lib = C.CDLL(so)
d = C.c_double
pd = C.POINTER(d)
pi_ = C.POINTER(C.c_int)


class Par(C.Structure):
    _fields_ = [(n, d) for n in ("F", "f", "w", "l", "r", "er")]


def par(b=None, k=None, F=1.0, f=None, R=None, w=1.0, er=1.0, l=None):
    if b is not None:
        f = b * F
    if k is not None:
        R = k * F / w**2
    l = -R / 2 if l is None else l
    return Par(F, f, w, l, l + R, er)


for n, res, arg in (
    ("events", C.c_int, [C.POINTER(Par), d, d, d, d, C.c_int, pd]),
    ("strobe", C.c_long, [C.POINTER(Par), d, d, C.c_long, pd]),
    ("first_zero", d, [C.POINTER(Par), d, d, d]),
    ("regime", C.c_int, [C.POINTER(Par), d, d, pd]),
    ("first_zero_many", None, [C.POINTER(Par), pd, C.c_long, d, pd]),
    ("strobe_many", None, [C.POINTER(Par), pd, C.c_long, C.c_long, pd, pd]),
    ("regime_many", None, [C.POINTER(Par), pd, C.c_long, pi_, pd]),
    ("trace", C.c_int, [C.POINTER(Par), d, d, d, pd, C.c_long, pd]),
):
    g = getattr(lib, n)
    g.restype = res
    g.argtypes = arg
P_ = lambda a: a.ctypes.data_as(pd)
T = 2 * np.pi
KIND = {0: "end", 1: "right", 2: "left", 3: "rev", 4: "rest", 5: "wallrest", 6: "release"}


def events(p, z, tend, t0=0.0, maxev=200000):
    o = np.empty((maxev, 4))
    n = lib.events(p, t0, z[0], z[1], tend, maxev, P_(o))
    assert n >= 0
    return o[:n].copy()


def strobe(p, z, n):
    o = np.empty((n, 2))
    f = lib.strobe(p, z[0], z[1], n, P_(o))
    assert f >= 0
    return o, f


def first_zero(p, z, nmax):
    return lib.first_zero(p, z[0], z[1], float(nmax))


def first_zero_many(p, xv, nmax):
    xv = np.ascontiguousarray(xv, float)
    o = np.empty(len(xv))
    lib.first_zero_many(p, P_(xv), len(xv), float(nmax), P_(o))
    return o


def strobe_many(p, xv, n):
    xv = np.ascontiguousarray(xv, float)
    o = np.empty((len(xv), 2))
    f = np.empty(len(xv))
    lib.strobe_many(p, P_(xv), len(xv), n, P_(o), P_(f))
    return o, f


def regime_many(p, xv):
    xv = np.ascontiguousarray(xv, float)
    g = np.empty(len(xv), np.int32)
    D = np.empty(len(xv))
    lib.regime_many(p, P_(xv), len(xv), g.ctypes.data_as(pi_), P_(D))
    return g, D


def trace(p, z, tt, t0=0.0):
    tt = np.ascontiguousarray(tt, float)
    o = np.empty((len(tt), 2))
    assert lib.trace(p, t0, z[0], z[1], P_(tt), len(tt), P_(o)) == 0
    return o


def Phi(p, z, n=1):
    return strobe(p, z, n)[0][-1]


def jac(p, z, n=1, h=2e-6):
    z = np.asarray(z, float)
    J = np.empty((2, 2))
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        J[:, j] = (8 * (Phi(p, z + e, n) - Phi(p, z - e, n)) - (Phi(p, z + 2 * e, n) - Phi(p, z - 2 * e, n))) / (
            12 * h
        )
    return J


def fixed(p, z, n=1, tol=3e-16, h=2e-6):
    z = np.array(z, float)
    for _ in range(40):
        F = Phi(p, z, n) - z
        J = jac(p, z, n, h) - np.eye(2)
        dz = np.linalg.solve(J, F)
        z = z - dz
        if np.abs(dz).max() < tol * 10:
            break
    return z, np.abs(Phi(p, z, n) - z).max()


lib.sali_many.argtypes = [C.POINTER(Par), pd, C.c_long, C.c_long, pd]
lib.sali_many.restype = None
lib.tangent.argtypes = [C.POINTER(Par), d, d, C.c_long, pd]
lib.tangent.restype = C.c_int


def sali_many(p, xv, n):
    xv = np.ascontiguousarray(xv, float)
    o = np.empty(len(xv))
    lib.sali_many(p, P_(xv), len(xv), n, P_(o))
    return o


def tangent(p, z, n=1):
    M = np.empty(4)
    assert lib.tangent(p, z[0], z[1], n, P_(M)) == 0
    return M.reshape(2, 2)


lib.tangent_all.argtypes = [C.POINTER(Par), d, d, pd]
lib.tangent_all.restype = C.c_int


def tangent_all(p, z):
    M = np.empty(4)
    assert lib.tangent_all(p, z[0], z[1], P_(M)) == 0
    return M.reshape(2, 2)


lib.wall_many.argtypes = [C.POINTER(Par), pd, C.c_long, C.c_long, pd, pd]
lib.wall_many.restype = None
lib.wall_orbit.argtypes = [C.POINTER(Par), d, d, C.c_long, pd]
lib.wall_orbit.restype = C.c_long


def wall_many(p, fw, N):
    fw = np.ascontiguousarray(fw, float)
    o = np.empty(len(fw))
    l = np.empty((len(fw), 2))
    lib.wall_many(p, P_(fw), len(fw), N, P_(o), P_(l))
    return o, l


def wall_orbit(p, phi, W, N):
    o = np.empty((N, 2))
    k = lib.wall_orbit(p, phi, W, N, P_(o))
    return o[:k]


lib.fate_many.argtypes = [C.POINTER(Par), pd, C.c_long, C.c_long, C.c_long, pi_, pd]
lib.fate_many.restype = None


def fate_many(p, xv, n1, n2):
    xv = np.ascontiguousarray(xv, float)
    g = np.empty(len(xv), np.int32)
    fi = np.empty((len(xv), 2))
    lib.fate_many(p, P_(xv), len(xv), n1, n2, g.ctypes.data_as(pi_), P_(fi))
    return g, fi


lib.gamma_orbit.argtypes = [C.POINTER(Par), d, C.c_long, pd, pi_]
lib.gamma_orbit.restype = C.c_long


def gamma_orbit(p, s, N):
    o = np.empty(N)
    k = np.empty(N, np.int32)
    assert lib.gamma_orbit(p, s, N, P_(o), k.ctypes.data_as(pi_)) == N
    return o, k


lib.lock_many.argtypes = [C.POINTER(Par), pd, C.c_long, C.c_long, pd, pd]
lib.lock_many.restype = None


def lock_many(p, xv, n):
    xv = np.ascontiguousarray(xv, float)
    o = np.empty((len(xv), 2))
    f = np.empty(len(xv))
    lib.lock_many(p, P_(xv), len(xv), n, P_(o), P_(f))
    return o, f


def back_many(p, xv, n):
    """n periods backward in time for motions without a zero of the velocity: the same flights with the friction reversed"""
    q = Par(p.F, -p.f, p.w, p.l, p.r, p.er)
    xv = np.asarray(xv, float) * np.array([1, -1])
    o, f = lock_many(q, xv, n)
    return o * np.array([1, -1]), f


lib.newton_many.argtypes = [C.POINTER(Par), pd, C.c_long, pd, pi_]
lib.newton_many.restype = None


def newton_many(p, xv):
    xv = np.ascontiguousarray(xv, float)
    o = np.empty((len(xv), 2))
    k = np.empty(len(xv), np.int32)
    lib.newton_many(p, P_(xv), len(xv), P_(o), k.ctypes.data_as(pi_))
    return o, k


lib.gamma_mean.argtypes = [C.POINTER(Par), d, C.c_long, C.c_long, pd]
lib.gamma_mean.restype = d


def gamma_mean(p, s, N, B):
    o = np.empty(B)
    e = lib.gamma_mean(p, s, N, B, P_(o))
    return o, e
