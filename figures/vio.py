"""Python interface to vio.c (ctypes).  All functions use the scaled model F = omega = 1, friction b, gap kappa."""

import ctypes as ct
import numpy as np
from build import library

L = ct.CDLL(library("vio"))
D, I, LG = ct.c_double, ct.c_int, ct.c_long


def P(a):
    return a.ctypes.data_as(ct.c_void_p) if a is not None else None


L.vio_flow.restype = I
L.vio_flow.argtypes = [D] * 5 + [ct.c_void_p] * 3 + [I, ct.c_void_p]
L.vio_sample.argtypes = [D] * 6 + [I] + [ct.c_void_p] * 3
L.vio_strobe.restype = D
L.vio_strobe.argtypes = [D] * 5 + [LG, ct.c_void_p, I, ct.c_void_p]
L.vio_list.argtypes = [D] * 3 + [LG, ct.c_void_p, LG, LG] + [ct.c_void_p] * 5
L.vio_sali.argtypes = [D] * 2 + [LG, ct.c_void_p, LG, ct.c_void_p]
L.vio_gorbit.restype = LG
L.vio_gorbit.argtypes = [D] * 4 + [LG, ct.c_void_p]
L.vio_glist.argtypes = [D] * 2 + [LG, ct.c_void_p, LG, ct.c_void_p]
L.vio_stick.restype = D
L.vio_stick.argtypes = [D] * 3 + [ct.c_void_p]
L.vio_stick_orbit.argtypes = [D] * 3 + [LG, LG, ct.c_void_p]
L.vio_weak.argtypes = [D] * 3 + [LG, ct.c_void_p, LG, I, ct.c_void_p, D] + [ct.c_void_p] * 3
L.vio_newton.argtypes = [D] * 2 + [LG] + [ct.c_void_p] * 3
TP = 2 * np.pi
EV = {
    1: "impact right",
    2: "impact left",
    3: "reversal",
    4: "rest",
    5: "release",
    6: "rest on a wall",
    7: "release from a wall",
    8: "zero without reversal",
}


def flow(b, kappa, z, t0=0.0, t1=TP, e=1.0, jac=False, maxev=200000):
    """final state, events (code, t, x, v before, v after) and, if asked, the derivative of the flow"""
    x, v = np.array([float(z[0])]), np.array([float(z[1])])
    J = np.zeros(4) if jac else None
    ev = np.zeros((maxev, 6))
    n = L.vio_flow(b, kappa, e, t0, t1, P(x), P(v), P(J), maxev, P(ev))
    ev = ev[: min(n, maxev), :5].copy()
    return (np.array([x[0], v[0]]), ev) + ((J.reshape(2, 2),) if jac else ())


def sample(b, kappa, z, ts, t0=0.0, e=1.0):
    ts = np.ascontiguousarray(ts, float)
    xs, vs = np.empty_like(ts), np.empty_like(ts)
    L.vio_sample(b, kappa, e, t0, float(z[0]), float(z[1]), len(ts), P(ts), P(xs), P(vs))
    return xs, vs


def strobe(b, kappa, z, N, e=1.0, stop=True):
    """orbit of the stroboscopic map: states at T, 2T, ... and the time of the first zero of the velocity (-1 if none)"""
    out = np.zeros((N, 2))
    d = np.zeros(1, np.int64)
    tz = L.vio_strobe(b, kappa, e, float(z[0]), float(z[1]), N, P(out), int(stop), P(d))
    return out[: d[0]], tz


def many(b, kappa, xv, N, Nfate=0, e=1.0):
    xv = np.ascontiguousarray(xv, float)
    n = len(xv)
    tz, f1, d1, fin, fe = np.empty(n), np.empty(n, np.int32), np.empty(n), np.empty((n, 2)), np.empty(n, np.int32)
    L.vio_list(b, kappa, e, n, P(xv), N, Nfate, P(tz), P(f1), P(d1), P(fin), P(fe))
    return tz, f1, d1, fin, fe


def sali(b, kappa, xv, N):
    xv = np.ascontiguousarray(xv, float)
    s = np.empty(len(xv))
    L.vio_sali(b, kappa, len(xv), P(xv), N, P(s))
    return s


def gorbit(b, kappa, phi, W, N):
    out = np.zeros((N, 2))
    k = L.vio_gorbit(b, kappa, phi, W, N, P(out))
    return out[:k], k


def glist(b, kappa, pw, N):
    pw = np.ascontiguousarray(pw, float)
    s = np.empty(len(pw), np.int64)
    L.vio_glist(b, kappa, len(pw), P(pw), N, P(s))
    return s


def stick(b, kappa, s, info=False):
    r = np.zeros(6)
    g = L.vio_stick(b, kappa, float(s), P(r))
    return (g, r) if info else g


def stick_orbit(b, kappa, s, skip, N):
    out = np.empty(N)
    L.vio_stick_orbit(b, kappa, float(s), skip, N, P(out))
    return out


def weak(b, kappa, e, xv, N, att, eps):
    xv = np.ascontiguousarray(xv, float)
    att = np.ascontiguousarray(att, float)
    n = len(xv)
    r, fin, st = np.empty(n, np.int32), np.empty((n, 2)), np.empty(n, np.int64)
    L.vio_weak(b, kappa, e, n, P(xv), N, len(att), P(att), eps, P(r), P(fin), P(st))
    return r, fin, st


def newton(b, kappa, xv):
    """motions of period 2 pi reached by Newton's method from the starting states xv, and a flag for success"""
    xv = np.ascontiguousarray(xv, float)
    o, k = np.empty((len(xv), 2)), np.empty(len(xv), np.int32)
    L.vio_newton(b, kappa, len(xv), P(xv), P(o), P(k))
    return o, k == 1
