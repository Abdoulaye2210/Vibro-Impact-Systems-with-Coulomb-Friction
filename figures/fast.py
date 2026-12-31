"""Python interface to fast.c: zero-free motions followed from impact to impact."""

import ctypes as ct, numpy as np
from build import library

L = ct.CDLL(library("fast"))
D, I, LG, V = ct.c_double, ct.c_int, ct.c_long, ct.c_void_p


def P(a):
    return a.ctypes.data_as(V) if a is not None else None


L.f_list.argtypes = [D] * 3 + [LG, V, LG, V, V]
L.f_sinks.argtypes = [D] * 3 + [LG, V, LG, I, V, V, V, V, V]
L.f_orbit.restype = LG
L.f_orbit.argtypes = [D] * 5 + [LG, V]
L.f_first.argtypes = [D] * 3 + [LG, V, V]
L.f_noise.argtypes = [D] * 5 + [LG, LG, ct.c_ulonglong, V]


def survive(b, k, pw, N, e=1.0):
    pw = np.ascontiguousarray(pw, float)
    s = np.empty(len(pw), np.int64)
    l = np.empty_like(pw)
    L.f_list(b, k, e, len(pw), P(pw), N, P(s), P(l))
    return s, l


def sinks(b, k, e, pw, N, att, eps):
    pw = np.ascontiguousarray(pw, float)
    att = np.ascontiguousarray(att, float)
    eps = np.ascontiguousarray(np.broadcast_to(np.asarray(eps, float), len(att)))
    r = np.empty(len(pw), np.int32)
    s = np.empty(len(pw), np.int64)
    l = np.empty_like(pw)
    L.f_sinks(b, k, e, len(pw), P(pw), N, len(att), P(att), P(eps), P(r), P(s), P(l))
    return r, s, l


def orbit(b, k, phi, W, N, e=1.0):
    o = np.zeros((N, 2))
    n = L.f_orbit(b, k, e, phi, W, N, P(o))
    return o[:n], n


def noise(b, k, phi, W, sigma, n, N, seed):
    s = np.empty(n, np.int64)
    L.f_noise(b, k, phi, W, sigma, n, N, seed, P(s))
    return s


def first_departure(b, k, xv, e=1.0):
    """state at t = 0 -> (phase, speed) of the first departure from the right wall; NaN if the velocity vanishes before"""
    xv = np.ascontiguousarray(xv, float)
    o = np.empty_like(xv)
    L.f_first(b, k, e, len(xv), P(xv), P(o))
    return o


def zero_free(b, k, xv, N):
    """True where the motion has no velocity zero up to N further impacts after the first departure from the right wall"""
    d = first_departure(b, k, xv)
    m = ~np.isnan(d[:, 0])
    r = np.zeros(len(xv), bool)
    s, _ = survive(b, k, d[m], N)
    r[np.where(m)[0]] = s == N
    return r
