"""Life times of pairs of particles that start in the two islands around the
motions A and A' at (beta, kappa) = (0.4, 2), for both friction laws.

The states of the left particle are drawn uniformly from the part of the state
plane near A whose single-particle motions are free of velocity zeros for
20000 periods, those of the right particle from the corresponding part near A'.
Output: pair_life.json with the numbers of periods until the first velocity
zero (NMAX if there is none).
"""

import ctypes
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
subprocess.run(
    [
        "cc",
        "-O2",
        "-shared",
        "-fPIC",
        "-o",
        os.path.join(HERE, "pair_life.so"),
        os.path.join(HERE, "pair_life.c"),
        "-lm",
    ],
    check=True,
)
LIB = ctypes.CDLL(os.path.join(HERE, "pair_life.so"))
D = ctypes.c_double
LIB.life.argtypes = [ctypes.POINTER(D), D, D, D, ctypes.c_int, ctypes.c_int]
LIB.life.restype = ctypes.c_int
BETA, KAPPA = 0.4, 2.0
A = np.array([0.1002798898441967, 0.5419433067664595])
B = np.array([0.5591632549609548, 1.066970026898795])
NPAIR, NMAX = 200, 200000


def life(z, mu, law, n):
    return LIB.life((D * 4)(*z), mu, BETA, KAPPA, law, n)


def sample(center, first, rng, n):
    """states near the center with at least 20000 periods without velocity zero"""
    good, tried = [], 0
    while len(good) < n:
        z = center + rng.uniform(-0.075, 0.075, 2)
        tried += 1
        pair = [*z, *B] if first else [*A, *z]
        if life(pair, 0.0, 0, 20000) == 20000:
            good.append(z)
    return np.array(good), tried * 0.0 + 0.15**2 * n / tried


def main():
    rng = np.random.default_rng(20261231)
    a, area_a = sample(A, True, rng, NPAIR)
    b, area_b = sample(B, False, rng, NPAIR)
    print("areas of the two sampled sets: %.5f, %.5f" % (area_a, area_b), flush=True)
    out = {"beta": BETA, "kappa": KAPPA, "nmax": NMAX, "a": a.tolist(), "b": b.tolist(), "life": {}}
    for law in (0, 1):
        for mu in (
            (0.0005, 0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.014, 0.02) if law == 0 else (0.002, 0.005, 0.01, 0.02)
        ):
            t = [life([*p, *q], mu, law, NMAX) for p, q in zip(a, b)]
            out["life"]["%d %g" % (law, mu)] = t
            s = np.sort(t)
            print(
                "law %d mu %.4f: survivors after 1e3, 1e4, 1e5, 2e5 periods: %s, median %d"
                % (law, mu, [int((s >= n).sum()) for n in (1000, 10000, 100000, NMAX)], np.median(s)),
                flush=True,
            )
    json.dump(out, open(os.path.join(HERE, "pair_life.json"), "w"))


if __name__ == "__main__":
    main()
