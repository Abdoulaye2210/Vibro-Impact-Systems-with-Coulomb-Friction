"""Unlocking times of two particles with friction proportional to the masses at
(beta, kappa) = (0.42, 2), where the rotation number in the islands of A and A'
depends strongly on the action.

Two sets of initial states:
  "different"  the two particles start on invariant curves with the areas
               0.00197 and 0.00031, whose rotation numbers differ by 0.0037;
  "equal"      both start on curves of the area 0.00083.
For each value of mu, 24 pairs with random phases are followed until a velocity
vanishes.  For equal friction forces the same states are followed for 200000
periods.  Output: pair_scaling.json.
"""

import ctypes
import json
import os
import subprocess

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
P = ctypes.POINTER(D)
LIB.life.argtypes = [P, D, D, D, ctypes.c_int, ctypes.c_int]
LIB.life.restype = ctypes.c_int
LIB.orbit.argtypes = [P, D, D, D, ctypes.c_int, ctypes.c_int, P]
LIB.orbit.restype = ctypes.c_int
BETA, KAPPA = 0.42, 2.0


def orbit(z, mu, law, n, beta=BETA):
    out = np.zeros(4 * n)
    m = LIB.orbit((D * 4)(*z), mu, beta, KAPPA, law, n, out.ctypes.data_as(P))
    return m, out[: 4 * m].reshape(-1, 4)


def fixed_point(z, mu, beta):
    z = np.array(z, float)
    for _ in range(30):
        f = orbit(z, mu, 0, 1, beta)[1][0] - z
        J = np.array(
            [
                (orbit(z + e, mu, 0, 1, beta)[1][0] - orbit(z - e, mu, 0, 1, beta)[1][0]) / 2e-7
                for e in np.eye(4) * 1e-7
            ]
        ).T
        d = np.linalg.solve(J - np.eye(4), -f)
        z = z + d
        if np.abs(d).max() < 1e-14:
            break
    return z, J


def main():
    z = np.array([0.1002798898441967, 0.5419433067664595, 0.5591632549609548, 1.066970026898795])
    for be in np.linspace(0.4, BETA, 11):
        z, _ = fixed_point(z, 0.0, be)
    print("states of A and A' at beta = 0.42:", z.tolist())
    rates = {}
    for mu in (1e-2, 1e-3, 1e-4):
        _, J = fixed_point(z, mu, BETA)
        rates[mu] = (np.abs(np.linalg.eigvals(J)).max() - 1) / mu
        print("mu = %g: (largest modulus of a multiplier - 1)/mu = %.4f" % (mu, rates[mu]))
    curve = {}
    for name, da, db in (("different", 0.025, 0.006), ("equal", 0.0157, 0.01)):
        curve[name] = (
            orbit([z[0] + da, z[1], z[2], z[3]], 0, 0, 4000)[1][:, :2],
            orbit([z[0], z[1], z[2] + db, z[3]], 0, 0, 4000)[1][:, 2:],
        )
    out = {"beta": BETA, "kappa": KAPPA, "rate": rates[1e-3], "rows": []}
    for name in ("equal", "different"):
        a, b = curve[name]
        for mu in (1e-2, 5e-3, 3e-3, 2e-3, 1e-3, 5e-4, 3e-4, 2e-4, 1.4e-4, 1e-4, 7e-5, 5e-5, 3.5e-5):
            rng = np.random.default_rng(7)
            nmax = int(min(200 / mu, 6e6))
            t = [
                LIB.life((D * 4)(*a[rng.integers(4000)], *b[rng.integers(4000)]), mu, BETA, KAPPA, 0, nmax)
                for _ in range(24)
            ]
            out["rows"].append({"set": name, "law": 0, "mu": mu, "nmax": nmax, "life": t})
            print(
                "%-9s mu %.2e: median %8d, smallest %8d, largest %8d, survivors of %d periods: %d"
                % (name, mu, np.median(t), min(t), max(t), nmax, sum(x == nmax for x in t)),
                flush=True,
            )
            json.dump(out, open(os.path.join(HERE, "pair_scaling.json"), "w"))
        for mu in (1e-2, 3e-3, 1e-3):
            rng = np.random.default_rng(7)
            t = [
                LIB.life((D * 4)(*a[rng.integers(4000)], *b[rng.integers(4000)]), mu, BETA, KAPPA, 1, 200000)
                for _ in range(24)
            ]
            out["rows"].append({"set": name, "law": 1, "mu": mu, "nmax": 200000, "life": t})
            print(
                "%-9s mu %.2e, equal friction forces: survivors of 200000 periods: %d of 24"
                % (name, mu, sum(x == 200000 for x in t)),
                flush=True,
            )
            json.dump(out, open(os.path.join(HERE, "pair_scaling.json"), "w"))


if __name__ == "__main__":
    main()
