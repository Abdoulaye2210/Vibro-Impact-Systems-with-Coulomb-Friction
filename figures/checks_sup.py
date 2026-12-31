"""Small checks for the supplementary material: starting velocities below zero, the horizontal edge of the map of first velocity zeros, and
the list of the motions of period T at F = 3."""

from common import *
import theory as th

b, k = 0.4, 2.0
q = np.load(DATA + "/fate_reference.npz")
tz = q["tz"].astype(float)
nv = tz.shape[0]
V = -2.2 + 4.4 * (np.arange(nv) + 0.5) / nv
unit = tz.max()
print("shape", tz.shape, "largest first zero", unit)
low = tz[V < 0]
hi = tz[V > 0]
one = 1.0 if unit < 1000 else T
print(
    "share of the states with v < 0 whose first velocity zero comes within one period: %.4f; with v > 0: %.4f; all: %.4f"
    % (((low >= 0) & (low < one)).mean(), ((hi >= 0) & (hi < one)).mean(), ((tz >= 0) & (tz < one)).mean())
)
a = np.arccos(b)
ve = -(np.sin(np.pi - a) + b * (np.pi - a))
rng = np.random.default_rng(3)
bad = [0, 0]
tot = [0, 0]
for _ in range(20000):
    z = (rng.uniform(-1, 1), rng.uniform(-2.2, 0))
    _, ev = vio.flow(b, k, z)
    e = ev[ev[:, 0] > 0]
    first = e[0]
    j = int(z[1] < ve)
    tot[j] += 1
    if j == 0 and not (first[0] == 2 or (first[0] in (3, 4) and first[1] <= np.pi - a + 1e-9)):
        bad[0] += 1
    if j == 1 and first[0] != 2:
        bad[1] += 1
print(
    "edge at %.6f: random states above it %d, exceptions %d; below it %d, exceptions %d"
    % (ve, tot[0], bad[0], tot[1], bad[1])
)
from count import *

o, cells = find(3.0)
for z, c, mu in sorted(o, key=lambda r: (kind(r), -abs(r[2]).max())):
    print(
        "%-22s z = (%.6f, %.6f)  impacts %d + %d  reversals %d  rests %d  multipliers %s"
        % (kind((z, c, mu)), z[0], z[1], c[0], c[1], c[2], c[3], np.round(mu, 5))
    )
print("cells", cells, "motions", len(o))
