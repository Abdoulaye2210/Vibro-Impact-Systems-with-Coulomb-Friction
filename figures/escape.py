"""Numbers of Sections 10 and 12: area of the states without velocity zero during n flights, in the plane of the impact data (phi, E);
areas of the islands; share of the pendulum well that is filled, measured in the stroboscopic plane."""

from common import *
import theory as th, fast


def area(b, k, nx, ny, box, ns):
    """areas of the sets of pairs (phi, E) of a grid whose motions have no velocity zero during n flights, for every n of the list"""
    P = box[0] + (box[1] - box[0]) * (np.arange(nx) + 0.5) / nx
    E = box[2] + (box[3] - box[2]) * (np.arange(ny) + 0.5) / ny
    PP, EE = np.meshgrid(P, E)
    s, _ = fast.survive(b, k, np.column_stack([PP.ravel(), np.sqrt(2 * EE.ravel())]), max(ns))
    c = (box[1] - box[0]) * (box[3] - box[2]) / s.size
    return [float((s >= n).sum() * c) for n in ns]


ns = [1, 6, 10, 20, 40, 60, 63, 100, 1000, 10000]
a = area(0.4, 2.0, 2000, 1400, (-np.pi, np.pi, 0, 3.2), ns)
print("reference point, 2000 x 1400 grid of 0 <= E <= 3.2:", {n: float("%.5g" % q) for n, q in zip(ns, a)})
a20, a60, a1 = a[ns.index(20)], a[ns.index(60)], a[ns.index(1000)]
print(
    "   rate of the decay between 20 and 60 flights above the value at 1000: %.4f per flight"
    % (np.log((a20 - a1) / (a60 - a1)) / 40)
)
for nm in ("A", "Ap"):
    q = np.load(DATA + "/island_%s.npz" % nm)
    print(
        "island of %s on a %d x %d grid: area %.6f"
        % (nm, len(q["X"]), len(q["V"]), q["M"].mean() * (q["X"][-1] - q["X"][0]) * (q["V"][-1] - q["V"][0]))
    )
for nm, (x0, x1, v0, v1) in (
    ("A", (0.010, 0.200, 0.495, 0.620)),
    ("A'", (0.470, 0.640, 0.960, 1.160)),
):  # the islands with a horizon of 500, 2000 and 20000 periods
    n = 360
    X = x0 + (x1 - x0) * (np.arange(n) + 0.5) / n
    V = v0 + (v1 - v0) * (np.arange(n) + 0.5) / n
    XX, VV = np.meshgrid(X, V)
    print(
        "   island of %s, %d x %d grid of [%g,%g] x [%g,%g]:" % (nm, n, n, x0, x1, v0, v1),
        {
            h: round(
                float(
                    fast.zero_free(0.4, 2.0, np.column_stack([XX.ravel(), VV.ravel()]), 2 * h).mean()
                    * (x1 - x0)
                    * (v1 - v0)
                ),
                6,
            )
            for h in (500, 2000, 20000)
        },
        flush=True,
    )
s1 = th.S1(0.3, 10.0)
print("display point: S1 at (phi, W) =", s1, " well area %.4f" % th.area(0.3, 10.0))
ns = [1000, 10000]
a = area(0.3, 10.0, 420, 330, (-2.4, 3.0, 2.0, 14.0), ns)
print("display point, 420 x 330 grid: after 500 and 5000 periods", a, flush=True)
a = area(0.3, 10.0, 170, 134, (-2.4, 3.0, 2.0, 14.0), [1000, 10000, 100000])
print("   170 x 134 grid: after 500, 5000 and 50000 periods", a, flush=True)
for k in (
    20.0,
    50.0,
    100.0,
):  # centers of the cells of a grid; the island lies in two pieces joined at the right wall
    n = 600
    X = -k / 2 + k * (np.arange(n) + 0.5) / n
    h_ = 1.5 * np.sqrt(k) * 0.9 + 1.5
    V = k / np.pi + h_ * (2 * (np.arange(n) + 0.5) / n - 1)
    XX, VV = np.meshgrid(X, V)
    c = (X[1] - X[0]) * (V[1] - V[0])
    tot = 0
    edge = 0
    for sg in (1, -1):
        m = fast.zero_free(0.3, k, np.column_stack([XX.ravel(), sg * VV.ravel()]), 3000).reshape(n, n)
        tot += m.sum() * c
        edge += m[0].sum() + m[-1].sum()
    print(
        "beta 0.3, kappa %g: area in the stroboscopic plane / area of the well %.4f   (states without velocity zero at the edges of the window: %d)"
        % (k, tot / th.area(0.3, k), edge),
        flush=True,
    )
