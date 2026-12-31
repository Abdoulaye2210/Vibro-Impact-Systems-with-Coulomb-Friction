"""Basin entropy (Daza et al. 2016) of the set of states without velocity zero in the window |x - x_A| <= 0.10, |v - v_A| <= 0.07 of the
reference point, and of the three long-run outcomes in the whole box |x| <= 1, |v| <= 2.2 (data of Figure 23)."""

from common import *
import theory as th, fast

b, k = 0.4, 2.0
z = th.zA(b, k)


def entropy(C, m=5):
    """C: integer labels on a grid; boxes of m x m cells; returns S_b, S_bb and the share of boxes on the boundary"""
    ny, nx = (C.shape[0] // m) * m, (C.shape[1] // m) * m
    B = C[:ny, :nx].reshape(ny // m, m, nx // m, m).swapaxes(1, 2).reshape(-1, m * m)
    S = np.zeros(len(B))
    for c in np.unique(C):
        p = (B == c).mean(axis=1)
        q = p > 0
        S[q] -= p[q] * np.log(p[q])
    on = S > 0
    return S.mean(), S[on].mean() if on.any() else 0.0, on.mean()


for n, N in ((60, 25), (300, 25), (1200, 25), (60, 1000), (300, 1000), (1200, 1000)):
    X = z[0] - 0.1 + 0.2 * (np.arange(n) + 0.5) / n
    V = z[1] - 0.07 + 0.14 * (np.arange(n) + 0.5) / n
    XX, VV = np.meshgrid(X, V)
    tz, *_ = vio.many(b, k, np.column_stack([XX.ravel(), VV.ravel()]), N)
    M = (tz < 0).reshape(n, n).astype(int)
    s = entropy(M)
    print(
        "grid %4d x %4d, %4d periods: share without velocity zero %.4f; S_b = %.4f, S_bb = %.4f, boundary boxes %.4f"
        % (n, n, N, M.mean(), *s),
        flush=True,
    )
q = np.load(DATA + "/fate_reference.npz")
tz, fe = q["tz"], q["fe"]
C = np.zeros(tz.shape, int)
C[(tz >= 0) & ((fe & 14) == 0)] = 1
C[tz < 0] = 2
for m in (5, 10):
    print(
        "whole box, three outcomes, boxes of %d x %d cells: S_b = %.4f, S_bb = %.4f, boundary boxes %.4f"
        % ((m, m) + entropy(C, m))
    )
print("log 2 = %.4f" % np.log(2))
