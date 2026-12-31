"""Display point: the states of the grid of Figure 26 that were neither zero-free for 600 periods nor settled at the end of the first run
are followed for 1000 periods; the same for the reference point (Figure 23)."""

from common import *
import theory as th

for nm, b, k, N in (("display", 0.3, 10.0, 600), ("reference", 0.4, 2.0, 400)):
    q = np.load(DATA + "/fate_%s.npz" % nm)
    tz, fe = q["tz"], q["fe"]
    nv, nx = tz.shape
    vm = 6.6 if nm == "display" else 2.2
    lock = tz < 0
    slide = ~lock & ((fe & (2 | 4 | 8)) == 0)
    stick = ~lock & ((fe & 2) > 0)
    other = ~(lock | slide | (stick if nm == "reference" else False))
    X = -k / 2 + k * (np.arange(nx) + 0.5) / nx
    V = -vm + 2 * vm * (np.arange(nv) + 0.5) / nv
    j, i = np.where(other)
    xv = np.column_stack([X[i], V[j]])
    t2, _, _, fin, f2 = vio.many(b, k, xv, N, Nfate=1000)
    s = (f2 & (2 | 4 | 8)) == 0
    st = (f2 & 2) > 0
    print(
        "%s: %d states; after 1000 periods sliding %d, with rests %d, neither %d; largest first velocity zero %.1f periods; |v - v_s| of the sliding ones at most %.1e"
        % (
            nm,
            len(xv),
            s.sum(),
            st.sum(),
            (~s & ~st).sum(),
            t2.max(),
            np.abs(fin[s][:, 1] - th.vslide(b)).max() if s.any() else 0,
        ),
        flush=True,
    )
