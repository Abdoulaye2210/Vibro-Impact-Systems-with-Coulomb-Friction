"""Third level of the loss at the walls for Appendix M: 1 - e = 5e-5, a 60 x 60 grid of the window of the island of A."""

from weak import *

w = (0.005, 0.205, 0.497, 0.607)
q, n = 5e-5, 60
fn = DATA + "/weak_c.npz"
if not os.path.exists(fn):
    X = w[0] + (w[1] - w[0]) * (np.arange(n) + 0.5) / n
    V = w[2] + (w[3] - w[2]) * (np.arange(n) + 0.5) / n
    XX, VV = np.meshgrid(X, V)
    res, sinks = settle(
        1 - q, np.column_stack([XX.ravel(), VV.ravel()]), 200000, 2e-5, log=lambda s: print(s, flush=True)
    )
    per = np.array([s[0] for s in sinks])
    np.savez_compressed(fn, res=res.reshape(n, n), per=per)
D = np.load(fn)
res, per = D["res"], D["per"]
print(
    "loss %g: states %d; velocity zero %d; not settled %d; " % (q, res.size, (res == -1).sum(), (res == -2).sum())
    + "; ".join("sink %d of period %d: %d" % (i, p, (res == i).sum()) for i, p in enumerate(per))
)
