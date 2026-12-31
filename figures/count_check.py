"""How many of the motions of Figure 43 the grid search alone finds, before the motions are followed from amplitude to amplitude."""

from count import *

D = np.load(DATA + "/count.npz")
G = np.load(DATA + "/count_grids.npz")["Z"]
n = np.array([(np.abs(G[:, 0] - F) < 1e-6).sum() for F in D["FA"]])
T_ = D["MA"].sum(axis=1)
print(
    "%d amplitudes: the grid alone finds all motions at %d of them, one too few at %d, two too few at %d, more too few at %d"
    % (len(n), (n == T_).sum(), (T_ - n == 1).sum(), (T_ - n == 2).sum(), (T_ - n > 2).sum())
)
