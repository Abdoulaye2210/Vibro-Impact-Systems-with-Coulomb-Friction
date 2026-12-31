"""Figure 25(d) read along vertical lines, and the mean of log|slope| of the stick map over 10^6 rests."""

import numpy as np, aud as A, readfig as R

p = A.par(0.4, 2.0)
f = R.Fig("stick.pdf")
kd = [j for j in range(len(f.axes)) if f.axes[j][3] - f.axes[j][2] < 100 and f.axes[j][0] > 200][0]
sx = R.scale(f, kd, "x")
sy = R.scale(f, kd, "y")
H = [l for l in f.paths if l["fill"] == "blue" and R.inside(f, kd, l, 2) and R.describe(l)["w"] > 50][0]
s = np.vstack(H["sub"])
x, y = sx(s[:, 0]), sy(s[:, 1])
c = -0.8 + 0.002 * (np.arange(200) + 0.5)
h = np.zeros(200)
for i, q in enumerate(c):
    j = np.where((x[1:] - q) * (x[:-1] - q) < 0)[0]
    if len(j):
        h[i] = max(y[j] + (q - x[j]) * (y[j + 1] - y[j]) / (x[j + 1] - x[j]))
w, k = A.gamma_orbit(p, 0.3, 1001000)
w = w[1000:]
g = np.histogram(w, bins=200, range=(-0.8, -0.4), density=True)[0]
print(
    "frame",
    f.axes[kd],
    "total mass of the drawing %.4f, largest %.2f; recomputed largest %.2f; largest difference %.3f, mean difference %.4f"
    % (h.sum() * 0.002, h.max(), g.max(), np.abs(g - h).max(), np.abs(g - h).mean()),
)
e = 1e-7
d = np.array([abs(A.gamma_orbit(p, q + e, 1)[0][0] - A.gamma_orbit(p, q - e, 1)[0][0]) / (2 * e) for q in w[:600000]])
L = np.log(d)
print(
    "mean of log|slope| over 600,000 rests: %.5f; means of six blocks" % L.mean(),
    np.round(L.reshape(6, -1).mean(1), 4),
)
