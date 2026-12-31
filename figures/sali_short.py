"""The smaller alignment index after 15 periods on a 22 x 22 grid of the window |x - x_A| <= 0.07, |v - v_A| <= 0.05 of the reference point,
and the later fate of the same states (times in periods of the forcing)."""

from common import *
import theory as th

b, k = 0.4, 2.0
z = th.zA(b, k)
X = np.linspace(z[0] - 0.07, z[0] + 0.07, 22)
V = np.linspace(z[1] - 0.05, z[1] + 0.05, 22)
XX, VV = np.meshgrid(X, V)
xv = np.column_stack([XX.ravel(), VV.ravel()])
s = vio.sali(b, k, xv, 15)
tz, *_ = vio.many(b, k, xv, 20000)
L = np.log10(np.maximum(s, 1e-16))
low, high = (s >= 0) & (L <= -2.5), (s >= 0) & (L > -2.5)
print(
    "alignment index after 15 periods: %d states with a velocity zero, %d with index above 10^-2.5, %d below; of the last %d have a velocity zero within 20000 periods (latest at %.0f), of those above %d"
    % ((s < 0).sum(), high.sum(), low.sum(), (tz[low] >= 0).sum(), tz[low].max(), (tz[high] >= 0).sum())
)
