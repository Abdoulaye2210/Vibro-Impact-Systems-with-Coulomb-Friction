"""Data of the invariant curves of Theorem 8.10 (used in Figure 2): the curve of rotation number omega_1 around S1 at the display point and the
curve of rotation number omega_A around A at the reference point, found on orbits; the areas inside them are compared with the certified ones.
"""

from common import *
import theory as th, curves as cv


def cf(a):  # value of the continued fraction [0; a_1, a_2, ..., 1, 1, 1, ...]
    x = (np.sqrt(5) - 1) / 2
    for q in reversed(a):
        x = 1 / (q + x)
    return x


w1, wA = 0.20350323006915303516, 0.27639320225002103036
ph, W = th.S1(0.3, 10.0)
P1, c1, B1, g1, r1 = cv.curve(0.3, 10.0, (ph, W), 1, w1, 1.25)
ph, d, W, WL = th.A(0.4, 2.0)
PA, cA, BA, gA, rA = cv.curve(0.4, 2.0, (ph, W), 2, wA, 0.046)
print(
    "area inside the curve around S1: %.8f (certified 3.07936277)   around A: %.10f (certified 0.00424121410)"
    % (abs(cv.poly_area(P1)), abs(cv.poly_area(PA)))
)
z1, zA = cv.to_time0(0.3, 10.0, P1[::100]), cv.to_time0(0.4, 2.0, PA[::100])
np.savez_compressed(DATA + "/curves.npz", z1=z1, zA=zA)
print("saved", z1.shape, zA.shape)
