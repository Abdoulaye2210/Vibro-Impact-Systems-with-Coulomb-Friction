"""The integrator with a restitution coefficient e at the walls, v -> -e v, 0 < e <= 1 (Section 15).

The impact matrix is the general one of Lemma 4.4(a).  The events, the friction and the stopping rule for accumulations of
impacts are those of vio.py, whose functions are used with the parameters par(beta, kappa, e)."""

import numpy as np
import vio


def par(beta, kappa, e):
    return vio.par(beta, kappa, e)


def follow(beta, kappa, z, es, n=1):
    """continues the fixed point z of Phi^n from e = 1 through the values es; returns the points and the derivatives"""
    out = []
    for e in es:
        p = par(beta, kappa, e)
        z = vio.newton(p, z, n)
        y, D, free = vio.dstrobe(p, z, n)
        if not free or abs(y - z).max() > 1e-10:
            break
        out.append((e, z, D))
    return out


def main():
    """the determinant of the derivative of a zero-free motion is e^(2 k) after k impacts"""
    z = vio.newton(vio.par(0.4, 2.0), (0.1002798898, 0.5419433068))
    print("motion A at the reference point, continued to e < 1")
    for e, y, D in follow(0.4, 2.0, z, (1.0, 0.9999, 0.999, 0.99, 0.98, 0.95)):
        m = np.linalg.eigvals(D)
        print(
            "e = %.4f: state (%.10f, %.10f), trace %.8f, determinant %.12f (e^4 = %.12f), |multipliers| %.8f %.8f"
            % (e, *y, np.trace(D), np.linalg.det(D), e**4, *abs(m))
        )


if __name__ == "__main__":
    main()
