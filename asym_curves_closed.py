"""The locked motions along the line kappa = 2 (Figures 11 and 14): impact phases, states at the time 0, rotation
numbers and residues from the closed forms, compared with fixed points followed by the integrator.

The curves are written to data/branches_kappa2.npz.  Run:  python3 asym_curves_closed.py"""

import math
import os

import asym_closed as ac
import numpy as np
import vio

HERE = os.path.dirname(os.path.abspath(__file__))
KAPPA = 2.0


def main():
    end, pf = 0.347829754923, ac.beta_pf(KAPPA)
    b = np.linspace(end + 1e-9, pf - 1e-9, 1500)
    rows = []
    for x in b:
        r = ac.rho_of(x, KAPPA)
        t = ac.trace(x, r)
        rows.append(
            (
                *ac.state(x, KAPPA, -r),
                *ac.state(x, KAPPA, r),
                ac.motion(x, -r)[0],
                ac.motion(x, r)[0],
                math.acos(t / 2) / (2 * math.pi),
                (2 - t) / 4,
            )
        )
    rows = np.array(rows)
    bs = np.linspace(1e-3, 2 / math.pi - 1e-9, 2000)
    res = np.array(
        [
            [
                (2 - ac.trace_S(x, KAPPA, j)) / 4 if KAPPA > (ac.kappa_1, ac.kappa_2)[j - 1](x) else np.nan
                for j in (1, 2)
            ]
            for x in bs
        ]
    )
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    np.savez(
        os.path.join(HERE, "data", "branches_kappa2.npz"),
        beta=b,
        A=rows[:, 0:2],
        Aprime=rows[:, 2:4],
        phase=rows[:, 4:6],
        rotation=rows[:, 6],
        residue=rows[:, 7],
        beta_S=bs,
        residue_S=res,
    )
    print(
        "branch of A at kappa = 2: beta from %.6f to %.7f; rotation number from %.4f to %.4f, decreasing: %s"
        % (end, pf, rows[0, 6], rows[-1, 6], bool((np.diff(rows[:, 6]) < 0).all()))
    )
    print("residue of S2 at beta = 0.4: %.1f" % ((2 - ac.trace_S(0.4, KAPPA, 2)) / 4))
    # continuation with the integrator, starting from the reference point
    worst, count = 0.0, 0
    for step, last in ((-0.002, end + 0.0005), (0.002, pf - 0.0005)):
        z, x = np.array(ac.state(0.4, KAPPA, -ac.rho_of(0.4, KAPPA))), 0.4
        while (x - last) * step < 0:
            p = vio.par(x, KAPPA)
            z = vio.newton(p, z)
            _, D, free = vio.dstrobe(p, z)
            r = ac.rho_of(x, KAPPA)
            assert free
            worst = max(worst, abs(z - ac.state(x, KAPPA, -r)).max(), abs(np.trace(D) - ac.trace(x, r)))
            count += 1
            x += step
    print(
        "%d fixed points followed by the integrator agree with the closed form, states and traces, to %.1e"
        % (count, worst)
    )
    for q in (0.37, 0.38, 0.39, 0.41):
        print(
            "beta = %.2f: rotation number %.4f" % (q, math.acos(ac.trace(q, ac.rho_of(q, KAPPA)) / 2) / (2 * math.pi))
        )


if __name__ == "__main__":
    main()
