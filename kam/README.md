# Computer-assisted proofs of the twist, of invariant curves of a definite size and of the entropy of the stick map (folder kam)

Software: Python 3.13.18, python-flint 0.9.0 (FLINT 3.6.0 with Arb), mpmath 1.3.0, NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.1 and gcc 13.3.0.
Two scripts run everything:

1. `run_all.sh` runs the computer-assisted proofs and writes their logs to `../logs` (about fifteen minutes on one core).
2. `run_numerics.sh` compiles the C programs and repeats the numerical computations.

## Computer-assisted proofs

| statement | program | arithmetic | time | log |
|---|---|---|---|---|
| Proposition 7.3 (b), (c), (e) | cap_branch.py | 300 bits | 64 s | cap_branch.log |
| Theorem 8.7 | cap_twist2.py | 300 bits | 117 s | cap_twist2.log |
| Theorem 8.8 | cap_twist_branch.py | 120 bits | 340 s | cap_twist_branch.log |
| Proposition 8.9 | cap_three_twist.py | 300 bits | 0.5 s | cap_three_twist.log |
| Theorem 8.10 (a), Table 22 | cap_circle.py S1 | 420 bits | 11 s | cap_circle_S1.log |
| Theorem 8.10 (b), Table 22 | cap_circle.py A | 420 bits | 81 s | cap_circle_A.log |
| Theorem 12.5, Proposition O.3, Table 26 | cap_entropy.py | 500 bits | 4 to 12 s per point, 35 s for the Schwarzian derivative | cap_entropy.log |
| Proposition O.3 (c), two points | cap_almost_all.py | 200 bits | 34 s and 188 s | cap_almost_all.log |

`balljet.py` is the library: Taylor series in two variables with ball coefficients, dual numbers, Birkhoff normal forms. The changes of
coordinates of the normal form do not preserve area; the second Birkhoff coefficient contains the correction (F.1) of the paper.
Second proofs of all these statements are in the folder `../proofs2`.
`cap_circle.py S1 newton` and `cap_circle.py A newton` compute the approximate curves; their Fourier coefficients are in
`../data/circle_S1.txt` and `../data/circle_A.txt`.

## Numerical programs

| program | what it computes | where it is used | output |
|---|---|---|---|
| islands.c | areas of the sets of states without velocity zero, for the reduced map | Table 7, Sections 10.2, 12.3, 12.4 | survival_reference.log, survival_display.log |
| area_table.py | the ratios of Table 7 (runs islands) | Table 7, Section 10.2 | area_table.log, area_rays.log |
| wba_rotation.py | rotation angles near A by weighted Birkhoff averages | Section 8.5 | wba_rotation.log, data/wba_rotation.txt |
| lossy_symmetric.py | the closed form of Proposition 15.6 against the integrator | Section 15.3 | lossy_symmetric.log |
| noise.c | life times under noise at the walls | Section 15.3 | noise.log |
| lyapunov.c | Lyapunov exponents with exact saltation matrices | Section 12.3, Appendix Q | lyapunov.log |
| vio_nb.py | event-driven integrator, written independently of vio.py | used by the programs above | |

