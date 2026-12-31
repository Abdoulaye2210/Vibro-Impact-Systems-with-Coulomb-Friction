# Second proofs of the computer-assisted statements (folder proofs2)

Each program of this folder proves statements whose first proof is a program of `../kam` or `../figures`. They were written from the
statements of the paper and share no code with the first programs. Common parts: the library Arb (python-flint), and for Theorem 8.10 the
approximate curves (`../data/circle_*.txt`, `circle_frames.json`), whose Fourier coefficients are taken as exact numbers; the proof does
not use how they were found. The second proofs of the statements of `../validated_twist.py` and of the folder `../cap` are in `../audit/a39_proofs2.py`.

| statement | program | method | time | log (folder ../logs) |
|---|---|---|---|---|
| Proposition 7.3 (b), (c), (e) | p73_domain.cpp | intervals in double precision, widened outward by units in the last place; forward differentiation up to order two in the two parameters; subdivision | 197 s | p73_domain.log |
| Theorems 8.7, 8.8, Proposition 8.9 | bk2.py | fixed points from the flights (Krawczyk operator); normal form with time-one maps of Hamiltonian flows, so that b2 needs no correction; Taylor models in the friction on complex discs | 8 s | bk2.log |
| Theorem 12.4 (a) to (d), Theorem 12.5, Theorem O.2 (a) to (d), Proposition O.3 | stick2.py | stick map with its derivatives from Taylor models in the position of the release | 133 s | stick2.log |
| Theorem 8.10 (a), (b) | circle2.py S1, circle2.py A | hypotheses of Theorem G.1: truncated power series for the derivatives, discrete Fourier transform for the error, trapezoid rule with error bound for the mean of t0 | 13 s, 120 s | circle2_S1.log, circle2_A.log |
| Proposition U.1 | lin2.py | flights and power series of degree one | 1 s | lin2.log |
| values of b1 and b2 measured on orbits (Appendix F.1; floating point, no proof) | b2_orbits.py | weighted Birkhoff averages and enclosed areas | 1 min | |

`run_all.sh` compiles the C++ program and runs everything (about eight minutes). Needed: Python 3 with python-flint and numpy, and g++.
