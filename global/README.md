# Programs for the structure of the conservative set, the resonances, losses, pairs of particles, noise and other forces (folder global)

The programs of this folder belong to the sections of the paper that go beyond a single locked motion. They need Python 3 with
python-flint, mpmath, NumPy, SciPy and SymPy, and g++ (C++17). `balljet.py`, the library for Taylor series with ball coefficients, is
in the folder `../kam`. Two scripts run everything and write the logs to `../logs`:

1. `run_all.sh`: the computer-assisted proofs and the exact computations (about three hours on one core),
2. `run_numerics.sh`: the numerical computations.

## Computer-assisted proofs

Every number is enclosed: in the C++ programs by intervals in double precision with outward rounding (`ival.hpp`), in the Python programs
by the balls of the library Arb. A program prints 1 or True behind a statement only if the enclosures prove it.

| statement of the paper | program | second proof |
|---|---|---|
| twist of S1: polynomials, sign of b2, resonances of order three and four | cap_twist_S1.py | twist.cpp (mode S1), for the sign of b2 |
| twist of A: at most one zero for each friction, signs | twistA.cpp | |
| twist of A: b2 on the zero curve, resonance of order four | twist.cpp (modes A and A4) | |
| motions of period 2T born in the period doubling of A | cap_doubling.py | orbits2.cpp |
| locked motions of higher type at finite gaps | cap_orbits.py | orbits2.cpp |
| upper bound for the measure of the conservative set | measure.cpp | |
| horseshoe with loops of 1, 7 and 9 flights | horse.cpp | second/horse2.py, for the covering relations and the speeds |
| stick map: Misiurewicz parameter with its transversality, saddle-node of period three | cap_stick_measure.py | |
| stick map: invariant interval and all orbits of period three for $`0.3895 \le \beta \le 0.4`$ | stick3.cpp | |
| locked motions under losses at the walls | lossy.cpp (modes branch and pitchfork) | second/loss2.py |
| lower bound for the basins under losses | lossy.cpp (mode basin) | |
| two particles with different masses | cap_pair.py | second/pair2.py |

Libraries: `ival.hpp` (intervals, Taylor series in two variables), `nform.hpp` (Birkhoff normal form), `shat.hpp` and `hder.inc`
(derivatives of the generating function; `hder.inc` is written by `gen_hder.py`), `tape.py` (mean value forms for all steps of a computation).
`orbit_starts.json` holds approximate starting values, which the proofs do not rely on.

`horse.cpp` in the mode `polygons` writes the sides of the nodes and strips, which `second/horse2.py` and a figure read from
`../figures/data/horse_polygons.txt`. The proof does not depend on how they were found.

## Exact computations

| program | what it does |
|---|---|
| twist_closed_form.py | derives the closed form of the first Birkhoff coefficient of S1 |
| interpolation.py | the Hamiltonian whose flow interpolates the reduced map near a resonance, up to the order five |
| resonance_constants.py | the constants of the resonances of type p/r |

## Numerical programs

| program | what it computes | output |
|---|---|---|
| global_table.py | measure of the conservative set at friction 0.1 for five gaps, against the area law | global_table.log |
| threshold_law.py | area of the island near the friction threshold | threshold_law.log |
| betaq_table.py, betaq_finite.py | largest friction of the locked motions of type q, wide gaps and all gaps | betaq_table.log, betaq_finite.json |
| lifetimes.py, lifetimes.c | measure of the states without velocity zero for n periods | lifetimes.json |
| lobes.py | homoclinic orbits of S2 and areas of the lobes | lobes.log |
| stokes.py, stokes_limit.py | constant of the splitting of S2 at the fold, and its limit for small gaps | stokes.log, stokes_limit.log |
| pair.py, pair_life.py, pair_life.c, pair_scaling.py | two particles with different masses: multipliers and unlocking times | pair_life.json, pair_scaling.json |
| noise.py, noise.c | exit times from two islands under random kicks | noise.json |
| forces_check.py | locked motions for other forces, static friction | forces_check.log |
| gtools.py, gmap.c | the reduced map in floating point, used by several of these programs | |
